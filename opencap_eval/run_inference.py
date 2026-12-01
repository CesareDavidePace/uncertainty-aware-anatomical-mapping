"""Phase-1 inference on OpenCap LabValidation (no retraining).

For one (pose detector, camera setup) configuration:
  1. read every dynamic trial (*_videoAndMocap.trc: mocap, pre-augmenter
     video keypoints and OpenCap augmenter output on a common time base);
  2. mm -> m, resample 100 Hz -> 60 Hz (linear), y-up kept (same as AMASS);
  3. inputs: 20 video keypoints centred on video midHip; GT: mocap markers
     centred on mocap mid-ASIS; augmenter: centred on its own mid-ASIS;
  4. 60-frame windows ("cover" mode: every frame scored once);
  5. LSTM MC dropout (M=50, paper checkpoint) and 5-member deep ensemble;
  6. save frame-wise, landmark-wise errors and variances.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from lib.inference.mc_dropout import mc_dropout_predict  # noqa: E402
from lib.model.pose_baseline import PoseBaselinePL  # noqa: E402
from opencap_eval.common import (  # noqa: E402
    AUGMENTER_NAMES, DATA_ROOT_DEFAULT, GT_MAP, INPUT_KEYPOINTS, OUTPUT_NAMES,
    ROOT_INPUT_IDX, activity_of, list_trials, read_trc, resample, window_starts,
)

from lib.paths import ENSEMBLE_SEEDS, MC_SEED, ckpt  # noqa: E402

# Defaults: the models of the paper (MC dropout = seed 42; deep ensemble = seeds 43-47).
MC_CKPT = ckpt(MC_SEED)
ENSEMBLE_CKPTS = [ckpt(s) for s in ENSEMBLE_SEEDS]
WIN = 60
FPS = 60.0


def load_trial(path: str, axis_perm=None):
    v = read_trc(path)
    scale = 1e-3 if v.units.lower() == "mm" else 1.0
    kp = np.stack([v.get(n) for n in INPUT_KEYPOINTS], 1) * scale
    gt = np.full((len(v.time), len(OUTPUT_NAMES), 3), np.nan)
    for i, n in enumerate(OUTPUT_NAMES):
        name, status = GT_MAP[n]
        if name is not None:
            gt[:, i] = v.get(name) * scale
    aug = np.stack([v.get(n) for n in AUGMENTER_NAMES], 1) * scale
    _, kp = resample(v.time, kp, FPS)
    _, gt = resample(v.time, gt, FPS)
    t, aug = resample(v.time, aug, FPS)
    if axis_perm is not None:  # negative control only
        kp, gt, aug = kp[..., axis_perm], gt[..., axis_perm], aug[..., axis_perm]
    kp_c = kp - kp[:, ROOT_INPUT_IDX:ROOT_INPUT_IDX + 1]
    gt_root = 0.5 * (gt[:, 0] + gt[:, 1])[:, None]
    aug_root = 0.5 * (aug[:, 0] + aug[:, 1])[:, None]
    return dict(t=t, kp=kp, kp_c=kp_c, gt=gt, gt_c=gt - gt_root, aug_c=aug - aug_root,
                gt_root=gt_root[:, 0], kp_root=kp[:, ROOT_INPUT_IDX], aug_root=aug_root[:, 0])


DESYNC_THRESHOLD_MM = 100.0


def detect_desync(per_trial, thr_mm=DESYNC_THRESHOLD_MM):
    """Flag trials whose video stream is not synchronised with mocap.

    A residual time lag shows up, while the subject moves, as a mean
    horizontal offset between the video midHip and the mocap mid-ASIS. That
    offset is otherwise nearly constant within a subject (midHip lies
    posterior/inferior to the ASIS). A trial is flagged when its mean
    horizontal (x, z) offset deviates from the subject's median by more than
    thr_mm (about 5 frames at 60 Hz for walking speed).
    """
    offs = {k: np.nanmean(d["kp_root"] - d["gt_root"], 0)[[0, 2]] * 1000 for k, d in per_trial.items()}
    flagged = {}
    for subj in sorted({k[0] for k in offs}):
        keys = [k for k in offs if k[0] == subj]
        med = np.median(np.stack([offs[k] for k in keys]), 0)
        for k in keys:
            dev = float(np.linalg.norm(offs[k] - med))
            if dev > thr_mm:
                flagged[f"{k[0]}/{k[1]}"] = round(dev, 1)
    return flagged


def build_windows(root, detector, cams, mode="cover", axis_perm=None, include_static=False,
                  exclude_desync=True):
    X, meta, per_trial = [], [], {}
    for subj, trial in list_trials(root):
        act = activity_of(trial)
        if act == "static" and not include_static:
            continue
        p = os.path.join(root, subj, "MarkerData", "Video", detector, cams, f"{trial}_videoAndMocap.trc")
        per_trial[(subj, trial)] = load_trial(p, axis_perm)
    flagged = detect_desync(per_trial)
    build_windows.last_flagged = flagged
    if exclude_desync:
        for key in flagged:
            per_trial.pop(tuple(key.split("/")))
    for (subj, trial), d in per_trial.items():
        act = activity_of(trial)
        for s, off in window_starts(len(d["t"]), WIN, mode):
            X.append(d["kp_c"][s:s + WIN])
            meta.append((subj, trial, act, s, off))
    return np.asarray(X, dtype=np.float32), meta, per_trial


def load_model(path, device):
    """Load a full Lightning checkpoint, or a dict {state_dict, hyper_parameters}."""
    try:
        m = PoseBaselinePL.load_from_checkpoint(path, map_location=device)
    except RuntimeError as err:
        if "central directory" in str(err):
            raise RuntimeError(f"Checkpoint is truncated/corrupted: {path}. Re-copy it from the "
                               f"training server or from the W&B artifact.") from err
        raise
    except Exception:
        blob = torch.load(path, map_location=device, weights_only=False)
        if not (isinstance(blob, dict) and "state_dict" in blob and "hyper_parameters" in blob):
            raise
        m = PoseBaselinePL(**blob["hyper_parameters"])
        m.load_state_dict(blob["state_dict"], strict=True)
    m.to(device)
    m.eval()
    return m


def predict_mc(model, X, device, M=50, bs=128, seed=0):
    torch.manual_seed(seed)
    mus, vars_ = [], []
    for i in range(0, len(X), bs):
        x = torch.from_numpy(X[i:i + bs]).to(device)
        mu, epi, ale, tot = mc_dropout_predict(
            model, x, mc_samples=M,
            clamp_min=getattr(model, "log_var_min", -10.0),
            clamp_max=getattr(model, "log_var_max", 10.0),
            eps=getattr(model, "var_eps", 1e-6))
        mus.append(mu.cpu().numpy()); vars_.append(tot.cpu().numpy())
    return np.concatenate(mus), np.concatenate(vars_)


def predict_ensemble(models, X, device, bs=256):
    mus, vars_ = [], []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            x = torch.from_numpy(X[i:i + bs]).to(device)
            preds = []
            for m in models:
                out = m(x)
                preds.append(out[0] if isinstance(out, (tuple, list)) else out)
            st = torch.stack(preds, 0)
            mus.append(st.mean(0).cpu().numpy())
            vars_.append(st.var(0, unbiased=False).cpu().numpy())
    return np.concatenate(mus), np.concatenate(vars_)


def unwindow(arr, meta, per_trial):
    """Window outputs (N, 60, ...) -> per-frame rows, each frame scored once."""
    rows = []
    for k, (subj, trial, act, s, off) in enumerate(meta):
        for f in range(off, WIN):
            rows.append((k, f, subj, trial, act, s + f))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=DATA_ROOT_DEFAULT)
    ap.add_argument("--detector", default="HRNet")
    ap.add_argument("--cams", default="2-cameras")
    ap.add_argument("--mode", default="cover", choices=["cover", "stride"])
    ap.add_argument("--mc-samples", type=int, default=50)
    ap.add_argument("--no-ensemble", action="store_true")
    ap.add_argument("--axis-perm", default=None, help="e.g. 0,2,1 (negative control)")
    ap.add_argument("--keep-desync", action="store_true", help="sensitivity: keep desynchronised trials")
    ap.add_argument("--mc-ckpt", default=MC_CKPT)
    ap.add_argument("--ens-ckpts", nargs="+", default=ENSEMBLE_CKPTS)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = torch.device("cpu")
    perm = [int(c) for c in args.axis_perm.split(",")] if args.axis_perm else None
    t0 = time.time()
    X, meta, per_trial = build_windows(args.data_root, args.detector, args.cams, args.mode, perm,
                                       exclude_desync=not args.keep_desync)
    flagged = build_windows.last_flagged
    print(f"{args.detector}/{args.cams}: {len(X)} windows from {len(per_trial)} trials; "
          f"desync flagged: {flagged} ({'kept' if args.keep_desync else 'excluded'}) ({time.time()-t0:.1f}s)")

    mc_model = load_model(args.mc_ckpt, device)
    mu_mc, var_mc = predict_mc(mc_model, X, device, M=args.mc_samples)
    print(f"MC dropout done ({time.time()-t0:.1f}s)")
    if not args.no_ensemble:
        ens = [load_model(p, device) for p in args.ens_ckpts]
        mu_en, var_en = predict_ensemble(ens, X, device)
        print(f"Ensemble done ({time.time()-t0:.1f}s)")

    rows = unwindow(None, meta, per_trial)
    k_idx = np.array([r[0] for r in rows]); f_idx = np.array([r[1] for r in rows])
    gt = np.stack([per_trial[(r[2], r[3])]["gt_c"][r[5]] for r in rows])
    aug = np.stack([per_trial[(r[2], r[3])]["aug_c"][r[5]] for r in rows])
    kp_c = np.stack([per_trial[(r[2], r[3])]["kp_c"][r[5]] for r in rows])
    out = dict(
        subject=np.array([r[2] for r in rows]), trial=np.array([r[3] for r in rows]),
        activity=np.array([r[4] for r in rows]), frame=np.array([r[5] for r in rows]),
        window=k_idx, gt_c=gt.astype(np.float32), aug_c=aug.astype(np.float32),
        kp_c=kp_c.astype(np.float32),
        mu_mc=mu_mc[k_idx, f_idx], var_mc=var_mc[k_idx, f_idx],
    )
    if not args.no_ensemble:
        out["mu_en"] = mu_en[k_idx, f_idx]; out["var_en"] = var_en[k_idx, f_idx]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(args.out, **out)
    with open(args.out.replace(".npz", "_meta.json"), "w") as f:
        json.dump(dict(detector=args.detector, cams=args.cams, mode=args.mode,
                       mc_samples=args.mc_samples, mc_ckpt=args.mc_ckpt, ensemble_ckpts=args.ens_ckpts,
                       n_windows=int(len(X)), n_frames=int(len(rows)), axis_perm=args.axis_perm,
                       desync_flagged_mm=flagged, desync_excluded=not args.keep_desync,
                       desync_threshold_mm=DESYNC_THRESHOLD_MM,
                       fps=FPS, win=WIN, torch_seed=0), f, indent=2)
    print(f"saved {args.out}: {len(rows)} frames ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
