"""Run the trained models on one OpenCap TRC file: landmarks, per-frame uncertainty and flags.

Input: a TRC file with the 20 OpenCap video keypoints (Neck, RShoulder, ..., LWrist; mm or m,
y-up), for example <subject>/MarkerData/Video/HRNet/2-cameras/<trial>_videoAndMocap.trc of
OpenCap LabValidation or the pre-augmenter TRC written by OpenCap.
Output (in --out-dir):
  <name>_landmarks.npz  mu (T, 43, 3) landmarks in metres, centred on the mid-point of the two
                        ASIS (as predicted by the model); var (T, 43, 3); names; time
  <name>_frames.csv     time, frame uncertainty u_t (mean variance over the 17 lower-body and
                        trunk landmarks, mm^2), its percentile within the trial, and keep (1/0):
                        the --coverage fraction of the scored frames with the lowest u_t is kept.
                        The first 19 frames have landmarks but no score (empty fields)
Usage:
  python examples/predict_trc.py TRIAL.trc --estimator ensemble --coverage 0.75 --out-dir out/
--estimator ensemble is the variance between five networks (seeds 43-47); --estimator mc is MC
dropout with one network (50 passes). Windows of 60 frames start every 41 frames, so that every
scored frame has at least 19 previous frames of context (warm-up). u_t ranks the frames of a
trial; it is not an error bar: the raw variance is much smaller than the squared error.
"""
import argparse
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from opencap_eval.common import INPUT_KEYPOINTS, LOWER_EXACT_IDX, OUTPUT_NAMES, ROOT_INPUT_IDX, read_trc, resample  # noqa: E402
from opencap_eval.run_inference import ENSEMBLE_CKPTS, FPS, MC_CKPT, WIN, load_model, predict_ensemble, predict_mc  # noqa: E402


K = 19  # warm-up frames: a frame is scored only if the network has seen at least K frames before it


def warmup_windows(n):
    """[(start, first position used)]: every frame t >= K once, at a position >= K; the last window ends the trial"""
    out, done = [], K
    for s in list(range(0, n - WIN, WIN - K)) + [n - WIN]:
        out.append((s, done - s))
        done = s + WIN
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trc")
    ap.add_argument("--estimator", choices=["ensemble", "mc"], default="ensemble")
    ap.add_argument("--coverage", type=float, default=0.75, help="fraction of frames to keep")
    ap.add_argument("--out-dir", default=".")
    a = ap.parse_args()

    trc = read_trc(a.trc)
    scale = 1e-3 if trc.units.lower() == "mm" else 1.0
    kp = np.stack([trc.get(n) for n in INPUT_KEYPOINTS], 1) * scale
    t, kp = resample(trc.time, kp, FPS)
    kp_c = (kp - kp[:, ROOT_INPUT_IDX:ROOT_INPUT_IDX + 1]).astype(np.float32)
    if len(t) < WIN:
        sys.exit(f"the trial must have at least {WIN} frames at {FPS:.0f} Hz")
    ws = warmup_windows(len(t))
    X = np.stack([kp_c[s:s + WIN] for s, _ in ws])

    dev = torch.device("cpu")
    if a.estimator == "ensemble":
        mu_w, var_w = predict_ensemble([load_model(c, dev) for c in ENSEMBLE_CKPTS], X, dev)
    else:
        mu_w, var_w = predict_mc(load_model(MC_CKPT, dev), X, dev)
    mu = np.full((len(t), len(OUTPUT_NAMES), 3), np.nan, np.float32)
    var = np.full_like(mu, np.nan)
    mu[:K], var[:K] = mu_w[0, :K], var_w[0, :K]  # no warm-up here: landmarks only, not scored
    for k, (s, off) in enumerate(ws):
        mu[s + off:s + WIN], var[s + off:s + WIN] = mu_w[k, off:], var_w[k, off:]

    u = var[:, LOWER_EXACT_IDX].mean(axis=(1, 2)) * 1e6  # mm^2
    v = u[K:]
    pct = (np.argsort(np.argsort(v)) + 0.5) / len(v)
    keep = (pct <= a.coverage).astype(int)

    os.makedirs(a.out_dir, exist_ok=True)
    name = os.path.splitext(os.path.basename(a.trc))[0]
    np.savez_compressed(os.path.join(a.out_dir, f"{name}_landmarks.npz"), mu=mu, var=var, time=t,
                        names=np.array(OUTPUT_NAMES), estimator=a.estimator)
    with open(os.path.join(a.out_dir, f"{name}_frames.csv"), "w") as f:
        f.write("time_s,u_t_mm2,percentile_in_trial,keep\n")
        f.writelines(f"{x:.4f},,,\n" for x in t[:K])
        f.writelines(f"{x:.4f},{y:.3f},{p:.4f},{k}\n" for x, y, p, k in zip(t[K:], v, pct, keep))
    print(f"{name}: {len(t)} frames, {len(v)} scored, {keep.sum()} kept ({a.coverage:.0%}); median u_t {np.median(v):.1f} mm^2 "
          f"-> {a.out_dir}/{name}_landmarks.npz, {name}_frames.csv")


if __name__ == "__main__":
    main()
