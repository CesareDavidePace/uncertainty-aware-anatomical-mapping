"""Simple QC baselines vs model uncertainty on OpenCap LabValidation (revision 2).

For one (detector, cameras) configuration, every frame of the run_inference.py npz
(60 Hz, desynchronised trials already excluded) gets a set of frame-wise scores
(higher = less reliable):

  practical baselines (deployable with the existing OpenCap pipeline)
    ik_rms, ik_max      OpenSim IK marker error (RMS / max) of the augmenter markers
                        (*_ik_marker_errors.sto; only inside the IK time window)
    acc_mean            mean over the 20 triangulated keypoints of |acceleration|
    jerk_mean, jerk_max mean / max over keypoints of |jerk|
    bone_mean, bone_max relative deviation of lower-body + trunk segment lengths of the
                        triangulated keypoints from their trial median (mean / max)
    det_disagree        mean distance between this detector's keypoints and those of the
                        other two detectors, same cameras, same timestamps
    modaug_{en,mc}      model mean prediction vs augmenter markers, 17 landmarks
  near-oracle reference (needs more cameras than the setup being checked)
    cam_disagree        same detector, mean distance to the other two camera counts
  model uncertainty (matched-17 definition)
    unc_en              deep ensemble variance on the 17 lower-body + trunk landmarks
    unc_mc              MC-dropout variance, same landmarks (one value per seed)

Targets (17 landmarks): augmenter error (Phase-1 protocol, main), augmenter error under the
Uhlrich protocol, model's own error (ensemble / MC).
Metrics: global rho, within-trial rho (mean over trials), nAUSE, risk at 10/25/50/75 %,
AUROC / AP for exceeding the 90th percentile of the training subjects (LOSO).
Combinations, leave-one-subject-out: rank average (no fitting) and logistic regression on
"error > p90 of the training subjects" for baselines, uncertainty, baselines + uncertainty.
Evaluated on the IK subset (all methods) and on all frames (methods without IK).

Usage: python opencap_eval/qc_baselines.py --det HRNet --cams 2-cameras
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lib.metrics.reliability import normalized_ause  # noqa: E402
from opencap_eval.common import (DATA_ROOT_DEFAULT, INPUT_KEYPOINTS, LOWER_EXACT_IDX,  # noqa: E402
                                 OUTPUT_NAMES, read_trc)
from opencap_eval.metrics import frame_error  # noqa: E402
from opencap_eval.run_inference import FPS, load_trial  # noqa: E402
from opencap_eval.uhlrich_qc import L17, aligned_framewise  # noqa: E402

DETS = ["HRNet", "OpenPose_highAccuracy", "OpenPose_default"]
CAMS = ["2-cameras", "3-cameras", "5-cameras"]
SEEDS = [42, 43, 44, 45, 46, 47]
COV = (0.10, 0.25, 0.50, 0.75)
N_BOOT = 300
BOOT_SEED = 20260727
K = {n: i for i, n in enumerate(INPUT_KEYPOINTS)}
SEGMENTS = [("RHip", "RKnee"), ("RKnee", "RAnkle"), ("LHip", "LKnee"), ("LKnee", "LAnkle"),
            ("RAnkle", "RHeel"), ("LAnkle", "LHeel"), ("RHeel", "RBigToe"), ("LHeel", "LBigToe"),
            ("RHip", "LHip"), ("RShoulder", "LShoulder"), ("Neck", "midHip")]
PRACTICAL = ["ik_rms", "ik_max", "acc_mean", "jerk_mean", "jerk_max", "bone_mean", "bone_max",
             "det_disagree", "modaug"]
NEAR_ORACLE = ["cam_disagree"]


# ----------------------------------------------------------------------------- scores
def kp_at(det, cams, subj, trial, t):
    """Raw 100 Hz triangulated keypoints of a configuration, linearly interpolated at times t."""
    v = read_trc(os.path.join(DATA_ROOT_DEFAULT, subj, "MarkerData", "Video", det, cams, f"{trial}_videoAndMocap.trc"))
    kp = np.stack([v.get(n) for n in INPUT_KEYPOINTS], 1)  # mm
    out = np.full((len(t), kp.shape[1], 3), np.nan)
    inside = (t >= v.time[0] - 1e-9) & (t <= v.time[-1] + 1e-9)
    for j in range(kp.shape[1]):
        for c in range(3):
            out[inside, j, c] = np.interp(t[inside], v.time, kp[:, j, c])
    return out


def trial_scores(det, cams, subj, trial):
    """Per-trial baseline scores on the 60 Hz grid of load_trial (index = npz 'frame')."""
    d = load_trial(os.path.join(DATA_ROOT_DEFAULT, subj, "MarkerData", "Video", det, cams, f"{trial}_videoAndMocap.trc"))
    t = d["t"]
    kp = d["kp"] * 1000  # mm, absolute
    S = {}
    vel = np.gradient(kp, 1 / FPS, axis=0)
    acc = np.gradient(vel, 1 / FPS, axis=0)
    jerk = np.gradient(acc, 1 / FPS, axis=0)
    S["acc_mean"] = np.linalg.norm(acc, axis=-1).mean(1)
    jn = np.linalg.norm(jerk, axis=-1)
    S["jerk_mean"], S["jerk_max"] = jn.mean(1), jn.max(1)
    L = np.stack([np.linalg.norm(kp[:, K[a]] - kp[:, K[b]], axis=-1) for a, b in SEGMENTS], 1)
    dev = np.abs(L / np.median(L, 0) - 1)
    S["bone_mean"], S["bone_max"] = dev.mean(1), dev.max(1)
    # IK marker error (m -> mm), NaN outside the IK window
    ik = os.path.join(DATA_ROOT_DEFAULT, subj, "OpenSimData", "Video", det, cams, "IK", f"{trial}_ik_marker_errors.sto")
    a = np.loadtxt(ik, skiprows=7)
    a = a[np.r_[True, np.diff(a[:, 0]) > 0]]  # drop duplicated time rows
    inside = (t >= a[0, 0] - 1e-9) & (t <= a[-1, 0] + 1e-9)
    for name, col in (("ik_rms", 2), ("ik_max", 3)):
        x = np.full(len(t), np.nan)
        x[inside] = np.interp(t[inside], a[:, 0], a[:, col]) * 1000
        S[name] = x
    # disagreement with other detectors (same cameras) and other camera counts (same detector)
    others = {"det_disagree": [(o, cams) for o in DETS if o != det],
              "cam_disagree": [(det, c) for c in CAMS if c != cams]}
    for name, cfgs in others.items():
        ds = [np.linalg.norm(kp_at(o_det, o_cam, subj, trial, t) - kp, axis=-1).mean(1) for o_det, o_cam in cfgs]
        S[name] = np.nanmean(np.stack(ds), 0)
    # Uhlrich-protocol augmenter error on the 17 lateral markers
    idx = [OUTPUT_NAMES.index(m) for m in L17]
    gt = (d["gt_c"] + d["gt_root"][:, None])[:, idx] * 1000
    aug = (d["aug_c"] + d["aug_root"][:, None])[:, idx] * 1000
    S["_aug_err_uhlrich"], _ = aligned_framewise(gt, aug)
    return S


# ----------------------------------------------------------------------------- metrics
def risk(u, e, c):
    k = max(1, int(round(c * len(e))))
    return float(e[np.argsort(u, kind="stable")[:k]].mean())


def within_trial_rho(u, e, trials, min_n=30):
    r = []
    for tr in np.unique(trials):
        m = trials == tr
        if m.sum() >= min_n and np.ptp(u[m]) > 0:
            r.append(spearmanr(u[m], e[m]).correlation)
    return float(np.nanmean(r)), r


def evaluate(u, e, trials, y):
    ok = np.isfinite(u) & np.isfinite(e)
    u, e, tr, yy = u[ok], e[ok], trials[ok], y[ok]
    out = dict(n=int(ok.sum()), rho=float(spearmanr(u, e).correlation),
               rho_within_trial=within_trial_rho(u, e, tr)[0], nause=float(normalized_ause(u, e)))
    for c in COV:
        out[f"risk@{int(c * 100)}"] = risk(u, e, c)
    out["risk@100"] = float(e.mean())
    out["auroc_p90"] = float(roc_auc_score(yy, u)) if 0 < yy.sum() < len(yy) else float("nan")
    out["ap_p90"] = float(average_precision_score(yy, u)) if yy.sum() > 0 else float("nan")
    return out


def loso_labels(e, subj):
    """y = e > p90 of the OTHER subjects (training folds)."""
    y = np.zeros(len(e), bool)
    for s in np.unique(subj):
        tr = (subj != s) & np.isfinite(e)
        y[subj == s] = e[subj == s] > np.percentile(e[tr], 90)
    return y


def pct_rank(x):
    r = np.full(len(x), np.nan)
    ok = np.isfinite(x)
    r[ok] = (rankdata(x[ok]) - 0.5) / ok.sum()
    return r


def loso_logistic(F, e, subj):
    """Out-of-subject predicted probability; threshold and scaling fitted on training subjects only."""
    p = np.full(len(e), np.nan)
    X = np.log1p(np.maximum(F, 0))
    for s in np.unique(subj):
        tr, te = subj != s, subj == s
        thr = np.percentile(e[tr], 90)
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-12
        clf = LogisticRegression(max_iter=2000, C=1.0)
        clf.fit((X[tr] - mu) / sd, e[tr] > thr)
        p[te] = clf.predict_proba((X[te] - mu) / sd)[:, 1]
    return p


def boot_delta(a, b, e, trials, subj, n_boot=N_BOOT, seed=BOOT_SEED):
    """Subject-cluster bootstrap of (score a) - (score b): within-trial rho, nAUSE, risk@50, AP."""
    uniq = np.unique(subj)
    rng = np.random.default_rng(seed)
    y = loso_labels(e, subj)
    idx = {s: np.flatnonzero(subj == s) for s in uniq}
    # per-trial rho once (trials are nested in subjects)
    tr_subj = {tr: subj[trials == tr][0] for tr in np.unique(trials)}
    ra = dict(zip(np.unique(trials), [spearmanr(a[trials == t], e[trials == t]).correlation for t in np.unique(trials)]))
    rb = dict(zip(np.unique(trials), [spearmanr(b[trials == t], e[trials == t]).correlation for t in np.unique(trials)]))
    D = {k: [] for k in ("rho_within_trial", "nause", "risk@50", "ap_p90")}
    for _ in range(n_boot):
        ss = rng.choice(uniq, len(uniq))
        sel = np.concatenate([idx[s] for s in ss])
        trs = [t for s in ss for t in ra if tr_subj[t] == s]
        D["rho_within_trial"].append(np.nanmean([ra[t] for t in trs]) - np.nanmean([rb[t] for t in trs]))
        D["nause"].append(normalized_ause(a[sel], e[sel]) - normalized_ause(b[sel], e[sel]))
        D["risk@50"].append(risk(a[sel], e[sel], 0.5) - risk(b[sel], e[sel], 0.5))
        D["ap_p90"].append(average_precision_score(y[sel], a[sel]) - average_precision_score(y[sel], b[sel]))
    return {k: dict(median=float(np.median(v)), ci_95=[float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))])
            for k, v in D.items()}


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", default="HRNet")
    ap.add_argument("--cams", default="2-cameras")
    ap.add_argument("--npz-dir", default=os.path.join(ROOT, "outputs/opencap_seeds"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "outputs/opencap_qc_baselines"))
    ap.add_argument("--no-boot", action="store_true")
    args = ap.parse_args()
    cfg = f"{args.det}__{args.cams}"
    os.makedirs(args.out_dir, exist_ok=True)

    # ---- model outputs (ensemble from the s42 file, MC from each seed) ----------
    z = np.load(os.path.join(args.npz_dir, f"s42__{cfg}.npz"))
    subj, trial, frame = z["subject"], z["trial"], z["frame"]
    key = np.char.add(np.char.add(subj, "/"), trial)
    gt, aug = z["gt_c"], z["aug_c"]
    L = LOWER_EXACT_IDX
    tgt = {"aug_err": frame_error(aug, gt, L)}
    S = {"unc_en": z["var_en"][:, L].mean(axis=(1, 2)),
         "modaug_en": np.linalg.norm(z["mu_en"][:, L] - aug[:, L], axis=-1).mean(1) * 1000}
    tgt["en_err"] = frame_error(z["mu_en"], gt, L)
    mc = {}
    for s in SEEDS:
        zs = np.load(os.path.join(args.npz_dir, f"s{s}__{cfg}.npz"))
        assert (zs["frame"] == frame).all() and (zs["trial"] == trial).all()
        mc[s] = dict(unc_mc=zs["var_mc"][:, L].mean(axis=(1, 2)),
                     modaug_mc=np.linalg.norm(zs["mu_mc"][:, L] - aug[:, L], axis=-1).mean(1) * 1000,
                     mc_err=frame_error(zs["mu_mc"], gt, L))

    # ---- baselines --------------------------------------------------------------
    base = {k: np.full(len(frame), np.nan) for k in ["ik_rms", "ik_max", "acc_mean", "jerk_mean", "jerk_max",
                                                    "bone_mean", "bone_max", "det_disagree", "cam_disagree",
                                                    "_aug_err_uhlrich"]}
    for k_ in np.unique(key):
        s_, t_ = k_.split("/")
        sel = np.flatnonzero(key == k_)
        T = trial_scores(args.det, args.cams, s_, t_)
        for name, x in T.items():
            base[name][sel] = x[frame[sel]]
    tgt["aug_err_uhlrich"] = base.pop("_aug_err_uhlrich")
    S.update(base)
    nan_report = {k: int((~np.isfinite(v)).sum()) for k, v in S.items()}
    # common frame set: every non-IK score finite (disagreement can be NaN where another
    # configuration's trimmed trial does not cover the timestamp); IK adds its own window
    common = np.all([np.isfinite(v) for k, v in S.items() if not k.startswith("ik_")], 0)
    ik_mask = common & np.isfinite(S["ik_rms"]) & np.isfinite(S["ik_max"])
    fset = os.path.join(ROOT, "outputs/headline_numbers/frame_set_F.npy")
    if cfg == "HRNet__2-cameras" and os.path.exists(fset):  # paper frame set F for the primary configuration
        Fm = np.load(fset)
        assert len(Fm) == len(frame) and not (Fm & ~ik_mask).any()
        ik_mask = Fm

    # ---- evaluation --------------------------------------------------------------
    def methods(model_tag, unc, modaug, subset_ik):
        """Return dict name -> score for one model (ensemble or one MC seed)."""
        practical = [p for p in PRACTICAL if subset_ik or not p.startswith("ik_")]
        M = {p: (modaug if p == "modaug" else S[p]) for p in practical}
        M["cam_disagree (near-oracle)"] = S["cam_disagree"]
        M[f"unc_{model_tag}"] = unc
        return M, practical

    results = {"config": cfg, "n_frames": int(len(frame)), "n_common_frames": int(common.sum()),
               "n_ik_frames": int(ik_mask.sum()),
               "nan_or_missing_per_score": nan_report}
    for subset in ("ik_subset", "all_frames"):
        m = ik_mask if subset == "ik_subset" else common
        sb, trb = subj[m], key[m]
        R = {}
        for model_tag, runs in (("en", {"en": dict(unc=S["unc_en"], modaug=S["modaug_en"], own=tgt["en_err"])}),
                                ("mc", {s: dict(unc=mc[s]["unc_mc"], modaug=mc[s]["modaug_mc"], own=mc[s]["mc_err"])
                                        for s in SEEDS})):
            per_run = {}
            for run, r in runs.items():
                M, practical = methods(model_tag, r["unc"], r["modaug"], subset == "ik_subset")
                M = {k: v[m] for k, v in M.items()}
                # combinations (LOSO): rank average and logistic, targets = augmenter error (main)
                e_qc = tgt["aug_err"][m]
                F_b = np.stack([M[p] for p in practical], 1)
                F_bu = np.column_stack([F_b, M[f"unc_{model_tag}"]])
                best = max(practical, key=lambda p: within_trial_rho(M[p], e_qc, trb)[0])
                M["rankavg(baselines)"] = np.nanmean(np.stack([pct_rank(M[p]) for p in practical]), 0)
                M["rankavg(baselines+unc)"] = np.nanmean(np.stack([pct_rank(M[p]) for p in practical]
                                                                  + [pct_rank(M[f"unc_{model_tag}"])]), 0)
                M[f"rankavg(best={best}, unc)"] = 0.5 * (pct_rank(M[best]) + pct_rank(M[f"unc_{model_tag}"]))
                # pipeline-only controls (no model-derived score) with and without uncertainty
                existing = [p for p in practical if p != "modaug"]
                F_x = np.stack([M[p] for p in existing], 1)
                M["rankavg(existing)"] = np.nanmean(np.stack([pct_rank(M[p]) for p in existing]), 0)
                M["rankavg(existing+unc)"] = np.nanmean(np.stack([pct_rank(M[p]) for p in existing]
                                                                 + [pct_rank(M[f"unc_{model_tag}"])]), 0)
                M["logit(existing)"] = loso_logistic(F_x, e_qc, sb)
                M["logit(existing+unc)"] = loso_logistic(np.column_stack([F_x, M[f"unc_{model_tag}"]]), e_qc, sb)
                M["logit(baselines)"] = loso_logistic(F_b, e_qc, sb)
                M["logit(baselines+unc)"] = loso_logistic(F_bu, e_qc, sb)
                out = {}
                for tname, e in (("qc_augmenter", e_qc), ("qc_augmenter_uhlrich", tgt["aug_err_uhlrich"][m]),
                                 ("own_error", r["own"][m])):
                    y = loso_labels(e, sb)
                    out[tname] = {k: evaluate(v, e, trb, y) for k, v in M.items()}
                out["best_practical_baseline_by_within_trial_rho"] = best
                if not args.no_boot:
                    out["boot_unc_minus_best"] = boot_delta(M[f"unc_{model_tag}"], M[best], e_qc, trb, sb)
                    if subset == "ik_subset":
                        out["boot_unc_minus_ik_rms"] = boot_delta(M[f"unc_{model_tag}"], M["ik_rms"], e_qc, trb, sb)
                    out["boot_rankavg_xu_minus_x"] = boot_delta(M["rankavg(existing+unc)"], M["rankavg(existing)"], e_qc, trb, sb)
                    out["boot_logit_xu_minus_x"] = boot_delta(M["logit(existing+unc)"], M["logit(existing)"], e_qc, trb, sb)
                    out["boot_logit_bu_minus_b"] = boot_delta(M["logit(baselines+unc)"], M["logit(baselines)"], e_qc, trb, sb)
                    out["boot_rankavg_bu_minus_b"] = boot_delta(M["rankavg(baselines+unc)"], M["rankavg(baselines)"], e_qc, trb, sb)
                per_run[str(run)] = out
                print(cfg, subset, model_tag, run, "best", best,
                      {k: round(v["rho_within_trial"], 3) for k, v in out["qc_augmenter"].items()}, flush=True)
            R[model_tag] = per_run
        results[subset] = R
    json.dump(results, open(os.path.join(args.out_dir, f"qc_baselines_{cfg}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
