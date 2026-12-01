"""Uhlrich et al. (2023) marker-error protocol on any run_inference.py npz,
plus quality control (QC) of the released OpenCap augmenter under that protocol.

Per trial (60 Hz frames of the npz): absolute positions (model: mid-ASIS-relative
prediction + video midHip; augmenter: as released), time delay minimising the
mean distance, then mean-offset removal (reconcile_augmenter.align).
Outputs, for marker sets lat17 and lat17_arms25:
  * protocol error (mean over trials) of the model(s) and of the augmenter;
  * frame-wise aligned augmenter error, ranked by each model's uncertainty
    (Spearman, nAUSE, risk at 10/25/50/75/100% coverage) = QC of the augmenter
    under the Uhlrich protocol, with subject-cluster bootstrap CIs.
Usage: python opencap_eval/uhlrich_qc.py out.json a.npz [b.npz ...]
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from opencap_eval.common import DATA_ROOT_DEFAULT, OUTPUT_NAMES  # noqa: E402
from opencap_eval.metrics import cluster_bootstrap, core_metrics  # noqa: E402
from opencap_eval.reconcile_augmenter import align  # noqa: E402
from opencap_eval.run_inference import load_trial  # noqa: E402

L17 = ["C7", "RShoulder", "LShoulder", "RASIS", "LASIS", "RPSIS", "LPSIS", "RKnee", "LKnee",
       "RAnkle", "LAnkle", "RCalc", "LCalc", "RToe", "LToe", "R5meta", "L5meta"]
A8 = ["RElbowLat", "RElbowMed", "RWristLat", "RWristMed", "LElbowLat", "LElbowMed", "LWristLat", "LWristMed"]
MAX_LAG = 18  # frames at 60 Hz (= 30 frames at 100 Hz, as in reconcile_augmenter)


def aligned_framewise(gt, est, max_lag=MAX_LAG):
    """Per-frame error (mm) on the est timeline after Uhlrich alignment; NaN where trimmed."""
    g, e, lag, off = align(gt, est, max_lag=max_lag)
    out = np.full(len(est), np.nan)
    s = max(0, -lag)
    out[s:s + len(e)] = np.nanmean(np.linalg.norm(e - g, axis=-1), axis=-1)
    return out, lag


def run(npz_path):
    z = np.load(npz_path)
    meta = json.load(open(npz_path.replace(".npz", "_meta.json")))
    det, cams = meta.get("detector", "HRNet"), meta.get("cams", "2-cameras")
    tags = [t for t in ("mc", "en") if f"mu_{t}" in z.files]
    n = len(z["frame"])
    res = dict(npz=npz_path, detector=det, cams=cams, n_frames=n)
    for setname, names in (("lat17", L17), ("lat17_arms25", L17 + A8)):
        idx = [OUTPUT_NAMES.index(m) for m in names]
        fw = {k: np.full(n, np.nan) for k in tags + ["aug_released"]}
        per_trial = {k: [] for k in fw}
        lags = []
        for subj, trial in sorted(set(zip(z["subject"], z["trial"]))):
            sel = np.flatnonzero((z["subject"] == subj) & (z["trial"] == trial))
            sel = sel[np.argsort(z["frame"][sel])]
            d = load_trial(os.path.join(DATA_ROOT_DEFAULT, subj, "MarkerData", "Video", det, cams, f"{trial}_videoAndMocap.trc"))
            fr = z["frame"][sel]
            gt = (d["gt_c"] + d["gt_root"][:, None])[fr][:, idx] * 1000
            root_v = d["kp_root"][fr][:, None]
            ests = {t: (z[f"mu_{t}"][sel][:, idx] + root_v) * 1000 for t in tags}
            ests["aug_released"] = (d["aug_c"] + d["aug_root"][:, None])[fr][:, idx] * 1000
            for k, est in ests.items():
                e, lag = aligned_framewise(gt, est)
                fw[k][sel] = e
                per_trial[k].append(float(np.nanmean(e)))
                if k == "aug_released":
                    lags.append(lag)
        r = dict(protocol_error_mm_mean_over_trials={k: float(np.mean(v)) for k, v in per_trial.items()},
                 augmenter_lag_frames=dict(median=float(np.median(lags)), min=int(min(lags)), max=int(max(lags))))
        ok = np.isfinite(fw["aug_released"])
        series = {}
        for t in tags:
            u = z[f"var_{t}"].mean(axis=(1, 2))  # paper definition (all 43 x 3)
            okt = ok & np.isfinite(fw[t])
            r[f"qc_augmenter_by_{t}_uncertainty"] = core_metrics(u[ok], fw["aug_released"][ok])
            r[f"{t}_own_error_ranking"] = core_metrics(u[okt], fw[t][okt])
            u_m = z[f"var_{t}"][:, idx].mean(axis=(1, 2))  # matched: uncertainty on this marker set
            r[f"qc_augmenter_by_{t}_uncertainty_matched"] = core_metrics(u_m[ok], fw["aug_released"][ok])
            r[f"{t}_own_error_ranking_matched"] = core_metrics(u_m[okt], fw[t][okt])
            series[f"qc_{t}_matched"] = (u_m[ok], fw["aug_released"][ok])
            series[f"qc_{t}"] = (u[ok], fw["aug_released"][ok])
        for k in ("risk_coverage", "sparsification"):
            for kk in list(r):
                if isinstance(r[kk], dict):
                    r[kk].pop(k, None)
        if series:
            b = cluster_bootstrap(z["subject"][ok], series)
            r["bootstrap"] = dict(marginal=b["marginal"])
        res[setname] = r
        print(os.path.basename(npz_path), setname, {k: round(v, 2) for k, v in r["protocol_error_mm_mean_over_trials"].items()},
              {t: round(r[f"qc_augmenter_by_{t}_uncertainty"]["spearman"], 3) for t in tags}, flush=True)
    return res


if __name__ == "__main__":
    out = sys.argv[1]
    res = {os.path.basename(p).replace(".npz", ""): run(p) for p in sys.argv[2:]}
    json.dump(res, open(out, "w"), indent=1)
