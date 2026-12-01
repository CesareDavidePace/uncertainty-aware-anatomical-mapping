"""PIT / ECE calibration of the predictive distribution on OpenCap (MC dropout seeds, ensemble).

Predictive distribution per landmark coordinate: N(mu, var) with var = MC / ensemble variance
(epistemic only, no aleatoric term). PIT u = Phi((gt - mu) / sigma), pooled over the 17
lower-body + trunk landmarks x 3 axes x frames; root-relative protocol (mid-ASIS-centred).
ECE as in Pierzchlewicz et al. (2022) / Donahue et al. (2026): mean |u_(i) - i/N| over sorted PIT.
Also central-interval coverage (50/90/95 %) and three variants:
  raw            as predicted
  bias_corrected per-subject, per-landmark-coordinate mean residual removed (oracle-like,
                 as the per-participant bias correction of Donahue et al.)
  scale_only_loso one global variance scale s^2 = mean(z^2) fitted on the training subjects (LOSO),
                 no bias correction: the only variant usable in practice
  recalibrated   (diagnostic) bias-corrected + one global variance scale s^2 = mean(z^2) fitted on the
                 training subjects (leave-one-subject-out)
Usage: python opencap_eval/calibration.py [--configs primary|all]
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.stats import norm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from opencap_eval.common import LOWER_EXACT_IDX  # noqa: E402

NPZ = os.path.join(ROOT, "outputs/opencap_seeds")
OUT = os.path.join(ROOT, "outputs/opencap_calibration")
DETS = ["HRNet", "OpenPose_highAccuracy", "OpenPose_default"]
CAMS = ["2-cameras", "3-cameras", "5-cameras"]
SEEDS = [42, 43, 44, 45, 46, 47]
LEVELS = (0.5, 0.9, 0.95)


def ece(u, n_max=200_000, seed=0):
    u = u[np.isfinite(u)]
    if len(u) > n_max:
        u = np.random.default_rng(seed).choice(u, n_max, replace=False)
    u = np.sort(u)
    p = np.arange(1, len(u) + 1) / len(u)
    return float(np.mean(np.abs(u - p)))


def summarise(r, sd):
    """r: residual gt - mu (N, 17, 3); sd: predictive sd, same shape."""
    z = r / sd
    u = norm.cdf(z)
    out = dict(ece=ece(u.ravel()), mean_abs_z=float(np.nanmean(np.abs(z))), rms_z=float(np.sqrt(np.nanmean(z ** 2))),
               median_sd_mm=float(np.nanmedian(sd) * 1000), median_abs_residual_mm=float(np.nanmedian(np.abs(r)) * 1000))
    for lv in LEVELS:
        q = norm.ppf(0.5 + lv / 2)
        out[f"coverage@{int(lv * 100)}"] = float(np.nanmean(np.abs(z) <= q))
    # PIT histogram (10 bins) for the figure
    out["pit_hist10"] = np.histogram(u[np.isfinite(u)], bins=10, range=(0, 1))[0].tolist()
    return out


def calib(mu, var, gt, subj):
    L = LOWER_EXACT_IDX
    r = (gt[:, L] - mu[:, L]).astype(np.float64)
    sd = np.sqrt(var[:, L].astype(np.float64)) + 1e-9
    res = {"raw": summarise(r, sd)}
    # practical recalibration: one global variance scale fitted on the OTHER subjects (LOSO), no bias correction
    sds = sd.copy()
    for s in np.unique(subj):
        tr, te = subj != s, subj == s
        sds[te] = sd[te] * np.sqrt(np.nanmean((r[tr] / sd[tr]) ** 2))
    res["scale_only_loso"] = summarise(r, sds)
    res["scale_only_loso"]["note"] = "raw residuals, global variance scale fitted LOSO (deployable)"
    rb = r.copy()
    for s in np.unique(subj):
        m = subj == s
        rb[m] -= np.nanmean(r[m], axis=0, keepdims=True)
    res["bias_corrected"] = summarise(rb, sd)
    sdr = sd.copy()
    for s in np.unique(subj):
        tr, te = subj != s, subj == s
        sdr[te] = sd[te] * np.sqrt(np.nanmean((rb[tr] / sd[tr]) ** 2))
    res["recalibrated"] = summarise(rb, sdr)
    res["recalibrated"]["note"] = "bias-corrected residuals, global variance scale fitted LOSO"
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="all", choices=["primary", "all"])
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    cfgs = [("HRNet", "2-cameras")] if a.configs == "primary" else [(d, c) for d in DETS for c in CAMS]
    R = {}
    for det, cam in cfgs:
        cfg = f"{det}__{cam}"
        z = np.load(os.path.join(NPZ, f"s42__{cfg}.npz"))
        gt, subj = z["gt_c"], z["subject"]
        R[cfg] = {"ensemble": calib(z["mu_en"], z["var_en"], gt, subj), "n_frames": int(len(gt))}
        R[cfg]["mc"] = {}
        for s in SEEDS:
            zs = np.load(os.path.join(NPZ, f"s{s}__{cfg}.npz"))
            R[cfg]["mc"][f"s{s}"] = calib(zs["mu_mc"], zs["var_mc"], gt, subj)
        print(cfg, "ECE en %.3f, mc %.3f" % (R[cfg]["ensemble"]["raw"]["ece"],
                                             np.mean([v["raw"]["ece"] for v in R[cfg]["mc"].values()])), flush=True)
    json.dump(R, open(os.path.join(OUT, "calibration.json"), "w"), indent=1)

    # markdown
    keys = ["ece", "coverage@50", "coverage@90", "coverage@95", "rms_z", "median_sd_mm", "median_abs_residual_mm"]
    T = ["# Calibration (PIT / ECE) on OpenCap, 17 landmarks x 3 axes, root-relative protocol\n",
         "Ideal: ECE 0, coverage@50/90/95 = 0.50/0.90/0.95, rms_z 1. MC = mean ± SD over 6 seeds.\n"]
    for cfg, v in R.items():
        T.append(f"## {cfg} ({v['n_frames']} frames)\n")
        T.append("| estimator | variant | " + " | ".join(keys) + " |")
        T.append("|---|---|" + "---|" * len(keys))
        for var in ("raw", "scale_only_loso", "bias_corrected", "recalibrated"):
            e = v["ensemble"][var]
            T.append(f"| ensemble | {var} | " + " | ".join(f"{e[k]:.3f}" if k.startswith(("ece", "cov", "rms")) else f"{e[k]:.1f}" for k in keys) + " |")
            ms = [m[var] for m in v["mc"].values()]
            cells = []
            for k in keys:
                x = np.array([m[k] for m in ms])
                f = "%.3f" if k.startswith(("ece", "cov", "rms")) else "%.1f"
                cells.append((f % x.mean()) + " ± " + (f % x.std(ddof=1)))
            T.append(f"| MC (6 seeds) | {var} | " + " | ".join(cells) + " |")
        T.append("")
    open(os.path.join(OUT, "calibration.md"), "w").write("\n".join(T) + "\n")
    print("\n".join(T[:12 + 8]))


if __name__ == "__main__":
    main()
