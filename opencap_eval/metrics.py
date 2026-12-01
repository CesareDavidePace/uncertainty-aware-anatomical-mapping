"""Phase-1 metrics on OpenCap, using the paper's metric implementations.

Inputs: one or more npz files written by run_inference.py.
Outputs (per configuration): JSON summary, CSV curves, bootstrap intervals.

Error definition: frame-wise mean Euclidean distance over the 25 landmarks
with an exact anatomical correspondence (opencap_eval/common.py:EXACT_IDX).
Uncertainty definition (primary, as in reliability_eval.py): mean total
variance over all 43 x 3 outputs; sensitivity: mean over the 25 evaluated
landmarks only.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lib.metrics.reliability import (  # noqa: E402
    ause_random_baseline, ause_score, normalized_ause, outlier_scores,
    risk_coverage_curve, sparsification_curve, spearman_correlation,
)
from opencap_eval.common import EXACT_IDX, LOWER_EXACT_IDX, OUTPUT_NAMES  # noqa: E402

COVERAGES = [0.10, 0.25, 0.50, 0.75, 1.00]
QUANTILES = [0.005, 0.01, 0.02, 0.05]
N_BOOT = 300
SEED = 20260727  # same seed as training_domain/subject_cluster_bootstrap.py
# geometric angle proxy restricted to exact landmarks (ankle: knee-ankle-toe / -calc)
ANGLE_TRIPLETS = [("RKnee", "RAnkle", "RToe"), ("LKnee", "LAnkle", "LToe"),
                  ("RKnee", "RAnkle", "RCalc"), ("LKnee", "LAnkle", "LCalc")]
KNEE_TRIPLETS_APPROX = [("RHJC", "RKnee", "RAnkle"), ("LHJC", "LKnee", "LAnkle")]


def frame_error(pred, gt, idx=EXACT_IDX):
    return np.linalg.norm(pred[:, idx] - gt[:, idx], axis=-1).mean(1) * 1000.0


def angle(coords, a, b, c):
    i, j, k = (OUTPUT_NAMES.index(n) for n in (a, b, c))
    v1, v2 = coords[:, i] - coords[:, j], coords[:, k] - coords[:, j]
    cos = (v1 * v2).sum(-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-8)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def angle_error(pred, gt, triplets):
    return np.mean([np.abs(angle(pred, *t) - angle(gt, *t)) for t in triplets], 0)


def selective_risk(u, e, coverages=COVERAGES):
    order = np.argsort(u)
    es = e[order]
    return {f"{int(round(c * 100))}": float(es[:max(1, int(round(c * len(es))))].mean()) for c in coverages}


def matched_quantile(u, e, qs=QUANTILES):
    from sklearn.metrics import average_precision_score, roc_auc_score
    out = {}
    for q in qs:
        thr = np.quantile(e, 1 - q)
        y = (e > thr).astype(int)
        out[f"{q * 100:g}"] = dict(pr_auc=float(average_precision_score(y, u)),
                                   roc_auc=float(roc_auc_score(y, u)),
                                   threshold_mm=float(thr), prevalence=float(y.mean()))
    return out


def core_metrics(u, e):
    return dict(
        mpjpe_mm=float(e.mean()), spearman=spearman_correlation(u, e),
        ause=ause_score(u, e), ause_random=ause_random_baseline(e), nause=normalized_ause(u, e),
        risk_at_coverage_mm=selective_risk(u, e),
        fixed_threshold_50mm=outlier_scores(u, e, 50.0),
        matched_quantile=matched_quantile(u, e),
    )


def boot_metrics(u, e):
    n = len(e)
    order = np.argsort(u)
    k = max(1, int(round(0.1 * n)))
    from scipy.stats import spearmanr
    return dict(mpjpe_mm=float(e.mean()), nause=normalized_ause(u, e),
                risk_at_10_mm=float(e[order[:k]].mean()), spearman=float(spearmanr(u, e).correlation))


def cluster_bootstrap(groups, series, n_boot=N_BOOT, seed=SEED):
    """series: dict name -> (u, e) sharing the same frames. Paired resampling."""
    uniq = np.unique(groups)
    idx = [np.flatnonzero(groups == g) for g in uniq]
    rng = np.random.default_rng(seed)
    samples = {k: [] for k in series}
    for _ in range(n_boot):
        sel = np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])
        for k, (u, e) in series.items():
            samples[k].append(boot_metrics(u[sel], e[sel]) if u is not None else {"mpjpe_mm": float(e[sel].mean())})
    out = {}
    for k, L in samples.items():
        out[k] = {m: dict(median=float(np.median([s[m] for s in L])),
                          ci_95=[float(np.percentile([s[m] for s in L], 2.5)),
                                 float(np.percentile([s[m] for s in L], 97.5))],
                          spread_ci=float(np.percentile([s[m] for s in L], 97.5) - np.percentile([s[m] for s in L], 2.5)))
                  for m in L[0]}
    # paired differences
    keys = list(series)
    pairs = {}
    for a in range(len(keys)):
        for b in range(a + 1, len(keys)):
            ka, kb = keys[a], keys[b]
            for m in samples[ka][0]:
                if m not in samples[kb][0]:
                    continue
                d = np.array([sa[m] - sb[m] for sa, sb in zip(samples[ka], samples[kb])])
                pairs[f"{ka}-{kb}:{m}"] = dict(median=float(np.median(d)),
                                               ci_95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))])
    # leave-one-subject-out range (instability diagnostic)
    loso = {}
    for k, (u, e) in series.items():
        if u is None:
            continue
        vals = [boot_metrics(u[groups != g], e[groups != g]) for g in uniq]
        loso[k] = {m: [float(min(v[m] for v in vals)), float(max(v[m] for v in vals))] for m in vals[0]}
    return dict(n_clusters=int(len(uniq)), n_boot=n_boot, seed=seed, marginal=out, paired=pairs,
                leave_one_subject_out_range=loso)


def arm_order_check(mu, aug):
    """Assign all 43 outputs to augmenter markers by mean distance (order check)."""
    from scipy.optimize import linear_sum_assignment
    D = np.linalg.norm(mu[:, :, None] - aug[:, None, :], axis=-1).mean(0) * 1000
    r, c = linear_sum_assignment(D)
    return dict(identity=bool(np.all(c == np.arange(D.shape[0]))),
                mismatches={OUTPUT_NAMES[i]: OUTPUT_NAMES[j] for i, j in zip(r, c) if i != j},
                diagonal_mm={OUTPUT_NAMES[i]: float(D[i, i]) for i in range(D.shape[0])})


def evaluate(npz_path, out_dir):
    z = np.load(npz_path, allow_pickle=False)
    meta = json.load(open(npz_path.replace(".npz", "_meta.json")))
    gt, aug = z["gt_c"], z["aug_c"]
    subj, act = z["subject"], z["activity"]
    res = dict(meta=meta, n_frames=int(len(gt)), n_subjects=int(len(np.unique(subj))))
    e_aug = frame_error(aug, gt)
    res["augmenter"] = dict(mpjpe_mm=float(e_aug.mean()),
                            angle_proxy_deg=float(angle_error(aug, gt, ANGLE_TRIPLETS).mean()))
    series = {}
    for tag in ("mc", "en"):
        if f"mu_{tag}" not in z.files:
            continue
        mu, var = z[f"mu_{tag}"], z[f"var_{tag}"]
        e = frame_error(mu, gt)
        u = var.mean(axis=(1, 2))                 # paper definition (all 43 x 3)
        u_ex = var[:, EXACT_IDX].mean(axis=(1, 2))  # sensitivity
        r = core_metrics(u, e)
        r["uncertainty_on_evaluated_landmarks_only"] = core_metrics(u_ex, e)
        # matched definition (revision 2): error AND uncertainty on the 17 lower-body + trunk
        # landmarks, the same set as the AMASS exact17 metric
        e17 = frame_error(mu, gt, LOWER_EXACT_IDX)
        u17 = var[:, LOWER_EXACT_IDX].mean(axis=(1, 2))
        e17_aug = frame_error(aug, gt, LOWER_EXACT_IDX)
        m17 = core_metrics(u17, e17)
        m17["triage_of_augmenter"] = dict(mpjpe_mm=float(e17_aug.mean()), spearman=spearman_correlation(u17, e17_aug),
                                          nause=normalized_ause(u17, e17_aug), risk_at_coverage_mm=selective_risk(u17, e17_aug))
        m17["angle_proxy_deg_at_coverage"] = selective_risk(u17, angle_error(mu, gt, ANGLE_TRIPLETS))
        m17["per_activity"] = {a: dict(spearman=spearman_correlation(u17[act == a], e17[act == a]),
                                       nause=normalized_ause(u17[act == a], e17[act == a])) for a in sorted(set(act))}
        m17["per_subject"] = {s: dict(spearman=spearman_correlation(u17[subj == s], e17[subj == s]),
                                      nause=normalized_ause(u17[subj == s], e17[subj == s])) for s in sorted(set(subj))}
        m17["between_subject_spearman_of_means"] = spearman_correlation(
            np.array([u17[subj == s].mean() for s in np.unique(subj)]), np.array([e17[subj == s].mean() for s in np.unique(subj)]))
        r["matched17"] = m17
        series[f"{tag}_matched17"] = (u17, e17)
        series[f"{tag}_matched17_qc_aug"] = (u17, e17_aug)
        r["per_landmark_mm"] = {OUTPUT_NAMES[i]: float(np.linalg.norm(mu[:, i] - gt[:, i], axis=-1).mean() * 1000) for i in EXACT_IDX}
        hj = [OUTPUT_NAMES.index("RHJC"), OUTPUT_NAMES.index("LHJC")]
        r["hjc_approx_mm"] = float(np.linalg.norm(mu[:, hj] - gt[:, hj], axis=-1).mean() * 1000)
        ae = angle_error(mu, gt, ANGLE_TRIPLETS)
        r["angle_proxy_deg"] = dict(all=float(ae.mean()), at_coverage=selective_risk(u, ae))
        r["knee_angle_proxy_approx_hjc_deg"] = float(angle_error(mu, gt, KNEE_TRIPLETS_APPROX).mean())
        r["per_activity"] = {a: dict(n=int((act == a).sum()), mpjpe_mm=float(e[act == a].mean()),
                                     spearman=spearman_correlation(u[act == a], e[act == a]),
                                     nause=normalized_ause(u[act == a], e[act == a]),
                                     augmenter_mpjpe_mm=float(e_aug[act == a].mean()))
                             for a in sorted(set(act))}
        r["per_subject"] = {s: dict(n=int((subj == s).sum()), mpjpe_mm=float(e[subj == s].mean()),
                                    spearman=spearman_correlation(u[subj == s], e[subj == s]),
                                    nause=normalized_ause(u[subj == s], e[subj == s]))
                            for s in sorted(set(subj), key=lambda x: int(x[7:]))}
        # can this model's uncertainty triage the deterministic augmenter's frames?
        r["triage_of_augmenter"] = dict(spearman=spearman_correlation(u, e_aug),
                                        nause=normalized_ause(u, e_aug),
                                        risk_at_coverage_mm=selective_risk(u, e_aug))
        r["between_subject_spearman_of_means"] = spearman_correlation(
            np.array([u[subj == s].mean() for s in np.unique(subj)]),
            np.array([e[subj == s].mean() for s in np.unique(subj)]))
        alphas, mc, oc = sparsification_curve(u, e)
        r["sparsification"] = dict(alphas=alphas.tolist(), model=mc.tolist(), oracle=oc.tolist())
        cov, risk = risk_coverage_curve(u, e)
        r["risk_coverage"] = dict(coverages=cov.tolist(), risks=risk.tolist())
        if tag == "mc":
            r["arm_order_check"] = arm_order_check(mu, aug)
        res[tag] = r
        series[tag] = (u, e)
    series["augmenter"] = (None, e_aug)
    series["augmenter_matched17"] = (None, frame_error(aug, gt, LOWER_EXACT_IDX))
    res["bootstrap"] = cluster_bootstrap(subj, series)
    os.makedirs(out_dir, exist_ok=True)
    name = os.path.basename(npz_path).replace(".npz", "")
    with open(os.path.join(out_dir, f"metrics_{name}.json"), "w") as f:
        json.dump(res, f, indent=2)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz", nargs="+")
    ap.add_argument("--out-dir", default="outputs/opencap_phase1")
    args = ap.parse_args()
    for p in args.npz:
        r = evaluate(p, args.out_dir)
        for tag in ("mc", "en"):
            if tag in r:
                m = r[tag]
                print(f"{os.path.basename(p)} [{tag}] MPJPE={m['mpjpe_mm']:.2f} rho={m['spearman']:.3f} "
                      f"nAUSE={m['nause']:.3f} Risk@10={m['risk_at_coverage_mm']['10']:.2f} | augmenter={r['augmenter']['mpjpe_mm']:.2f}")


if __name__ == "__main__":
    main()
