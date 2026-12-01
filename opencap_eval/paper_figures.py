"""Figures for the ESWA manuscript (frame set F, 17 landmarks, root-relative unless stated).

fig_risk_coverage.pdf : (a) own-error risk-coverage, ensemble vs MC (6 seeds, band) vs random/oracle;
                        (b) QC of the released augmenter: augmenter error vs coverage when frames are
                            ranked by ensemble uncertainty, released IK residual, rank average of the
                            existing checks, existing checks + uncertainty; root-relative and Uhlrich.
fig_shift.pdf         : within-group rho, training domain (within clip, within dataset) vs OpenCap
                        (within trial), MC seeds vs ensemble.
Usage: python opencap_eval/paper_figures.py
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from opencap_eval.common import LOWER_EXACT_IDX  # noqa: E402
from opencap_eval.metrics import frame_error  # noqa: E402
from opencap_eval.qc_baselines import pct_rank, trial_scores  # noqa: E402

OUT = os.path.join(os.environ.get("UAM_PAPER_DIR", os.path.join(ROOT, "paper/manuscript_eswa")), "figures")
NPZ = os.path.join(ROOT, "outputs/opencap_seeds")
CFG = "HRNet__2-cameras"
SEEDS = [42, 43, 44, 45, 46, 47]
EXISTING = ["ik_rms", "ik_max", "acc_mean", "jerk_mean", "jerk_max", "bone_mean", "bone_max", "det_disagree"]
COV = np.linspace(0.05, 1.0, 39)
C = dict(en="#1b6ca8", mc="#d1495b", ik="#6c757d", ex="#8f6bb3", exu="#2a9d8f", rnd="#999999")


def curve(u, e):
    o = np.argsort(u, kind="stable")
    cs = np.cumsum(e[o]) / np.arange(1, len(e) + 1)
    return np.array([cs[max(0, int(round(c * len(e))) - 1)] for c in COV])


def main():
    os.makedirs(OUT, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "font.family": "sans-serif"})
    F = np.load(os.path.join(ROOT, "outputs/headline_numbers/frame_set_F.npy"))
    z = np.load(os.path.join(NPZ, f"s42__{CFG}.npz"))
    L = LOWER_EXACT_IDX
    subj, trial, frame = z["subject"], z["trial"], z["frame"]
    key = np.char.add(np.char.add(subj, "/"), trial)
    gt = z["gt_c"][F]
    e_en = frame_error(z["mu_en"][F], gt, L)
    u_en = z["var_en"][F][:, L].mean(axis=(1, 2))
    mc_curves = []
    for s in SEEDS:
        zs = np.load(os.path.join(NPZ, f"s{s}__{CFG}.npz"))
        mc_curves.append(curve(zs["var_mc"][F][:, L].mean(axis=(1, 2)), frame_error(zs["mu_mc"][F], gt, L)))
    mc_curves = np.array(mc_curves)
    # baselines for the QC panel
    B = {k: np.full(len(frame), np.nan) for k in EXISTING + ["_aug_err_uhlrich"]}
    for k_ in np.unique(key[F]):
        s_, t_ = k_.split("/")
        sel = np.flatnonzero(key == k_)
        T = trial_scores("HRNet", "2-cameras", s_, t_)
        for name in B:
            B[name][sel] = T[name][frame[sel]]
    B = {k: v[F] for k, v in B.items()}
    e_aug = frame_error(z["aug_c"][F], gt, L)
    ra_x = np.nanmean(np.stack([pct_rank(B[k]) for k in EXISTING]), 0)
    ra_xu = np.nanmean(np.stack([pct_rank(B[k]) for k in EXISTING] + [pct_rank(u_en)]), 0)

    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4))
    a = ax[0]
    a.fill_between(COV * 100, mc_curves.min(0), mc_curves.max(0), color=C["mc"], alpha=0.25, lw=0)
    a.plot(COV * 100, mc_curves.mean(0), color=C["mc"], label="MC dropout (6 seeds)")
    a.plot(COV * 100, curve(u_en, e_en), color=C["en"], label="Deep ensemble")
    a.plot(COV * 100, curve(e_en, e_en), color="k", ls=":", lw=0.8, label="Oracle (ensemble)")
    a.axhline(e_en.mean(), color=C["rnd"], ls="--", lw=0.8, label="Random (ensemble)")
    a.set(xlabel="Coverage (%)", ylabel="Mean landmark error (mm)", title="(a) Model's own error")
    a.legend(frameon=False, fontsize=6)
    for j, (e, ttl) in enumerate(((e_aug, "(b) Augmenter QC, root-relative"),
                                  (B["_aug_err_uhlrich"], "(c) Augmenter QC, Uhlrich"))):
        a = ax[j + 1]
        a.axvspan(50, 75, color="#f2e8cf", alpha=0.6, lw=0)
        a.plot(COV * 100, curve(u_en, e), color=C["en"], label="Ensemble uncertainty")
        a.plot(COV * 100, curve(B["ik_rms"], e), color=C["ik"], label="IK residual (released)")
        a.plot(COV * 100, curve(ra_x, e), color=C["ex"], ls="-.", label="Existing checks (rank avg.)")
        a.plot(COV * 100, curve(ra_xu, e), color=C["exu"], label="Existing checks + uncertainty")
        a.axhline(e.mean(), color=C["rnd"], ls="--", lw=0.8, label="Random")
        a.set(xlabel="Coverage (%)", title=ttl)
        if j == 0:
            a.set_ylabel("Augmenter error (mm)")
            a.legend(frameon=False, fontsize=5.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_risk_coverage.pdf"))
    plt.close(fig)

    # ---- shift figure ---------------------------------------------------------------
    comp = json.load(open(os.path.join(ROOT, "outputs/revision2_composition_final/composition.json")))
    H = json.load(open(os.path.join(ROOT, "outputs/headline_numbers/headline_numbers.json")))
    st = lambda n: comp[n]["exact17_matched"]["stratified"]
    groups = [("Training domain\nwithin clip", [st(f"lstm_mc_canon_s{s}")["within_clip_rho_mean"] for s in SEEDS],
               st("deep_ensemble_canon")["within_clip_rho_mean"]),
              ("Training domain\nwithin dataset", [st(f"lstm_mc_canon_s{s}")["within_dataset_pooled_percentile_rho"] for s in SEEDS],
               st("deep_ensemble_canon")["within_dataset_pooled_percentile_rho"]),
              ("Smartphone video\nwithin trial", H["own_rho_within_trial_mc_seeds"]["per_seed"], H["own_rho_within_trial_ensemble"])]
    fig, a = plt.subplots(figsize=(3.4, 2.4))
    for i, (lab, mc, en) in enumerate(groups):
        a.scatter(np.full(len(mc), i - 0.12) + np.linspace(-0.04, 0.04, len(mc)), mc, color=C["mc"], s=12,
                  label="MC dropout (seeds)" if i == 0 else None)
        a.scatter([i + 0.12], [en], color=C["en"], marker="D", s=22, label="Deep ensemble" if i == 0 else None)
    a.set_xticks(range(len(groups)), [g[0] for g in groups])
    a.set_ylabel("Spearman ρ (uncertainty vs error)")
    a.set_ylim(0, 0.6)
    a.legend(frameon=False, fontsize=6, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_shift.pdf"))
    plt.close(fig)
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
