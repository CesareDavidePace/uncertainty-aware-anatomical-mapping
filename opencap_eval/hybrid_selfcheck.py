"""Hybrid system (model landmarks at the augmenter's mid-ASIS), Uhlrich protocol, frame set F.

(a) Self-check (extension of Table 3): ranking of the hybrid's Uhlrich-aligned 17-landmark error by
    model uncertainty vs by the OpenSim IK residual computed on the hybrid markers (released scaled
    models and IK setups), for the ensemble and MC seed 42; subject-cluster bootstrap of differences.
(b) Hybrid mode vs monitor mode: within-trial rho of the hybrid self-check (ensemble uncertainty vs
    hybrid error) against the best signals for screening the released augmenter (target: augmenter
    error, Uhlrich protocol): released IK residual (RMS, max), model-augmenter disagreement, ensemble
    uncertainty. Different targets on the same trials: bootstrap resamples participants and
    differences the mean per-trial rho.
Usage: python opencap_eval/hybrid_selfcheck.py
"""
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from opencap_eval.common import DATA_ROOT_DEFAULT, LOWER_EXACT_IDX, OUTPUT_NAMES  # noqa: E402
from opencap_eval.ik_model_analysis import ik_scores  # noqa: E402
from opencap_eval.qc_baselines import boot_delta, evaluate, loso_labels, pct_rank, trial_scores  # noqa: E402
from opencap_eval.run_inference import load_trial  # noqa: E402
from opencap_eval.uhlrich_qc import L17, aligned_framewise  # noqa: E402

CFG = "HRNet__2-cameras"
NPZ = os.path.join(ROOT, "outputs/opencap_seeds")
OUT = os.path.join(ROOT, "outputs/opencap_hybrid")
N_BOOT, SEED = 1000, 20260727


def per_trial_rho(u, e, trials):
    out = {}
    for t in np.unique(trials):
        m = (trials == t) & np.isfinite(u) & np.isfinite(e)
        if m.sum() >= 30 and np.ptp(u[m]) > 0:
            out[t] = spearmanr(u[m], e[m]).correlation
    return out


def boot_rho_diff(ra, rb, tsubj, n_boot=N_BOOT, seed=SEED):
    """Participant-cluster bootstrap of mean per-trial rho(a) - mean per-trial rho(b)."""
    trials = sorted(set(ra) & set(rb))
    a = np.array([ra[t] for t in trials]); b = np.array([rb[t] for t in trials])
    s = np.array([tsubj[t] for t in trials]); uniq = np.unique(s)
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        ss = rng.choice(uniq, len(uniq))
        idx = np.concatenate([np.flatnonzero(s == x) for x in ss])
        d.append(np.nanmean(a[idx]) - np.nanmean(b[idx]))
    return dict(diff=float(np.nanmean(a) - np.nanmean(b)), ci_95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                a=float(np.nanmean(a)), b=float(np.nanmean(b)), n_trials=len(trials))


def main():
    os.makedirs(OUT, exist_ok=True)
    idx = [OUTPUT_NAMES.index(m) for m in L17]
    L = LOWER_EXACT_IDX
    z = np.load(os.path.join(NPZ, f"s42__{CFG}.npz"))
    subj, trial, frame = z["subject"], z["trial"], z["frame"]
    key = np.char.add(np.char.add(subj, "/"), trial)
    F = np.load(os.path.join(ROOT, "outputs/headline_numbers/frame_set_F.npy"))
    mus = {"en": z["mu_en"], "mc": z["mu_mc"]}
    n = len(frame)
    E = {k: np.full(n, np.nan) for k in ("hyb_en", "hyb_mc", "aug")}
    S = {k: np.full(n, np.nan) for k in ("ik_rms_hyb_en", "ik17_hyb_en", "ik_rms_hyb_mc", "ik17_hyb_mc",
                                          "ik_rms_released", "ik_max_released")}
    for k_ in np.unique(key):
        s_, t_ = k_.split("/")
        sel = np.flatnonzero(key == k_)
        sel = sel[np.argsort(frame[sel])]
        fr = frame[sel]
        d = load_trial(os.path.join(DATA_ROOT_DEFAULT, s_, "MarkerData", "Video", "HRNet", "2-cameras", f"{t_}_videoAndMocap.trc"))
        gt = (d["gt_c"] + d["gt_root"][:, None])[fr][:, idx] * 1000
        for tag in ("en", "mc"):
            E[f"hyb_{tag}"][sel], _ = aligned_framewise(gt, (mus[tag][sel][:, idx] + d["aug_root"][fr][:, None]) * 1000)
            sc = ik_scores(f"hyb_{tag}", s_, t_, d["t"][fr])
            S[f"ik_rms_hyb_{tag}"][sel], S[f"ik17_hyb_{tag}"][sel] = sc["ik_rms"], sc["ik17"]
        E["aug"][sel], _ = aligned_framewise(gt, (d["aug_c"] + d["aug_root"][:, None])[fr][:, idx] * 1000)
        T = trial_scores("HRNet", "2-cameras", s_, t_)
        S["ik_rms_released"][sel], S["ik_max_released"][sel] = T["ik_rms"][fr], T["ik_max"][fr]
    m = F & np.all([np.isfinite(v) for v in list(E.values()) + list(S.values())], 0)
    tr, sb = key[m], subj[m]
    tsubj = {t: t.split("/")[0] for t in np.unique(tr)}
    u = {"en": z["var_en"][:, L].mean(axis=(1, 2))[m], "mc": z["var_mc"][:, L].mean(axis=(1, 2))[m]}
    res = {"n_frames": int(m.sum()), "n_F": int(F.sum()), "note": "Uhlrich protocol (per-trial lag + mean offset), 17 lateral markers"}
    # (a) self-check table
    res["selfcheck"] = {}
    for tag in ("en", "mc"):
        e = E[f"hyb_{tag}"][m]
        M = {"unc": u[tag], "ik_rms (hybrid markers)": S[f"ik_rms_hyb_{tag}"][m], "ik17 (hybrid markers)": S[f"ik17_hyb_{tag}"][m]}
        M["rankavg(unc, ik_rms)"] = 0.5 * (pct_rank(M["unc"]) + pct_rank(M["ik_rms (hybrid markers)"]))
        y = loso_labels(e, sb)
        res["selfcheck"][tag] = {"metrics": {k: evaluate(v, e, tr, y) for k, v in M.items()},
                                 "boot_unc_minus_ik_rms": boot_delta(M["unc"], M["ik_rms (hybrid markers)"], e, tr, sb),
                                 "boot_rankavg_minus_unc": boot_delta(M["rankavg(unc, ik_rms)"], M["unc"], e, tr, sb)}
    # check: IK on hybrid markers vs IK on mid-hip-placed markers (rigid per-frame shift)
    ik_mid = np.full(n, np.nan)
    for k_ in np.unique(key):
        s_, t_ = k_.split("/")
        sel = np.flatnonzero(key == k_)
        d = load_trial(os.path.join(DATA_ROOT_DEFAULT, s_, "MarkerData", "Video", "HRNet", "2-cameras", f"{t_}_videoAndMocap.trc"))
        ik_mid[sel] = ik_scores("en", s_, t_, d["t"][frame[sel]])["ik_rms"]
    dd = np.abs(ik_mid[m] - S["ik_rms_hyb_en"][m])
    res["check_ik_hybrid_vs_midhip_en_mm"] = dict(median=float(np.nanmedian(dd)), p99=float(np.nanpercentile(dd, 99)), max=float(np.nanmax(dd)))
    # (b) hybrid self-check vs monitor-mode signals
    ra_h = per_trial_rho(u["en"], E["hyb_en"][m], tr)
    e_aug = E["aug"][m]
    mon = {"ik_rms_released": S["ik_rms_released"][m], "ik_max_released": S["ik_max_released"][m],
           "model_augmenter_disagreement": np.linalg.norm(z["mu_en"][m][:, L] - z["aug_c"][m][:, L], axis=-1).mean(1),
           "unc_ensemble": u["en"]}
    res["hybrid_vs_monitor"] = {k: boot_rho_diff(ra_h, per_trial_rho(v, e_aug, tr), tsubj) for k, v in mon.items()}
    json.dump(res, open(os.path.join(OUT, "hybrid_selfcheck.json"), "w"), indent=1)
    for tag in ("en", "mc"):
        print(tag, {k: (round(v["rho_within_trial"], 3), round(v["rho"], 3), round(v["nause"], 3)) for k, v in res["selfcheck"][tag]["metrics"].items()})
        print("  unc-ik", {k: (round(x["median"], 3), [round(c, 3) for c in x["ci_95"]]) for k, x in res["selfcheck"][tag]["boot_unc_minus_ik_rms"].items()})
        print("  rankavg-unc", {k: (round(x["median"], 3), [round(c, 3) for c in x["ci_95"]]) for k, x in res["selfcheck"][tag]["boot_rankavg_minus_unc"].items()})
    print("IK hybrid vs midhip", res["check_ik_hybrid_vs_midhip_en_mm"])
    for k, v in res["hybrid_vs_monitor"].items():
        print("hybrid selfcheck vs", k, {kk: (round(x, 3) if isinstance(x, float) else x) for kk, x in v.items()})
    print("n", res["n_frames"], "of F", res["n_F"])


if __name__ == "__main__":
    main()
