"""Hybrid system: root-relative landmarks of our model + pelvis root (mid-ASIS) of the released
OpenCap augmenter. Error under the Uhlrich protocol on the 17 lateral markers (per-trial time
shift + mean-offset removal, as in uhlrich_qc.py), compared with the released augmenter
(subject-cluster bootstrap of the per-trial difference), for the ensemble and the six MC seeds.
Self-check: within-trial rho between model uncertainty (17 landmarks) and the hybrid's
Uhlrich-aligned frame error, on the paper frame set F.
HRNet, 2 cameras. Usage: python opencap_eval/hybrid.py
"""
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from opencap_eval.common import DATA_ROOT_DEFAULT, LOWER_EXACT_IDX, OUTPUT_NAMES  # noqa: E402
from opencap_eval.qc_baselines import within_trial_rho  # noqa: E402
from opencap_eval.run_inference import load_trial  # noqa: E402
from opencap_eval.uhlrich_qc import L17, aligned_framewise  # noqa: E402

CFG = "HRNet__2-cameras"
NPZ = os.path.join(ROOT, "outputs/opencap_seeds")
OUT = os.path.join(ROOT, "outputs/opencap_hybrid")
SEEDS = [42, 43, 44, 45, 46, 47]
N_BOOT, SEED = 1000, 20260727


def main():
    os.makedirs(OUT, exist_ok=True)
    idx = [OUTPUT_NAMES.index(m) for m in L17]
    z = np.load(os.path.join(NPZ, f"s42__{CFG}.npz"))
    subj, trial, frame = z["subject"], z["trial"], z["frame"]
    F = np.load(os.path.join(ROOT, "outputs/headline_numbers/frame_set_F.npy"))
    models = {"ensemble": (z["mu_en"], z["var_en"])}
    for s in SEEDS:
        zs = np.load(os.path.join(NPZ, f"s{s}__{CFG}.npz"))
        assert (zs["frame"] == frame).all()
        models[f"mc_s{s}"] = (zs["mu_mc"], zs["var_mc"])
    fw = {k: np.full(len(frame), np.nan) for k in list(models) + ["augmenter", "midhip_root_ensemble"]}
    per_trial = {k: {} for k in fw}
    for s_, t_ in sorted(set(zip(subj, trial))):
        sel = np.flatnonzero((subj == s_) & (trial == t_))
        sel = sel[np.argsort(frame[sel])]
        fr = frame[sel]
        d = load_trial(os.path.join(DATA_ROOT_DEFAULT, s_, "MarkerData", "Video", "HRNet", "2-cameras", f"{t_}_videoAndMocap.trc"))
        gt = (d["gt_c"] + d["gt_root"][:, None])[fr][:, idx] * 1000
        ests = {k: (mu[sel][:, idx] + d["aug_root"][fr][:, None]) * 1000 for k, (mu, _) in models.items()}
        ests["augmenter"] = (d["aug_c"] + d["aug_root"][:, None])[fr][:, idx] * 1000
        ests["midhip_root_ensemble"] = (models["ensemble"][0][sel][:, idx] + d["kp_root"][fr][:, None]) * 1000
        for k, est in ests.items():
            e, _ = aligned_framewise(gt, est)
            fw[k][sel] = e
            per_trial[k][(s_, t_)] = float(np.nanmean(e))
    keys = sorted(per_trial["augmenter"])
    tsub = np.array([k[0] for k in keys])
    res = {"protocol": "Uhlrich (per-trial lag <= 0.3 s + mean offset), 17 lateral markers, mean over trials, all frames",
           "n_trials": len(keys), "protocol_error_mm": {k: float(np.mean([v[t] for t in keys])) for k, v in per_trial.items()}}
    # subject-cluster bootstrap of (model - augmenter), per-trial differences averaged over trials
    rng = np.random.default_rng(SEED)
    uniq = np.unique(tsub)
    boots = [rng.choice(uniq, len(uniq)) for _ in range(N_BOOT)]
    res["diff_vs_augmenter_mm"] = {}
    for k in list(models) + ["midhip_root_ensemble"]:
        dlt = np.array([per_trial[k][t] - per_trial["augmenter"][t] for t in keys])
        bs = [np.mean(np.concatenate([dlt[tsub == s] for s in b])) for b in boots]
        res["diff_vs_augmenter_mm"][k] = dict(mean=float(dlt.mean()), ci_95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
    # same comparison restricted to the paper frame set F (per-trial means over F frames only)
    keyF = {}
    for k in ["ensemble", "augmenter"] + [f"mc_s{s}" for s in SEEDS]:
        keyF[k] = {t: float(np.nanmean(fw[k][F & (subj == t[0]) & (trial == t[1])])) for t in keys}
    resF = {}
    for k in ["ensemble"] + [f"mc_s{s}" for s in SEEDS]:
        dlt = np.array([keyF[k][t] - keyF["augmenter"][t] for t in keys])
        bs = [np.mean(np.concatenate([dlt[tsub == s] for s in b])) for b in boots]
        resF[k] = dict(model_mm=float(np.mean([keyF[k][t] for t in keys])), augmenter_mm=float(np.mean([keyF["augmenter"][t] for t in keys])),
                       mean=float(dlt.mean()), ci_95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
    res["diff_vs_augmenter_mm_on_F"] = resF
    mcv = [res["protocol_error_mm"][f"mc_s{s}"] for s in SEEDS]
    res["mc_seeds_protocol_error_mm"] = dict(mean=float(np.mean(mcv)), sd=float(np.std(mcv, ddof=1)))
    mcd = [res["diff_vs_augmenter_mm"][f"mc_s{s}"]["mean"] for s in SEEDS]
    res["mc_seeds_diff_vs_augmenter_mm"] = dict(mean=float(np.mean(mcd)), sd=float(np.std(mcd, ddof=1)),
                                                 n_ci_excluding_0=int(sum(not (b["ci_95"][0] <= 0 <= b["ci_95"][1])
                                                                          for k, b in res["diff_vs_augmenter_mm"].items() if k.startswith("mc_"))))
    # self-check on the hybrid output (frame set F)
    key = np.char.add(np.char.add(subj, "/"), trial)
    L = LOWER_EXACT_IDX
    sc = {}
    for k, (mu, var) in models.items():
        u = var[:, L].mean(axis=(1, 2))[F]
        e = fw[k][F]
        ok = np.isfinite(e)
        sc[k] = dict(rho_within_trial=within_trial_rho(u[ok], e[ok], key[F][ok])[0],
                     rho_global=float(spearmanr(u[ok], e[ok]).correlation), n=int(ok.sum()))
    res["selfcheck_hybrid_uhlrich_F"] = sc
    w = [sc[f"mc_s{s}"]["rho_within_trial"] for s in SEEDS]
    res["selfcheck_mc_seeds_rho_within_trial"] = dict(mean=float(np.mean(w)), sd=float(np.std(w, ddof=1)))
    json.dump(res, open(os.path.join(OUT, "hybrid.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items()}, indent=1)[:4000])


if __name__ == "__main__":
    main()
