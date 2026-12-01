"""Leave-one-member-out (LOO) deep ensembles on OpenCap (HRNet, 2 cameras).

--stage predict : per-member deterministic predictions on the same frames as s42__HRNet__2-cameras.npz;
                  writes outputs/opencap_loo/loo__HRNet__2-cameras.npz with mu_loo4X / var_loo4X
                  (4-member mean and variance, member 4X left out) and checks that the 5-member
                  mean/variance reproduce mu_en / var_en of the main run.
--stage members : recovers the five individual members from the stored means,
                  member_j = 5 * mu_en - 4 * mu_loo_j, and writes members__HRNet__2-cameras.npz with
                  mu_m4X (input to ik_export_trc.py, sources hyb_m4X; used by joint_angles.py for the
                  spread of joint angles across members).
--stage analyze : for each LOO ensemble, on frame set F (17 landmarks):
                  own-error ranking (root-relative): rho within trial, global rho, nAUSE, error at
                  100/75/50 % coverage, AUROC/AP (p90, LOSO);
                  self-check vs IK residual of its own markers (root-relative and hybrid/Uhlrich);
                  hybrid error (Uhlrich protocol, full trials) vs released augmenter with bootstrap.
                  IK must have been run on the LOO markers (ik_export_trc.py + ik_run.py, sources loo4X).
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
CFG = "HRNet__2-cameras"
OUT = os.path.join(ROOT, "outputs/opencap_loo")
from lib.paths import ENSEMBLE_SEEDS, ckpt  # noqa: E402
MEMBERS = {s: ckpt(s) for s in ENSEMBLE_SEEDS}


def predict():
    import torch
    from opencap_eval.common import DATA_ROOT_DEFAULT
    from opencap_eval.run_inference import build_windows, load_model, predict_ensemble, unwindow
    torch.set_num_threads(8)
    dev = torch.device("cpu")
    X, meta, per_trial = build_windows(DATA_ROOT_DEFAULT, "HRNet", "2-cameras")
    rows = unwindow(None, meta, per_trial)
    k_idx = np.array([r[0] for r in rows]); f_idx = np.array([r[1] for r in rows])
    z = np.load(os.path.join(ROOT, f"outputs/opencap_seeds/s42__{CFG}.npz"))
    assert (np.array([r[5] for r in rows]) == z["frame"]).all() and (np.array([r[3] for r in rows]) == z["trial"]).all()
    mus = {}
    for s, ck in MEMBERS.items():
        mu, _ = predict_ensemble([load_model(os.path.join(ROOT, ck), dev)], X, dev)
        mus[s] = mu[k_idx, f_idx]
        print("member", s, "done", flush=True)
    st = np.stack([mus[s] for s in MEMBERS])
    chk = dict(max_abs_mean_diff_m=float(np.abs(st.mean(0) - z["mu_en"]).max()),
               max_abs_var_diff_m2=float(np.abs(st.var(0) - z["var_en"]).max()))
    print("check vs main ensemble:", chk, flush=True)
    out = dict(subject=z["subject"], trial=z["trial"], frame=z["frame"])
    for j, s in enumerate(MEMBERS):
        keep = [i for i in range(len(MEMBERS)) if i != j]
        out[f"mu_loo{s}"] = st[keep].mean(0).astype(np.float32)
        out[f"var_loo{s}"] = st[keep].var(0).astype(np.float32)
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, f"loo__{CFG}.npz"), **out)
    json.dump(chk, open(os.path.join(OUT, "check_vs_main_ensemble.json"), "w"), indent=1)


def members():
    z = np.load(os.path.join(ROOT, f"outputs/opencap_seeds/s42__{CFG}.npz"))
    zl = np.load(os.path.join(OUT, f"loo__{CFG}.npz"))
    out = dict(subject=z["subject"], trial=z["trial"], frame=z["frame"])
    mus = []
    for s in MEMBERS:
        out[f"mu_m{s}"] = (5 * z["mu_en"].astype(np.float64) - 4 * zl[f"mu_loo{s}"]).astype(np.float32)
        mus.append(out[f"mu_m{s}"])
    st = np.stack(mus)
    print("check mean", float(np.abs(st.mean(0) - z["mu_en"]).max()), "var", float(np.abs(st.var(0) - z["var_en"]).max()))
    np.savez_compressed(os.path.join(OUT, f"members__{CFG}.npz"), **out)


def analyze():
    from scipy.stats import spearmanr  # noqa: F401
    from opencap_eval.common import DATA_ROOT_DEFAULT, LOWER_EXACT_IDX, OUTPUT_NAMES
    from opencap_eval.ik_model_analysis import ik_scores
    from opencap_eval.metrics import frame_error
    from opencap_eval.qc_baselines import boot_delta, evaluate, loso_labels
    from opencap_eval.run_inference import load_trial
    from opencap_eval.uhlrich_qc import L17, aligned_framewise
    L = LOWER_EXACT_IDX
    idx = [OUTPUT_NAMES.index(m) for m in L17]
    z = np.load(os.path.join(ROOT, f"outputs/opencap_seeds/s42__{CFG}.npz"))
    zl = np.load(os.path.join(OUT, f"loo__{CFG}.npz"))
    subj, trial, frame = z["subject"], z["trial"], z["frame"]
    key = np.char.add(np.char.add(subj, "/"), trial)
    F = np.load(os.path.join(ROOT, "outputs/headline_numbers/frame_set_F.npy"))
    gt = z["gt_c"]
    n = len(frame)
    res = {}
    trials = sorted(set(zip(subj, trial)))
    tsub = np.array([t[0] for t in trials])
    rng = np.random.default_rng(20260727)
    boots = [rng.choice(np.unique(tsub), len(np.unique(tsub))) for _ in range(1000)]
    for s in MEMBERS:
        tag = f"loo{s}"
        mu, var = zl[f"mu_{tag}"], zl[f"var_{tag}"]
        u = var[:, L].mean(axis=(1, 2))
        e = frame_error(mu, gt, L)
        ik = np.full(n, np.nan); e_hyb = np.full(n, np.nan); e_aug = np.full(n, np.nan)
        pt_h, pt_a = {}, {}
        for s_, t_ in trials:
            sel = np.flatnonzero((subj == s_) & (trial == t_))
            sel = sel[np.argsort(frame[sel])]
            fr = frame[sel]
            d = load_trial(os.path.join(DATA_ROOT_DEFAULT, s_, "MarkerData", "Video", "HRNet", "2-cameras", f"{t_}_videoAndMocap.trc"))
            ik[sel] = ik_scores(tag, s_, t_, d["t"][fr])["ik_rms"]
            g = (d["gt_c"] + d["gt_root"][:, None])[fr][:, idx] * 1000
            e_hyb[sel], _ = aligned_framewise(g, (mu[sel][:, idx] + d["aug_root"][fr][:, None]) * 1000)
            e_aug[sel], _ = aligned_framewise(g, (d["aug_c"] + d["aug_root"][:, None])[fr][:, idx] * 1000)
            pt_h[(s_, t_)] = float(np.nanmean(e_hyb[sel])); pt_a[(s_, t_)] = float(np.nanmean(e_aug[sel]))
        r = {}
        m = F & np.isfinite(ik)
        tr, sb = key[m], subj[m]
        r["own_root_relative"] = evaluate(u[m], e[m], tr, loso_labels(e[m], sb))
        r["selfcheck_root_relative"] = dict(unc=r["own_root_relative"], ik=evaluate(ik[m], e[m], tr, loso_labels(e[m], sb)),
                                            boot_unc_minus_ik=boot_delta(u[m], ik[m], e[m], tr, sb))
        mh = m & np.isfinite(e_hyb)
        trh, sbh = key[mh], subj[mh]
        r["selfcheck_hybrid_uhlrich"] = dict(unc=evaluate(u[mh], e_hyb[mh], trh, loso_labels(e_hyb[mh], sbh)),
                                             ik=evaluate(ik[mh], e_hyb[mh], trh, loso_labels(e_hyb[mh], sbh)),
                                             boot_unc_minus_ik=boot_delta(u[mh], ik[mh], e_hyb[mh], trh, sbh))
        dlt = np.array([pt_h[t] - pt_a[t] for t in trials])
        bs = [np.mean(np.concatenate([dlt[tsub == x] for x in b])) for b in boots]
        r["hybrid_uhlrich_full_trials"] = dict(model_mm=float(np.mean(list(pt_h.values()))), augmenter_mm=float(np.mean(list(pt_a.values()))),
                                               diff_mm=float(dlt.mean()), ci_95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
        res[tag] = r
        print(tag, "own rho_trial %.3f" % r["own_root_relative"]["rho_within_trial"],
              "IK %.3f" % r["selfcheck_root_relative"]["ik"]["rho_within_trial"],
              "hyb unc %.3f IK %.3f" % (r["selfcheck_hybrid_uhlrich"]["unc"]["rho_within_trial"], r["selfcheck_hybrid_uhlrich"]["ik"]["rho_within_trial"]),
              "hyb diff %.2f %s" % (r["hybrid_uhlrich_full_trials"]["diff_mm"], r["hybrid_uhlrich_full_trials"]["ci_95"]), flush=True)
    # aggregate mean +- SD over the 5 LOO ensembles
    agg = {}
    def put(path, vals):
        v = np.array(vals, float)
        agg[path] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)), min=float(v.min()), max=float(v.max()))
    for blk in ("own_root_relative",):
        for k in ("rho_within_trial", "rho", "nause", "risk@100", "risk@75", "risk@50", "auroc_p90", "ap_p90"):
            put(f"{blk}.{k}", [res[t][blk][k] for t in res])
    for blk in ("selfcheck_root_relative", "selfcheck_hybrid_uhlrich"):
        for sig in ("unc", "ik"):
            for k in ("rho_within_trial", "rho", "nause"):
                put(f"{blk}.{sig}.{k}", [res[t][blk][sig][k] for t in res])
        put(f"{blk}.delta_rho_within_trial", [res[t][blk]["boot_unc_minus_ik"]["rho_within_trial"]["median"] for t in res])
        put(f"{blk}.delta_ci_low", [res[t][blk]["boot_unc_minus_ik"]["rho_within_trial"]["ci_95"][0] for t in res])
    put("hybrid.diff_mm", [res[t]["hybrid_uhlrich_full_trials"]["diff_mm"] for t in res])
    put("hybrid.ci_high", [res[t]["hybrid_uhlrich_full_trials"]["ci_95"][1] for t in res])
    put("hybrid.ci_low", [res[t]["hybrid_uhlrich_full_trials"]["ci_95"][0] for t in res])
    res["aggregate_mean_sd_over_5_loo"] = agg
    json.dump(res, open(os.path.join(OUT, "loo_opencap.json"), "w"), indent=1)
    for k, v in agg.items():
        print(k, "%.3f ± %.3f [%.3f, %.3f]" % (v["mean"], v["sd"], v["min"], v["max"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["predict", "members", "analyze"], required=True)
    a = ap.parse_args()
    {"predict": predict, "members": members, "analyze": analyze}[a.stage]()
