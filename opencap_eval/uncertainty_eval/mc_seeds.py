"""Part IV. Variability of rho_trial of MC dropout with the sampling seed (0-4), HRNet 2 cameras, networks 43-57, W and S19, 50 samples; everything else as in claims9.py. Output: mc_seeds.json
Environment: LABVALIDATION_DIR, UAM_CKPT_DIR=checkpoints, W = workers."""
import json, os, platform, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(_v, "1")
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "../revision_checks")]
from rc_common import rho_groups, subj_of, boot_mean, summ, sdiff, ROOT
from configs9 import C, MAIN, K0, windows
from claims9 import frame_err
from video_inference import frame_rows
from opencap_eval.common import LOWER_EXACT_IDX as L
from concurrent.futures import ProcessPoolExecutor
import numpy as np
SER = dict(A=range(43, 48), B=range(48, 53), C=range(53, 58)); TS = range(5); Z = None


def setup():
    """rows, inputs and mask (F, frame >= 19) of the two inferences"""
    z = np.load(f"{C}/pred9/{MAIN}.npz"); meta, per, _ = windows(MAIN); F = np.load(ROOT + "/outputs/headline_numbers/frame_set_F.npy"); out = {}
    ks, fs = z["S/key"], z["S/frame"]; ok = set(zip(ks[F].tolist(), fs[F].tolist()))
    for m, sch, k in (("W", "overlap", K0), ("S", "standard", 0)):
        jobs, rows = frame_rows(meta, per, k, sch); w, p, *_ = (np.array(x) for x in zip(*rows)); key, fr = z[m + "/key"], z[m + "/frame"]; assert len(w) == len(key)
        out[m] = dict(X=np.stack([per[s, t]["kp_c"][a:a + 60] for s, t, a in jobs]).astype(np.float32), w=w, p=p, key=key, gt=z[m + "/gt"], det=z[m + "/det"].astype(np.float64), u0=z[m + "/mc_u"], mu0=z[m + "/mc_mu"],
                      mask=np.array([q in ok for q in zip(key.tolist(), fr.tolist())]) & (fr >= 19))
    return out


def rho(m, u, e): d = Z[m]; q = d["mask"]; n, r = rho_groups(u[q], e[q], d["key"][q]); return n, r


def f(a):
    import torch
    from lib.paths import ckpt
    from opencap_eval.run_inference import load_model, predict_mc
    m, s, ts = a; torch.set_num_threads(1); d = Z[m]; mu, v = predict_mc(load_model(ckpt(s), torch.device("cpu")), d["X"], torch.device("cpu"), M=50, seed=ts)
    return a, rho(m, v[d["w"], d["p"]][:, L].mean((1, 2)), frame_err(mu[d["w"], d["p"]][:, L], d["gt"]))[1]


if __name__ == "__main__":
    import torch
    Z = setup(); R = {}; N = rho("S", Z["S"]["u0"][0], frame_err(Z["S"]["mu0"][0], Z["S"]["gt"]))[0]; si = subj_of(N)
    with ProcessPoolExecutor(int(os.environ.get("W", 24))) as ex:
        for a, r in ex.map(f, [(m, s, t) for t in TS for s in range(43, 58) for m in "WS"]): R[a] = r
    chk = max(np.nanmax(np.abs(R[m, s, 0] - rho(m, Z[m]["u0"][s - 43], frame_err(Z[m]["mu0"][s - 43], Z[m]["gt"]))[1])) for m in "WS" for s in range(43, 58))
    ens = {(m, q): rho(m, (p := Z[m]["det"][[s - 43 for s in S]]).var(0).astype(np.float32).mean((1, 2)), frame_err(p.mean(0).astype(np.float32), Z[m]["gt"]))[1] for m in "WS" for q, S in SER.items()}
    old = json.load(open(ROOT + "/outputs/uncertainty_eval/claims.json")); o = {}; st = lambda v: dict(values=[float(x) for x in v], mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)), min=float(min(v)), max=float(max(v)))
    for q, S in SER.items():
        mc = {(m, t): np.mean([R[m, s, t] for s in S], 0) for m in "WS" for t in TS}; d = o[q] = {}
        for m, nm in (("W", "W"), ("S", "S19")):
            b = [summ(boot_mean(mc[m, t], si)) for t in TS]; d[nm] = dict(rho_mc=st([x["estimate"] for x in b]), rho_mc_by_seed=b, one_network_sd=float(np.mean([np.std([np.nanmean(R[m, s, t]) for t in TS], ddof=1) for s in S])),
                stored_other_machine=(v := old["cells"][f"{q}|{nm}"]["rho RR mc"]["estimate"]), stored_inside_range=bool(min(x["estimate"] for x in b) <= v <= max(x["estimate"] for x in b)),
                ens_minus_mc=[summ(boot_mean(ens[m, q] - mc[m, t], si)) for t in TS])
        c = [sdiff(boot_mean(ens["S", q] - mc["S", t], si), boot_mean(ens["W", q] - mc["W", t], si)) for t in TS]; d["advantage_S19_minus_W"] = dict(by_seed=c, **st([x["estimate"] for x in c]), claim2_true_for_all_seeds=all(x["ci_95"][0] > 0 for x in c))
    json.dump(dict(meta=dict(machine=platform.platform(), cpu="Intel Xeon Silver 4110", torch=torch.__version__, numpy=np.__version__, mc_samples=50, sampling_seeds=list(TS), paper_seed=0, trials=len(N), max_abs_difference_per_trial_seed0_vs_stored=float(chk),
        tolerance_of_part_III=.002, tolerance_exceeded=True), series=o), open(ROOT + "/outputs/uncertainty_eval/mc_seeds.json", "w"), indent=1)
    print("seed 0 vs stored", chk, len(N))
    for q, d in o.items():
        for m in ("W", "S19"): x = d[m]; print(q, m, {k: round(v, 4) if k != "values" else np.round(v, 4).tolist() for k, v in x["rho_mc"].items()}, "Mac", round(x["stored_other_machine"], 4), x["stored_inside_range"], "sd one net", round(x["one_network_sd"], 4), "adv", [round(y["estimate"], 3) for y in x["ens_minus_mc"]])
        x = d["advantage_S19_minus_W"]; print("   S19-W", np.round(x["values"], 4), "sd", round(x["sd"], 4), x["claim2_true_for_all_seeds"], [np.round(y["ci_95"], 3).tolist() for y in x["by_seed"]])
