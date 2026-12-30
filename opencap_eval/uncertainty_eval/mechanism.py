"""Part III.1. Does the shared share explain why the variance ranks the frames badly? HRNet, 2 cameras, inference W, 153 primary trials. Definitions and conditions: PROTOCOL.md III.1.
mechanism.py predict  -> cache/mechanism.pkl (members, v0.3, separate 60-frame windows); mechanism.py -> mechanism.json (needs cache/train_shared.npz from train_shared.py)."""
import json, os, pickle, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shared9 import *  # noqa: F403
from nets import KerasLSTM, FL, L2, INPUT_KEYPOINTS, AUGMENTER_NAMES, load_model
from run_conditions import L
from ideal import OUTPUT_NAMES
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import spearmanr
import torch
O = ROOT + "/outputs/uncertainty_eval"; K0 = 19; SER = dict(A=slice(0, 5), B=slice(5, 10), C=slice(10, 15)); SUB = shared.SUB; REF = ("R1", "R2"); ACT = ("drop jumps", "squats, sit-to-stand", "walking"); _N = {}
act = lambda t: ACT[0] if t[:2] == "DJ" else ACT[2] if t.startswith("walk") else ACT[1]


def one(a):
    k, q = a; torch.set_num_threads(1)
    if not _N: _N["n"] = [load_model(f"{ROOT}/checkpoints/lstm_s{s}.ckpt", "cpu") for s in range(43, 58)]; _N["v"] = KerasLSTM("v0.3_lower")
    n = q["n"]; ev = q["ev"].copy(); ev[:K0] = False; o = dict(ev=ev, Rm=q["Rm"][ev], **{r: q[r][:, L][ev] for r in REF}); c = lambda P: P - P[..., :2, :].mean(-2, keepdims=True)

    def run(x):
        with torch.no_grad(): return np.stack([(y[0] if isinstance(y, (tuple, list)) else y).numpy().astype(float) for y in (net(torch.from_numpy(x)) for net in _N["n"])])
    for cond in "VI":
        X = (q[cond] - q[cond][:, 5:6]).astype(np.float32); p = shared.plan(n, "W"); Y = run(np.stack([X[s:s + l] for s, l, _ in p])); P = np.full((15, n, 43, 3), np.nan)
        for j, (s, _, f) in enumerate(p): P[:, f] = Y[:, j, f - s]
        o[cond] = c(P)[:, ev][:, :, L]; Z = np.concatenate([((q[cond][:, [INPUT_KEYPOINTS.index(m) for m in FL]] - q[cond][:, 5:6]) / q["h"]).reshape(n, -1), np.full((n, 1), q["h"]), np.full((n, 1), q["m"])], 1); y = _N["v"](Z[None])[0].reshape(n, -1, 3) * q["h"]
        o["v" + cond] = c(y[:, :21])[:, [L2.index(AUGMENTER_NAMES[i].replace("_study", "")) for i in L]][ev]
        if cond == "V" and n >= 60: st = np.arange(0, n - 59, 60); o["win"] = c(run(np.stack([X[s:s + 60] for s in st])))[:, :, K0:, L]; o["wev"] = np.stack([q["ev"][s + K0:s + 60] for s in st]); o.update({"w" + r: np.stack([q[r][s + K0:s + 60][:, L] for s in st]) for r in REF})
    return k, o


W1 = np.vstack([np.ones(10), (lambda g: np.stack([np.bincount(g.choice(10, 10), minlength=10) for _ in range(2000)]))(np.random.default_rng(20260727))]).astype(float)
ci = lambda r: dict(estimate=float(r[0]), ci_95=[float(x) for x in np.nanpercentile(r[1:], [2.5, 97.5])]); lo, hi = (lambda d: d["ci_95"][0]), (lambda d: d["ci_95"][1])


def mean_b(v, s):
    """mean over the trials (rows) and its bootstrap over the participants; v (trials, ...)"""
    v = np.asarray(v, float); g = np.isfinite(v); S = lambda x: np.stack([x[s == j].sum(0) for j in range(10)])
    with np.errstate(invalid="ignore"): return np.tensordot(W1, S(np.where(g, v, 0)), 1) / np.tensordot(W1, S(g.astype(float)), 1)


def rho(u, e): g = np.isfinite(e); return spearmanr(u[g], e[g]).correlation if g.sum() >= 30 else np.nan
def moments(m, Y):
    """mean over the frames of: squared error of the members, of their mean, variance between members (17 x 3); rho of all landmarks and of each one"""
    mu, v = m.mean(0), m.var(0); e = mu - Y; ok = np.isfinite(e); z = lambda a: np.where(ok, a, 0).sum(0) / np.where(ok.any(0), ok.sum(0), np.nan); d = np.linalg.norm(e, axis=2)
    return np.stack([z(((m - Y) ** 2).mean(0)), z(e ** 2), z(v)]), rho(v.mean((1, 2)), np.nanmean(d, 1)), np.array([rho(v[:, i].mean(1), d[:, i]) for i in range(17)])
def share(M, s, n=5, lm=False):
    """corrected share from (trials, 3, 17, 3)"""
    o, e, v = (mean_b(M[:, i], s).sum(2) for i in range(3)); return (e - v / (n - 1)) / o if lm else (e.mean(1) - v.mean(1) / (n - 1)) / o.mean(1)


def trial_values(a):
    k, o = a; r = {}
    for ref in REF:
        Y = o[ref]
        for s, i in SER.items():
            m = o["V"][i]; e = m.mean(0) - Y; u = m.var(0).mean((1, 2)); es = np.einsum("tnji,tnj->tni", o["Rm"], e); f = lambda x: rho(u, np.nanmean(np.linalg.norm(x, axis=2), 1))
            r["a", ref, s] = [f(e), f(e - np.nanmean(e, 0)), f(es - np.nanmean(es, 0))]; r["whole", ref, s] = moments(m, Y); w = []
            for j in range(len(o["wev"]) if "win" in o else 0):
                g = o["wev"][j]
                if g.sum() >= 30: w.append(moments(o["win"][i, j][:, g], o["w" + ref][j][g]))
            r["win", ref, s] = tuple(np.nanmean([x[c] for x in w], 0) for c in range(3)) + (len(w),) if w else None
        for M in (2, 3, 5, 10, 15): r["M", ref, M] = np.mean([moments(o["V"][list(ix)], Y)[0] for ix in ([range(i, i + M) for i in range(0, 15 - M + 1, M)])], 0)
        for cond in "VI": r["off", ref, cond] = np.stack([np.nanmean(x - Y, 0) for x in [o[cond][i].mean(0) for i in SER.values()] + [o["v" + cond]]])
    return k, r


def cross(a):
    """per trial: matrix of the mean products of the error vectors of A, B, C, v0.3 after removing the subject offset / the trial offset"""
    o, off = a; r = {}
    for ref in REF:
        for cond in "VI":
            E = np.stack([x - o[ref] for x in [o[cond][i].mean(0) for i in SER.values()] + [o["v" + cond]]])
            for w, b in (("subject", off[ref, cond][:, None]), ("trial", np.nanmean(E, 1, keepdims=True))): Z = np.where(np.isfinite(E - b), E - b, 0).reshape(4, -1); r[ref, cond, w] = Z @ Z.T / np.isfinite(E[0]).sum()
    return r


def main():
    with open(C + "/mechanism.pkl", "rb") as f: D = pickle.load(f)
    T = sorted(k for k in D if D[k]["ev"].any()); s = np.array([SUB.index(k[0]) for k in T]); A = np.array([act(k[1]) for k in T])
    with ProcessPoolExecutor(int(os.environ.get("W", 12))) as ex: R = dict(ex.map(trial_values, [(k, D[k]) for k in T]))
    out = dict(meta=dict(K=K0, trials=len(T), frames=int(sum(D[k]["ev"].sum() for k in T)), trials_with_windows=int(sum(R[k]["win", "R1", "A"] is not None for k in T)), windows=int(sum(R[k]["win", "R1", "A"][3] for k in T if R[k]["win", "R1", "A"])), n_boot=2000, seed=20260727), a={}, b={}, c={}, d={}, conditions={})
    for ref in REF:
        for q in SER:
            V = np.array([R[k]["a", ref, q] for k in T]); b = [mean_b(V[:, j], s) for j in range(3)]; g = np.isfinite(V).all(1)
            out["a"][f"{ref}|{q}"] = dict(rho_total=ci(b[0]), rho_without_trial_offset=ci(b[1]), rho_without_trial_offset_segment_axes=ci(b[2]), difference=ci(mean_b(V[:, 1] - V[:, 0], s)), difference_segment_axes=ci(mean_b(V[:, 2] - V[:, 0], s)), n=int(g.sum()), by_activity={a: dict(rho_total=ci(mean_b(V[A == a, 0], s[A == a])), rho_without_trial_offset=ci(mean_b(V[A == a, 1], s[A == a]))) for a in ACT})
            for u in ("win", "whole"):
                h = np.array([R[k][u, ref, q] is not None for k in T]); X = [R[k][u, ref, q] for k in T if R[k][u, ref, q] is not None]; M, rr, rl = np.stack([x[0] for x in X]), np.array([x[1] for x in X]), np.stack([x[2] for x in X]); si, ai = s[h], A[h]
                e = out["b"][f"{ref}|{q}|{'windows' if u == 'win' else 'whole trials'}"] = dict(n_trials=len(X), share=ci(share(M, si)), rho=ci(mean_b(rr, si)), activity={a: dict(share=ci(share(M[ai == a], si[ai == a])), rho=ci(mean_b(rr[ai == a], si[ai == a])), n_trials=int((ai == a).sum())) for a in ACT})
                sl, r_l = share(M, si, lm=True), mean_b(rl, si); e["landmarks"] = {OUTPUT_NAMES[L[i]]: dict(share=ci(sl[:, i]), rho=ci(r_l[:, i])) for i in range(17)}; e["spearman_share_rho_17_landmarks"] = ci(np.array([spearmanr(x, y).correlation for x, y in zip(sl, r_l)]))
                e["activity_with_highest_share_has_lowest_rho"] = max(ACT, key=lambda a: e["activity"][a]["share"]["estimate"]) == min(ACT, key=lambda a: e["activity"][a]["rho"]["estimate"])
        out["c"][ref] = {str(M): float(share(np.stack([R[k]["M", ref, M] for k in T]), s, M)[0]) for M in (2, 3, 5, 10, 15)}
    # training domain, test subjects
    z = np.load(C + "/train_shared.npz"); sb, inv = np.unique(z["subject"], return_inverse=True); ds = np.array([x.split(":")[0] for x in sb]); g = np.random.default_rng(20260728); WT = np.vstack([np.ones(len(sb)), np.stack([np.bincount(g.choice(len(sb), len(sb)), minlength=len(sb)) for _ in range(2000)])]); out["training"] = {}
    for q in SER:
        X = z[q]; ok = np.isfinite(X); S = np.stack([np.bincount(inv, np.where(ok[:, j], X[:, j], 0)) / np.bincount(inv, ok[:, j]) for j in range(5)], 1); B = (WT @ S) / WT.sum(1, keepdims=True); sh = lambda B: (B[..., 1] - B[..., 2] / 4) / B[..., 0]; t = out["training"][q] = dict(n_subjects=len(sb), n_clips=len(X), share=ci(sh(B)), rho=ci(B[:, 3]), error_mm=ci(B[:, 4]))
        P = {d: S[ds == d].mean(0) for d in np.unique(ds)}; m = np.mean(list(P.values()), 0); t.update(share_mean_over_datasets=float(sh(m)), rho_mean_over_datasets=float(m[3]), per_dataset={d: dict(share=float(sh(v)), rho=float(v[3]), n_subjects=int((ds == d).sum())) for d, v in P.items()})
        h = np.array([R[k]["win", "R2", q] is not None for k in T]); Y = [R[k]["win", "R2", q] for k in T if R[k]["win", "R2", q]]; vs, vr = share(np.stack([y[0] for y in Y]), s[h]), mean_b(np.array([y[1] for y in Y]), s[h]); t["share_video_minus_training"], t["rho_training_minus_video"] = ci(vs - sh(B)), ci(B[:, 3] - vr)
    # d: common error with v0.3
    off = {}
    for j in range(10):
        ks = [k for k in T if k[0] == SUB[j]]; off[SUB[j]] = {(r, c): np.nanmean([R[k]["off", r, c] for k in ks], 0) for r in REF for c in "VI"}
    with ProcessPoolExecutor(int(os.environ.get("W", 12))) as ex: X = list(ex.map(cross, [(D[k], off[k[0]]) for k in T]))
    for ref in REF:
        for cond, cn in (("V", "video"), ("I", "ideal")):
            for w in ("subject", "trial"):
                m = mean_b(np.stack([x[ref, cond, w] for x in X]), s); f = lambda i, j: ci(m[:, i, j] / np.sqrt(m[:, i, i] * m[:, j, j])); out["d"][f"{ref}|{cn}|without {w} offset"] = {**{f"{q} - v0.3": f(i, 3) for i, q in enumerate("ABC")}, "A - B": f(0, 1), "A - C": f(0, 2), "B - C": f(1, 2), "rms_mm": {n: float(np.sqrt(3 * m[0, i, i]) * 1000) for i, n in enumerate(("A", "B", "C", "v0.3"))}}
    # conditions of PROTOCOL.md III.1
    cn = out["conditions"]
    for q in SER:
        b, t = {r: out["b"][f"{r}|{q}|windows"] for r in REF}, out["training"][q]; x, y = t["share_video_minus_training"], t["rho_training_minus_video"]
        cn[q] = dict(a=all(lo(out["a"][f"{r}|{q}"]["difference"]) > 0 for r in REF), b1=all(b[r]["activity_with_highest_share_has_lowest_rho"] for r in REF), b2=all(hi(b[r]["spearman_share_rho_17_landmarks"]) < 0 for r in REF), b3=x["estimate"] >= .10 and lo(x) > 0 and lo(y) > 0, refuted_by_training=abs(x["estimate"]) < .10 and y["estimate"] >= .10 and lo(y) > 0); cn[q]["b"] = cn[q]["b1"] and cn[q]["b2"] and cn[q]["b3"]
    d = [out["d"][f"{r}|video|without subject offset"][f"{q} - v0.3"] for r in REF for q in SER]; cn["share_explains_ranking"] = all(cn[q]["a"] and cn[q]["b"] for q in SER); cn["error_common_to_v0.3"] = "mostly" if all(lo(x) > .71 for x in d) else "partly" if all(lo(x) > 0 for x in d) else "no"; v = [max(abs(x[a] - x["15"]) for a in x) for x in out["c"].values()]; cn["corrected_share_stable_with_M"] = max(v) <= .01
    json.dump(out, open(O + "/mechanism.json", "w"), indent=1); print(json.dumps(dict(meta=out["meta"], conditions=cn), indent=1))


if __name__ == "__main__":
    if "predict" in sys.argv:
        Q, _ = inputs(MAIN); J = [(k, {c: q[c] for c in ("n", "ev", "V", "I", "R1", "R2", "Rm", "h", "m")}) for k, q in Q.items() if q["prim"]]; J.sort(key=lambda j: -j[1]["n"])
        with ProcessPoolExecutor(int(os.environ.get("W", 12))) as ex, open(C + "/mechanism.pkl", "wb") as f: pickle.dump(dict(ex.map(one, J)), f)
    else: main()
