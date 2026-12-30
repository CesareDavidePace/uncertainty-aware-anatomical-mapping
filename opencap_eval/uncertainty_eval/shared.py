"""Part II.2. Shared error of the ensemble: mean over members of the squared error = squared error of the ensemble mean + variance between members (per frame, landmark, coordinate); the error of the mean is then
split into subject offset, trial offset and variation inside the trial. Video and ideal keypoints on the same interval, same lag (run_conditions.prepare). Definitions: PROTOCOL.md II.2. Output: shared_error.json"""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../oracle_keypoints"))
from concurrent.futures import ProcessPoolExecutor
from nets import *  # noqa: F403
from run_conditions import prepare, load, L, KP_DEF  # noqa: F401
from ideal import OUTPUT_NAMES, ROOT
from scipy.stats import spearmanr
sys.path.insert(0, ROOT + "/results/revision/scripts")
from video_inference import overlap_windows
O = ROOT + "/outputs/uncertainty_eval"; K0 = 19; ALL = list(range(43, 58)); SETS = dict(A=range(0, 5), B=range(5, 10), C=range(10, 15), all15=range(15)); SUB = [f"subject{i}" for i in range(2, 12)]


_C = {}


def plan(n, mode):
    """[(start, length, frames kept)]; frames before K0 are never kept, except in mode 0 (original windows, no frame removed; added after the first results, for the effect of the first frames)"""
    K0 = 0 if mode == "0" else globals()["K0"]
    if n <= 60: return [(0, n, np.arange(K0, n))]
    if mode == "W": return [(s, 60, np.arange(s + p, s + 60)) for s, p in overlap_windows(n, K0)]
    st = list(range(0, n - 59, 60)); o, done = [], 0
    for s in st + ([n - 60] if st[-1] != n - 60 else []): o.append((s, 60, np.arange(max(done, K0), s + 60))); done = s + 60
    return o


def trial(a):
    k, q = a
    if "nets" not in _C: _C["nets"] = [load_model(f"{ROOT}/checkpoints/lstm_s{s}.ckpt", "cpu") for s in ALL]
    n = q["n"]; R = {}
    if not q["ev"][K0:].any(): return k, R, 0
    for mode in "WS0":
        k0 = 0 if mode == "0" else K0; ev = q["ev"].copy(); ev[:k0] = False
        p = plan(n, mode); kept = np.concatenate([x[2] for x in p]); assert (np.sort(kept) == np.arange(k0, n)).all()
        for cond in "VI":
            X = q[cond]; X = (X - X[:, 5:6]).astype(np.float32); P = np.full((15, n, 43, 3), np.nan)
            x = torch.from_numpy(np.stack([X[s:s + l] for s, l, _ in p]))
            with torch.no_grad():
                for j, net in enumerate(_C["nets"]):
                    y = net(x); y = (y[0] if isinstance(y, (tuple, list)) else y).numpy().astype(float)
                    for (s, _, f), w in zip(p, y): P[j, f] = w[f - s]
            P = (P - P[:, :, :2].mean(2, keepdims=True))[:, ev][:, :, L]   # centred as in the oracle test
            for ref in ("R1", "R2") + (("R1_nolag",) if cond == "V" else ()):   # R1_nolag: diagnosis added after the first results (reference not shifted by the lag of the trial)
                Y = q[ref][ev][:, L]
                for sn, ix in SETS.items():
                    m = P[list(ix)]; mu = m.mean(0); e = mu - Y; v = m.var(0); one = ((m - Y) ** 2).mean(0); es = np.einsum("tnji,tnj->tni", q["Rm"][ev], e)
                    ok = np.isfinite(e); z = lambda a: np.array([[a[ok[:, i, c], i, c].mean() if ok[:, i, c].any() else np.nan for c in range(3)] for i in range(17)])
                    err = np.nanmean(np.linalg.norm(e, axis=2), 1); u = v.mean((1, 2)); g = np.isfinite(err)
                    R[f"{cond}|{mode}|{ref}|{sn}"] = dict(one=z(one), ens=z(e ** 2), var=z(v), off=z(e), off_seg=z(np.where(ok, es, 0)), mm=float(np.nanmean(err)) * 1000, gap=float(np.nanmax(np.abs(one - e ** 2 - v)) / np.nanmean(one)),
                                                          rho=float(spearmanr(u, err, nan_policy="omit").correlation) if g.sum() >= 30 else np.nan, u=float(u.mean()))
    return k, R, int(q["ev"][K0:].sum())


def main():
    Q = prepare(load()); keep = ("n", "ev", "V", "I", "R1", "R2", "Rm", "R1_nolag"); J = [(k, {c: q[c] for c in keep}) for k, q in Q.items()]
    J.sort(key=lambda j: -j[1]["n"])
    with ProcessPoolExecutor(int(os.environ.get("W", 6))) as ex: R = {k: (r, n) for k, r, n in ex.map(trial, J)}
    np.save(O + "/cache/shared.npy", dict(R=R, prim={k: Q[k]["prim"] for k in Q}), allow_pickle=True)


def analyse():
    d = np.load(O + "/cache/shared.npy", allow_pickle=True).item(); R, prim = d["R"], d["prim"]; T = sorted(k for k in R if R[k][1] > 0)
    rng = np.random.default_rng(20260727); W1 = np.vstack([np.ones(10), np.stack([np.bincount(rng.choice(10, 10), minlength=10) for _ in range(2000)])]); si = np.array([SUB.index(k[0]) for k in T]); pr = np.array([prim[k] for k in T])
    ci = lambda r: dict(estimate=float(r[0]), ci_95=[float(x) for x in np.nanpercentile(r[1:], [2.5, 97.5])]); out = dict(meta=dict(K=K0, trials_with_frames=len(T), trials_primary=int(pr.sum()), frames_primary=int(sum(R[k][1] for k, p in zip(T, pr) if p)), trials_without_frames=[ "/".join(k) for k in R if not R[k][1]], max_relative_closure=0.0))
    G = {}
    for name in R[T[0]][0]:
        for sel, m in (("primary", pr), ("all_160", np.ones(len(T), bool))):
            A = {c: np.stack([R[k][0][name][c] for k in T])[m] for c in ("one", "ens", "var", "off", "off_seg")}; s = si[m]; M = len(SETS[name.split("|")[3]])
            ok = np.isfinite(A["ens"]); S = lambda x: np.stack([np.where(ok[s == j], x[s == j], 0).sum(0) for j in range(10)]); n = S(np.ones_like(A["ens"]))   # (10 participants, 17, 3)
            w = lambda x: np.tensordot(W1, x, 1); N = w(n); f = lambda x, a=(1, 2): (w(x) / N).sum(2).mean(1)   # sum over the axes, mean over the landmarks (m^2)
            one, ens, var = f(S(A["one"])), f(S(A["ens"])), f(S(A["var"])); out["meta"]["max_relative_closure"] = max(out["meta"]["max_relative_closure"], float(np.abs(one - ens - var).max() / one[0]), max(R[k][0][name]["gap"] for k in T))
            r = dict(n_trials=int(m.sum()), rms_member_mm=ci(np.sqrt(one) * 1000), rms_ensemble_mm=ci(np.sqrt(ens) * 1000), rms_between_members_mm=ci(np.sqrt(var) * 1000), shared_share=ci(ens / one), shared_share_corrected=ci((ens - var / (M - 1)) / one), shared_share_corrected_infinite=ci((ens - var / (M - 1)) / (one)))
            r.pop("shared_share_corrected_infinite")
            for lab, c in (("lab", "off"), ("segment", "off_seg")):
                o = np.where(ok, A[c], 0); b = S(o) / n; sub = f(n * b ** 2); tri = f(S(o ** 2)) - sub; wi = ens - f(S(o ** 2)); pop = ((w(S(o)) / N) ** 2).sum(2).mean(1)
                assert abs((sub + tri + wi - ens)[0]) < 1e-12; r["parts_" + lab] = dict(subject_offset=ci(sub / ens), of_which_common_to_all=ci(pop / ens), trial_offset=ci(tri / ens), within_trial=ci(wi / ens), subject_offset_of_member_error=ci(sub / one), trial_offset_of_member_error=ci(tri / one), within_trial_of_member_error=ci(wi / one))
            q = np.array([R[k][0][name]["rho"] for k in T])[m]; g = np.isfinite(q); bm = lambda v, g: (W1 @ np.bincount(s[g], v[g], 10)) / (W1 @ np.bincount(s[g], minlength=10)); r["rho_trial"] = dict(ci(bm(q, g)), n=int(g.sum())); act = np.array(["drop jumps" if k[1][:2] == "DJ" else "walking" if k[1].startswith("walk") else "squats, sit-to-stand" for k in T])[m]; r["rho_trial_by_activity"] = {a: dict(ci(bm(q, g & (act == a))), n=int((g & (act == a)).sum())) for a in np.unique(act)}; r["mean_error_mm"] = ci(bm(np.array([R[k][0][name]["mm"] for k in T])[m], np.ones(len(s), bool)))
            G[name, sel] = q, bm, s
            if sel == "primary":
                x = lambda c: S(A[c]).sum(0) / n.sum(0); h = x("ens") / x("one"); r["per_landmark_coordinate"] = {OUTPUT_NAMES[L[i]]: dict(shared_share=(x("ens")[i].sum() / x("one")[i].sum()).item(), **{f"shared_share_{'xyz'[c]}": h[i, c].item() for c in range(3)}, rms_ensemble_mm=float(np.sqrt(x("ens")[i].sum()) * 1000)) for i in range(17)}
                r["min_max_over_51_coordinates"] = [float(h.min()), float(h.max())]
            out[f"{name}|{sel}"] = r
    for sn in SETS:
        for mode in "WS0":
            for ref in ("R1", "R2"):
                a, bm, s = G[f"V|{mode}|{ref}|{sn}", "primary"]; b = G[f"I|{mode}|{ref}|{sn}", "primary"][0]; g = np.isfinite(a) & np.isfinite(b); out[f"rho_trial ideal - video|{mode}|{ref}|{sn}"] = dict(ci(bm(b, g) - bm(a, g)), n=int(g.sum()))
    for sn in SETS:
        for mode in "WS0": a, bm, s = G[f"V|{mode}|R1|{sn}", "primary"]; b = G[f"V|{mode}|R1_nolag|{sn}", "primary"][0]; g = np.isfinite(a) & np.isfinite(b); out[f"rho_trial without lag - with lag|{mode}|R1|{sn}"] = dict(ci(bm(b, g) - bm(a, g)), n=int(g.sum()))
    json.dump(out, open(O + "/shared_error.json", "w"), indent=1); f = lambda d: f"{d['estimate']:.3f} [{d['ci_95'][0]:.3f},{d['ci_95'][1]:.3f}]"; print(out["meta"])
    for k, r in out.items():
        if k == "meta": continue
        if "rho_trial" in k: print(k, f(r))
        elif k.endswith("primary"): p = r["parts_lab"]; print(k, "rms", *(f"{r[x]['estimate']:.1f}" for x in ("rms_member_mm", "rms_ensemble_mm", "rms_between_members_mm")), "| shared", f(r["shared_share"]), "corr", f(r["shared_share_corrected"]), "| subj", f(p["subject_offset"]), "(pop %.2f)" % p["of_which_common_to_all"]["estimate"], "trial", f(p["trial_offset"]), "within", f(p["within_trial"]), "| seg", *(f"{r['parts_segment'][x]['estimate']:.2f}" for x in ("subject_offset", "trial_offset", "within_trial")), "| rho", f(r["rho_trial"]), r["rho_trial"]["n"], "minmax", np.round(r["min_max_over_51_coordinates"], 2))


if __name__ == "__main__":
    if "analyse" not in sys.argv: main()
    analyse()
