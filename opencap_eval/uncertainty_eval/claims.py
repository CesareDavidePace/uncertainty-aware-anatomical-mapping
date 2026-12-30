"""Part II.5. Numbers of the claims a-e from the frame tables of run_checks.py (series A B C; inference W, S19 = original on the frames of W, S = original on all of F). Output: claims.json"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../revision_checks"))
from rc_common import *  # noqa: F403
from opencap_eval.joint_angles import DOFS, GROUPS
O = ROOT + "/outputs/uncertainty_eval"; SER = dict(A=range(43, 48), B=range(48, 53), C=range(53, 58))


def values(a):
    """per-trial rho of every signal / target pair, and gains of global / within-trial selection"""
    s, mode = a; D = np.load(f"{O}/checks/{s}_{'W' if mode == 'W' else 'S'}/cache/base.npz"); D = {k: D[k] for k in D.files}; D["si"] = subj_of(D["key"]); F = D["F"] & (D["frame"] >= (0 if mode == "S" else 19)); names = np.unique(D["key"]); si = subj_of(names); V, G = {}, {}
    an = [DOFS.index(c) for c in GROUPS["ankle"]]; dh = np.abs(D["ang_h"] - D["ref_h"]); mcs = [f"mc{q}" for q in SER[s]]; hyb = F & np.all([np.isfinite(D["eh_" + k]) for k in ["en"] + mcs] + [np.isfinite(D["ik_hyb_en"])], 0)

    def rho(u, e, m):
        m = m & np.isfinite(u) & np.isfinite(e); n, r = rho_groups(u[m], e[m], D["key"][m]); o = np.full(len(names), np.nan); o[np.searchsorted(names, n)] = r; return o
    for t, p, ik, m in (("RR", "e_", "ik_en", F), ("Uhl", "eh_", "ik_hyb_en", hyb)): V[t, "ens"] = rho(D["u_en"], D[p + "en"], m); V[t, "mc"] = np.mean([rho(D["u_" + k], D[p + k], m) for k in mcs], 0); V[t, "ik"] = rho(D[ik], D[p + "en"], m)
    for t, e, ua in (("ang", dh.mean(1), D["VA"].mean(1)), ("ankle", dh[:, an].mean(1), D["VA"][:, an].mean(1))):
        m = F & np.isfinite(e) & np.isfinite(ua) & np.isfinite(D["ik_hyb_en"])
        for k, u in (("u_ang", ua), ("ens", D["u_en"]), ("ik", D["ik_hyb_en"])): V[t, k] = rho(u, e, m)
        if t == "ang": ma, ea, uaa = m, e, ua
    for t, u, e, m in (("RR, u_t", D["u_en"], D["e_en"], F), ("RR, MC", None, None, F), ("Uhl, u_t", D["u_en"], D["eh_en"], hyb), ("ang, u_t", D["u_en"], ea, ma), ("ang, u_ang", uaa, ea, ma)):
        L = [(D["u_" + k], D["e_" + k]) for k in mcs] if u is None else [(u, e)]; R = []
        for u_, e_ in L:
            uu, ee, kk = u_[m], e_[m], D["key"][m]; P = pooled(uu, ee, D["si"][m], covs=(.5,), only_risk=True); nm, inv = np.unique(kk, return_inverse=True); n = np.bincount(inv); o = np.lexsort((uu, inv)); st = np.r_[0, np.cumsum(n)[:-1]]; cs = np.r_[0, np.cumsum(ee[o])]; q = np.maximum(1, np.round(.5 * n)).astype(int); ts = subj_of(nm)
            f = lambda x: W1 @ np.bincount(ts, x, 10); wf = f(cs[st + n] - cs[st]) / f(n.astype(float)) - f(cs[st + q] - cs[st]) / f(q.astype(float)); wt = boot_mean((cs[st + n] - cs[st]) / n - (cs[st + q] - cs[st]) / q, ts); R.append((P["risk@100"] - P["risk@50"], wf, wt, P["risk@100"]))
        G[t] = [np.mean([r[i] for r in R], 0) for i in range(4)]
    return a, V, G, si, int(F.sum()), np.array([n.split("/")[1].rstrip("0123456789") for n in names])


if __name__ == "__main__":
    J = [(s, m) for s in SER for m in ("W", "S19", "S")]
    with ProcessPoolExecutor(5) as ex: R = {a: r for a, *r in ex.map(values, J)}
    o = dict(meta=dict(n_boot=B, seed=SEED, frames={"|".join(a): r[3] for a, r in R.items()}), cells={}, across={})
    X = {}
    for (s, m), (V, G, si, n, act) in R.items():
        b = lambda v: boot_mean(v, si); c = {}
        for (t, k), v in V.items(): c[f"rho {t} {k}"] = summ(b(v)); X[s, m, t, k] = v
        for t, x, y in (("RR", "ens", "mc"), ("RR", "ens", "ik"), ("Uhl", "ens", "mc"), ("Uhl", "ens", "ik"), ("ang", "u_ang", "ik"), ("ang", "u_ang", "ens"), ("ang", "ens", "ik"), ("ankle", "u_ang", "ik")): c[f"rho {t} {x} - {y}"] = sdiff(b(V[t, x]), b(V[t, y]))
        for k in ("ens", "mc", "ik"): c[f"rho {k}, RR - Uhl"] = sdiff(b(V["RR", k]), b(V["Uhl", k]))
        c["(ens - mc), RR - Uhl"] = sdiff(b(V["RR", "ens"] - V["RR", "mc"]), b(V["Uhl", "ens"] - V["Uhl", "mc"])); c["(ens - ik), RR - Uhl"] = sdiff(b(V["RR", "ens"] - V["RR", "ik"]), b(V["Uhl", "ens"] - V["Uhl", "ik"]))
        for a, i in (("drop jumps", np.isin(act, ("DJ", "DJAsym"))), ("walking", np.isin(act, ("walking", "walkingTS"))), ("squats, sit-to-stand", ~np.isin(act, ("DJ", "DJAsym", "walking", "walkingTS")))):
            for k in ("ens", "mc"): c[f"rho RR {k} | {a}"] = summ(boot_mean(V["RR", k][i], si[i]))
        for t, (gp, wf, wt, e0) in G.items(): c[f"gain50 {t}"] = dict(error_all=summ(e0), global_selection=summ(gp), within_trial=summ(wf), within_trial_mean_of_trials=summ(wt), global_minus_within=sdiff(gp, wf), within_share_of_global=float(wf[0] / gp[0]))
        o["cells"][f"{s}|{m}"] = c
    for s in list(SER) + ["mean ABC"]:
        g = lambda m, t, k: X[s, m, t, k] if s in SER else np.mean([X[q, m, t, k] for q in SER], 0); si = R["A", "W"][2]; d = {}
        for t in ("RR", "Uhl"):
            q = {m: g(m, t, "ens") - g(m, t, "mc") for m in ("W", "S19", "S")}; bb = {m: boot_mean(v, si) for m, v in q.items()}; d[f"{t}: advantage of the ensemble"] = {**{m: summ(v) for m, v in bb.items()}, "S19 - W": sdiff(bb["S19"], bb["W"])}
            d[f"{t}: ens, S19 - W"] = sdiff(boot_mean(g("S19", t, "ens"), si), boot_mean(g("W", t, "ens"), si)); d[f"{t}: mc, S19 - W"] = sdiff(boot_mean(g("S19", t, "mc"), si), boot_mean(g("W", t, "mc"), si))
        d["u_ang - ik, angles"] = {m: sdiff(boot_mean(g(m, "ang", "u_ang"), si), boot_mean(g(m, "ang", "ik"), si)) for m in ("W", "S19", "S")}; o["across"][s] = d
    json.dump(o, open(O + "/claims.json", "w"), indent=1); f = lambda d: f"{d['estimate']:+.3f} [{d['ci_95'][0]:+.3f},{d['ci_95'][1]:+.3f}]"
    for k, c in o["cells"].items():
        print("==", k, o["meta"]["frames"][k]); print("  ", {x: f(v) for x, v in c.items() if "gain" not in x}); [print("  ", x, {q: f(v[q]) for q in ("global_selection", "within_trial", "within_trial_mean_of_trials", "global_minus_within")}) for x, v in c.items() if "gain" in x]
    for s, d in o["across"].items(): print("##", s, {k: ({m: f(x) for m, x in v.items()} if "estimate" not in v else f(v)) for k, v in d.items()})
