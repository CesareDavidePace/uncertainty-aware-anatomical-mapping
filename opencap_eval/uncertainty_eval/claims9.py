"""Part III.2. Claims 1-3 (= a, b minimal, c of PROTOCOL.md II.5) on the detector / camera configurations, no IK. Statistics copied from claims.py (values) and rc_common.py; claim 3 read from configs9/shared_<CONFIG>.json.
Frames: instants of F on the grid of the configuration (nearest frame). Output: claims_configs.json; HRNet__2-cameras is only the check against claims.json."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../revision_checks"))
from rc_common import *  # noqa: F403
from configs9 import C, CONFIGS, MAIN, windows
from shared9 import f_rows
O = ROOT + "/outputs/uncertainty_eval"; SER = dict(A=range(0, 5), B=range(5, 10), C=range(10, 15)); lo, hi = (lambda d: d["ci_95"][0]), (lambda d: d["ci_95"][1])


def frame_err(mu, g): return np.linalg.norm(mu - g, axis=-1).mean(1) * 1000


def cell(a):
    c, inst = a; z = np.load(f"{C}/pred9/{c}.npz"); fl = json.loads(str(z["flagged"])); T = {}; out = {}
    for m in "WS":
        key, fr, t = z[m + "/key"], z[m + "/frame"], z[m + "/time"]; F = np.zeros(len(key), bool)
        for k in np.unique(key): i = np.flatnonzero(key == k); t0 = (t[i] - fr[i] / 60).mean(); F[i] = np.isin(fr[i], np.unique(np.rint((inst[k] - t0) * 60).astype(int)))
        g, det, mm, mu = z[m + "/gt"], z[m + "/det"].astype(np.float64), z[m + "/mc_mu"], z[m + "/mc_u"]; T[m] = dict(key=key, frame=fr, F=F)
        for s, ix in SER.items(): p = det[list(ix)]; T[m][s] = dict(ens=(p.var(0).astype(np.float32).mean((1, 2)), frame_err(p.mean(0).astype(np.float32), g)), mc=[(mu[i], frame_err(mm[i], g)) for i in ix])
    names = np.unique(T["S"]["key"]); si = subj_of(names)
    for s in SER:
        X = {}
        for mode in ("W", "S19", "S"):
            D = T[mode[0]]; F = D["F"] & (D["frame"] >= (0 if mode == "S" else 19))

            def rho(u, e):
                m = F & np.isfinite(u) & np.isfinite(e); n, r = rho_groups(u[m], e[m], D["key"][m]); o = np.full(len(names), np.nan); o[np.searchsorted(names, n)] = r; return o
            e_, mc_ = rho(*D[s]["ens"]), np.mean([rho(*x) for x in D[s]["mc"]], 0); X[mode] = e_ - mc_; r = out[f"{s}|{mode}"] = dict(frames=int(F.sum()), rho_ens=summ(boot_mean(e_, si)), rho_mc=summ(boot_mean(mc_, si)), ens_minus_mc=summ(boot_mean(X[mode], si)))
            u, e = D[s]["ens"]; ok = F & np.isfinite(e); u, e, k = u[ok], e[ok], D["key"][ok]; nm, inv = np.unique(k, return_inverse=True); ts = subj_of(nm); P = pooled(u, e, ts[inv], covs=(.5,), only_risk=True); n = np.bincount(inv); o = np.lexsort((u, inv)); st = np.r_[0, np.cumsum(n)[:-1]]; cs = np.r_[0, np.cumsum(e[o])]; q = np.maximum(1, np.round(.5 * n)).astype(int)
            f = lambda x: W1 @ np.bincount(ts, x, 10); wf = f(cs[st + n] - cs[st]) / f(n.astype(float)) - f(cs[st + q] - cs[st]) / f(q.astype(float)); gp = P["risk@100"] - P["risk@50"]; r.update(error_mm=summ(P["risk@100"]), gain50_global=summ(gp), gain50_within=summ(wf), gain50_global_minus_within=sdiff(gp, wf))
        out[f"{s}|across"] = dict(advantage_S19_minus_W=sdiff(boot_mean(X["S19"], si), boot_mean(X["W"], si)))
    return c, dict(trials=len(names), flagged_desync=fl, instants_F=int(sum(len(v) for k, v in inst.items() if k in names)), frames_not_matched=int(sum(len(v) for k, v in inst.items() if k in names) - T["S"]["F"].sum()), **out)


def main():
    meta, per, _ = windows(MAIN); s, t, f = f_rows(meta, per); inst = {}
    for a, b, i in zip(s, t, f): inst.setdefault(f"{a}/{b}", []).append(per[a, b]["t"][i])
    inst = {k: np.array(v) for k, v in inst.items()}
    with ProcessPoolExecutor(int(os.environ.get("W", 3))) as ex: R = dict(ex.map(cell, [(c, inst) for c in CONFIGS if os.path.exists(f"{C}/pred9/{c}.npz")]))
    old = json.load(open(O + "/claims.json")); chk = []
    for s in SER:
        for m in ("W", "S19", "S"):
            n, p = R[MAIN][f"{s}|{m}"], old["cells"][f"{s}|{m}"]; g = p["gain50 RR, u_t"]
            for x, y in ((n["rho_ens"], p["rho RR ens"]), (n["rho_mc"], p["rho RR mc"]), (n["ens_minus_mc"], p["rho RR ens - mc"]), (n["gain50_global_minus_within"], g["global_minus_within"]), (n["gain50_global"], g["global_selection"]), (n["gain50_within"], g["within_trial"])): chk.append((max(abs(x["estimate"] - y["estimate"]), *(abs(i - j) for i, j in zip(x["ci_95"], y["ci_95"]))), "gain" if len(chk) % 6 > 2 else "rho"))
    ver = {k: float(max(v for v, q in chk if q == k)) for k in ("rho", "gain")}
    for c, r in R.items():
        p = f"{O}/configs9/shared_{c}.json"
        if not os.path.exists(p): continue
        S = json.load(open(p)); r["shared"] = dict(frames=S["meta"]["frames_primary"], trials=S["meta"]["trials_primary"]); r["verdict"] = v = {}
        for s in SER: r["shared"][s] = {ref: {k: S[f"V|W|{ref}|{s}|primary"][k] for k in ("shared_share_corrected", "rho_trial")} for ref in ("R1", "R2")}
        t = {"1": lambda s: lo(r[f"{s}|W"]["gain50_global_minus_within"]) > 0, "2": lambda s: lo(r[f"{s}|across"]["advantage_S19_minus_W"]) > 0, "3 share": lambda s: all(lo(r["shared"][s][x]["shared_share_corrected"]) > .5 for x in ("R1", "R2")), "3 rho": lambda s: all(hi(r["shared"][s][x]["rho_trial"]) < .5 for x in ("R1", "R2")) and hi(r[f"{s}|W"]["rho_ens"]) < .5}
        for k, fn in t.items(): v[k] = {s: bool(fn(s)) for s in SER}
        v["3"] = {s: v["3 share"][s] and v["3 rho"][s] for s in SER}
        for k in list(v): v[k]["holds"] = all(v[k][s] for s in SER)
    json.dump(dict(meta=dict(n_boot=B, seed=SEED, check_main_configuration_max_abs_difference=ver), configs=R), open(O + "/claims_configs.json", "w"), indent=1); print(ver)
    for c, r in R.items(): print(c, r["trials"], r["frames_not_matched"], {k: "".join(s if x[s] else "-" for s in SER) for k, x in r.get("verdict", {}).items()})


if __name__ == "__main__": main()
