"""Part V.1. Claim 2 with nAUSE computed inside every trial (same predictions, frames and bootstrap as claims9.py). Output: ause_configs.json"""
import json, os, sys
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "../revision_checks")]
from rc_common import *  # noqa: F403
from configs9 import C, CONFIGS, MAIN, windows
from claims9 import SER, frame_err
from shared9 import f_rows
from opencap_eval.qc_baselines import normalized_ause
O = ROOT + "/outputs/uncertainty_eval"


def cell(a):
    c, inst = a; z = np.load(f"{C}/pred9/{c}.npz"); X = {}; names = np.unique(z["S/key"]); si = subj_of(names)
    for m in "WS":
        key, fr, t = z[m + "/key"], z[m + "/frame"], z[m + "/time"]; F = np.zeros(len(key), bool)
        for k in np.unique(key): i = np.flatnonzero(key == k); t0 = (t[i] - fr[i] / 60).mean(); F[i] = np.isin(fr[i], np.unique(np.rint((inst[k] - t0) * 60).astype(int)))
        F &= fr >= 19; g, det, mm, mu = z[m + "/gt"], z[m + "/det"].astype(np.float64), z[m + "/mc_mu"], z[m + "/mc_u"]

        def f(metric, u, e):
            q = F & np.isfinite(u) & np.isfinite(e); n, r = group_apply(metric, key[q], u[q], e[q], min_n=30); o = np.full(len(names), np.nan); o[np.searchsorted(names, n)] = r; return o
        for s, ix in SER.items():
            p = det[list(ix)]; ens = (p.var(0).astype(np.float32).mean((1, 2)), frame_err(p.mean(0).astype(np.float32), g)); mc = [(mu[i], frame_err(mm[i], g)) for i in ix]
            for nm, h in (("nause", normalized_ause), ("rho", spearman)): X[nm, m, s] = f(h, *ens), np.mean([f(h, *x) for x in mc], 0)
    r = {}
    for s in SER:
        r[s] = {}
        for nm, sg in (("nause", -1), ("rho", 1)):
            adv = {m: boot_mean(sg * (X[nm, m, s][0] - X[nm, m, s][1]), si) for m in "WS"}
            r[s][nm] = dict(trials=int(np.isfinite(X[nm, "W", s][0]).sum()), W=dict(ens=summ(boot_mean(X[nm, "W", s][0], si)), mc=summ(boot_mean(X[nm, "W", s][1], si)), advantage=summ(adv["W"])), S19=dict(ens=summ(boot_mean(X[nm, "S", s][0], si)), mc=summ(boot_mean(X[nm, "S", s][1], si)), advantage=summ(adv["S"])),
                            advantage_S19_minus_W=sdiff(adv["S"], adv["W"]), ens_S19_minus_W=sdiff(*(boot_mean(sg * X[nm, m, s][0], si) for m in "SW")), mc_S19_minus_W=sdiff(*(boot_mean(sg * X[nm, m, s][1], si) for m in "SW")))
    return c, r


if __name__ == "__main__":
    meta, per, _ = windows(MAIN); s, t, f = f_rows(meta, per); inst = {}
    for a, b, i in zip(s, t, f): inst.setdefault(f"{a}/{b}", []).append(per[a, b]["t"][i])
    inst = {k: np.array(v) for k, v in inst.items()}
    with ProcessPoolExecutor(9) as ex: R = dict(ex.map(cell, [(c, inst) for c in CONFIGS]))
    old = json.load(open(O + "/claims_configs.json"))["configs"]; chk = max(abs(R[c][s]["rho"]["advantage_S19_minus_W"]["estimate"] - old[c][f"{s}|across"]["advantage_S19_minus_W"]["estimate"]) for c in R for s in SER)
    v = {n: {c: {s: R[c][s][n]["advantage_S19_minus_W"]["ci_95"][0] > 0 for s in SER} for c in R} for n in ("nause", "rho")}; hold = {n: sum(all(x.values()) for x in v[n].values()) for n in v}
    json.dump(dict(meta=dict(n_boot=B, seed=SEED, check_rho_vs_claims_configs=chk, advantage="positive = ensemble better, for both metrics"), configurations_where_claim2_holds=hold, agrees=hold["nause"] == 9, verdict=v, configs=R), open(O + "/ause_configs.json", "w"), indent=1)
    q = lambda d: f"{d['estimate']:+.3f} [{d['ci_95'][0]:+.3f},{d['ci_95'][1]:+.3f}]"; print("rho check", chk, hold)
    for c in R:
        for s in SER: x = R[c][s]["nause"]; print(c, s, "S19-W", q(x["advantage_S19_minus_W"]), "| adv S19", q(x["S19"]["advantage"]), "| adv W", q(x["W"]["advantage"]), "| ens", q(x["ens_S19_minus_W"]), "mc", q(x["mc_S19_minus_W"]), "" if v["nause"][c][s] else "FALSE")
