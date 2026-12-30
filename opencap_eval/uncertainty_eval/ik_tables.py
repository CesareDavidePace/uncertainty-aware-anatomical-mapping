"""Part V.2. ik_tables.py released : IK of the released OpenCap TRC on this machine against the published .mot (10 DOF) -> ik_released_check.json
ik_tables.py signals : rho_trial, inference W, of the uncertainties, the IK residual and the keypoint speed against three errors -> simple_signals.json (frame tables of ik_server.py base)"""
import glob, json, os, sys
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "../revision_checks")]
from rc_common import *  # noqa: F403
O = ROOT + "/outputs/uncertainty_eval"


def released():
    from opencap_eval.common import DATA_ROOT_DEFAULT as DR
    from opencap_eval.joint_angles import DOFS, read_mot
    A, miss = [], []
    for f in sorted(glob.glob(O + "/cache/ik/released/*/*.mot")):
        s, t = f.split("/")[-2:]; ref = f"{DR}/{s}/OpenSimData/Video/HRNet/2-cameras/IK/{t}"
        (ta, a), (tb, b) = read_mot(f), read_mot(ref)
        if len(ta) != len(tb) or np.abs(ta - tb).max() > 1e-3: miss.append([f"{s}/{t}", len(ta), len(tb)]); i = np.array([np.abs(tb - x).argmin() for x in ta]); ok = np.abs(tb[i] - ta) < 1e-3; a, b = a[ok], b[i][ok]
        A.append(np.abs(a - b))
    X = np.concatenate(A); d = dict(trials=len(A), frames=len(X), median_deg=float(np.median(X)), p99_deg=float(np.percentile(X, 99)), max_deg=float(X.max()), max_by_dof=dict(zip(DOFS, X.max(0).tolist())), trials_max_over_0p1=int(sum(a.max() > .1 for a in A)), different_time_grid=miss); json.dump(d, open(O + "/ik_released_check.json", "w"), indent=1); print(d)


def signals():
    from claims import SER
    o = {}
    for s, S in SER.items():
        D = np.load(f"{O}/checks/{s}_W/cache/base.npz"); D = {k: D[k] for k in D.files}; F = D["F"] & (D["frame"] >= 19); names = np.unique(D["key"]); si = subj_of(names); mcs = [f"mc{q}" for q in S]
        hyb = F & np.all([np.isfinite(D["eh_" + k]) for k in ["en"] + mcs] + [np.isfinite(D["ik_hyb_en"])], 0); ang = np.abs(D["ang_h"] - D["ref_h"]).mean(1); ua = D["VA"].mean(1); m3 = F & np.isfinite(ang) & np.isfinite(ua) & np.isfinite(D["ik_hyb_en"])

        def rho(u, e, m):
            m = m & np.isfinite(u) & np.isfinite(e); n, r = rho_groups(u[m], e[m], D["key"][m]); x = np.full(len(names), np.nan); x[np.searchsorted(names, n)] = r; return x
        o[s] = {}
        for t, e, em, ik, m in (("root-relative", D["e_en"], [D["e_" + k] for k in mcs], "ik_en", F), ("Uhlrich", D["eh_en"], [D["eh_" + k] for k in mcs], "ik_hyb_en", hyb), ("joint angles", ang, None, "ik_hyb_en", m3)):
            V = {"ensemble variance": rho(D["u_en"], e, m), "IK residual": rho(D[ik], e, m), "keypoint speed": rho(D["kp_speed"], e, m), "joint-angle variance": rho(ua, e, m)}
            if em: V["MC variance"] = np.mean([rho(D["u_" + k], x, m) for k, x in zip(mcs, em)], 0)
            b = {k: boot_mean(v, si) for k, v in V.items()}; o[s][t] = dict(frames=int(m.sum()), rho_trial={k: summ(v) for k, v in b.items()}, ensemble_minus={k: sdiff(b["ensemble variance"], v) for k, v in b.items() if k in ("IK residual", "keypoint speed")})
    json.dump(dict(meta=dict(n_boot=B, seed=SEED, inference="W", note="each signal against the error of the ensemble; MC variance against the error of its own network, mean of five"), series=o), open(O + "/simple_signals.json", "w"), indent=1); q = lambda d: f"{d['estimate']:.3f} [{d['ci_95'][0]:.3f}, {d['ci_95'][1]:.3f}]"
    for s in o:
        for t, x in o[s].items(): print(s, t, {k: q(v) for k, v in x["rho_trial"].items()}, "| ens -", {k: q(v) for k, v in x["ensemble_minus"].items()})


if __name__ == "__main__": dict(released=released, signals=signals)[sys.argv[1]]()
