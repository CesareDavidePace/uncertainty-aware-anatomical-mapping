"""Uncertainty propagated through IK: spread of joint angles across the five ensemble members.

Each member's landmarks (recovered by ensemble_loo_opencap.py --stage members) are placed at the
augmenter mid-ASIS and fitted with OpenSim IK (ik_export_trc.py + ik_run.py, sources hyb_m4X).
Angle uncertainty u_ang(t) = mean over the 10 DOF of joint_angles.py of the variance (deg^2) of
the five members' angles; per joint group, the mean over that group's DOF.
It is compared, as a ranking of joint-angle error, with the landmark uncertainty u_t and the IK
residual, for the hybrid ensemble's own angles (self-check) and for the released OpenCap
kinematics (monitor mode). Same frame set, reference, lag and metrics as joint_angles.py.
Usage: python opencap_eval/joint_angles_members.py
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from opencap_eval.common import DATA_ROOT_DEFAULT, LOWER_EXACT_IDX, OUTPUT_NAMES  # noqa: E402
from opencap_eval.ik_model_analysis import ik_scores  # noqa: E402
from opencap_eval.joint_angles import CAMS, CFG, DET, DOFS, GROUPS, IKD, OUT, at_times, read_mot  # noqa: E402
from opencap_eval.qc_baselines import boot_delta, evaluate, loso_labels, pct_rank  # noqa: E402
from opencap_eval.run_inference import FPS, load_trial  # noqa: E402
from opencap_eval.uhlrich_qc import L17, aligned_framewise  # noqa: E402

MEM = [f"hyb_m{s}" for s in (43, 44, 45, 46, 47)]
N_BOOT, SEED = 1000, 20260727


def main():
    idx = [OUTPUT_NAMES.index(m) for m in L17]
    z = np.load(os.path.join(ROOT, f"outputs/opencap_seeds/s42__{CFG}.npz"))
    subj, trial, frame = z["subject"], z["trial"], z["frame"]
    key = np.char.add(np.char.add(subj, "/"), trial)
    F = np.load(os.path.join(ROOT, "outputs/headline_numbers/frame_set_F.npy"))
    n = len(frame)
    u_lm = z["var_en"][:, LOWER_EXACT_IDX].mean(axis=(1, 2))
    E = {k: np.full((n, len(DOFS)), np.nan) for k in ("hyb_en", "released")}
    IKR = {k: np.full(n, np.nan) for k in E}
    VA = np.full((n, len(DOFS)), np.nan)  # across-member variance of each DOF (deg^2)
    for s_, t_ in sorted(set(zip(subj, trial))):
        sel = np.flatnonzero((subj == s_) & (trial == t_))
        sel = sel[np.argsort(frame[sel])]
        fr = frame[sel]
        d = load_trial(os.path.join(DATA_ROOT_DEFAULT, s_, "MarkerData", "Video", DET, CAMS, f"{t_}_videoAndMocap.trc"))
        t = d["t"][fr]
        g = (d["gt_c"] + d["gt_root"][:, None])[fr][:, idx] * 1000
        tm, Am = read_mot(os.path.join(DATA_ROOT_DEFAULT, s_, "OpenSimData", "Mocap", "IK", f"{t_}.mot"))
        VA[sel] = np.stack([at_times(*read_mot(os.path.join(IKD, m, s_, f"{t_}.mot")), t) for m in MEM]).var(0)
        # hybrid ensemble
        _, lag = aligned_framewise(g, (z["mu_en"][sel][:, idx] + d["aug_root"][fr][:, None]) * 1000)
        E["hyb_en"][sel] = at_times(*read_mot(os.path.join(IKD, "hyb_en", s_, f"{t_}.mot")), t) - at_times(tm, Am, t + lag / FPS)
        IKR["hyb_en"][sel] = ik_scores("hyb_en", s_, t_, t)["ik_rms"]
        # released OpenCap kinematics
        _, lag = aligned_framewise(g, (d["aug_c"] + d["aug_root"][:, None])[fr][:, idx] * 1000)
        base = os.path.join(DATA_ROOT_DEFAULT, s_, "OpenSimData", "Video", DET, CAMS, "IK")
        E["released"][sel] = at_times(*read_mot(os.path.join(base, f"{t_}.mot")), t) - at_times(tm, Am, t + lag / FPS)
        a = np.loadtxt(os.path.join(base, f"{t_}_ik_marker_errors.sto"), skiprows=7)
        a = a[np.r_[True, np.diff(a[:, 0]) > 0]]
        ok = (t >= a[0, 0] - 1e-6) & (t <= a[-1, 0] + 1e-6)
        IKR["released"][sel[ok]] = np.interp(t[ok], a[:, 0], a[:, 2]) * 1000

    res = {}
    for case in ("hyb_en", "released"):
        r = {}
        for gname, cols in [("all_dofs", DOFS)] + list(GROUPS.items()):
            ci = [DOFS.index(c) for c in cols]
            e = np.nanmean(np.abs(E[case][:, ci]), 1)
            u_ang = VA[:, ci].mean(1)
            m = F & np.isfinite(e) & np.isfinite(u_ang) & np.isfinite(IKR[case])
            tr, sb = key[m], subj[m]
            y = loso_labels(e[m], sb)
            sig = {"u_angle": u_ang[m], "u_landmark": u_lm[m], "ik_rms": IKR[case][m]}
            sig["rankavg_u_angle_ik"] = (pct_rank(sig["u_angle"]) + pct_rank(sig["ik_rms"])) / 2
            b = {k: evaluate(v, e[m], tr, y) for k, v in sig.items()}
            for k, v in sig.items():
                o = np.argsort(v, kind="stable")
                for c in (0.75, 0.5):
                    b[k][f"flagged_mean@{int(c * 100)}"] = float(e[m][o[int(round(c * m.sum())):]].mean())
            b["n_frames"] = int(m.sum())
            b["boot_u_angle_minus_ik"] = boot_delta(sig["u_angle"], sig["ik_rms"], e[m], tr, sb, n_boot=N_BOOT, seed=SEED)
            b["boot_u_angle_minus_u_landmark"] = boot_delta(sig["u_angle"], sig["u_landmark"], e[m], tr, sb, n_boot=N_BOOT, seed=SEED)
            r[gname] = b
            print(case, gname, "rho_trial u_ang %.3f u_lm %.3f ik %.3f" % (b["u_angle"]["rho_within_trial"], b["u_landmark"]["rho_within_trial"], b["ik_rms"]["rho_within_trial"]),
                  "| u_ang err 100/75/50 %.2f %.2f %.2f fl50 %.2f" % (b["u_angle"]["risk@100"], b["u_angle"]["risk@75"], b["u_angle"]["risk@50"], b["u_angle"]["flagged_mean@50"]),
                  "| d(u_ang-ik)", b["boot_u_angle_minus_ik"]["rho_within_trial"], "d(u_ang-u_lm)", b["boot_u_angle_minus_u_landmark"]["rho_within_trial"], flush=True)
        # sensitivity: per-trial mean signed error of each DOF removed (all ten DOF)
        X = E[case].copy()
        for k_ in np.unique(key):
            m_ = key == k_
            X[m_] -= np.nanmean(X[m_], 0)
        e = np.nanmean(np.abs(X), 1)
        u_ang = VA.mean(1)
        m = F & np.isfinite(e) & np.isfinite(u_ang) & np.isfinite(IKR[case])
        tr, sb = key[m], subj[m]
        y = loso_labels(e[m], sb)
        r["offset_removed"] = {k: evaluate(v[m], e[m], tr, y) for k, v in {"u_angle": u_ang, "u_landmark": u_lm, "ik_rms": IKR[case]}.items()}
        r["offset_removed"]["boot_u_angle_minus_ik"] = boot_delta(u_ang[m], IKR[case][m], e[m], tr, sb, n_boot=N_BOOT, seed=SEED)
        print(case, "offset removed rho_trial", {k: round(v["rho_within_trial"], 3) for k, v in r["offset_removed"].items() if "boot" not in k},
              r["offset_removed"]["boot_u_angle_minus_ik"]["rho_within_trial"], flush=True)
        # per-frame vs per-trial means, by activity (explains the difference between the two averages)
        e_all = np.nanmean(np.abs(E[case]), 1)
        mm = F & np.isfinite(e_all)
        act = np.array([k_.split("/")[1].rstrip("0123456789") for k_ in key])
        by = {}
        for a_ in sorted(set(act[mm])):
            ks = sorted(set(key[mm & (act == a_)]))
            pt = [float(np.mean(e_all[mm & (key == k_)])) for k_ in ks]
            by[a_] = dict(n_trials=len(ks), n_frames=int((mm & (act == a_)).sum()), mean_per_trial=float(np.mean(pt)),
                          frames_per_trial=float((mm & (act == a_)).sum() / len(ks)))
        ks = sorted(set(key[mm]))
        r["averaging"] = dict(per_frame=float(e_all[mm].mean()), per_trial=float(np.mean([e_all[mm & (key == k_)].mean() for k_ in ks])), by_activity=by)
        print(case, "averaging", json.dumps(r["averaging"]), flush=True)
        res[case] = r
    sd = np.sqrt(VA[F]).mean(0)
    res["member_sd_deg_mean_over_F"] = {c: float(v) for c, v in zip(DOFS, sd)}
    json.dump(res, open(os.path.join(OUT, "joint_angles_members.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
