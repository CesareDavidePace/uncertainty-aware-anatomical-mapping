"""Joint-angle analysis on OpenCap LabValidation (HRNet, 2 cameras).

Does frame uncertainty flag the frames in which the *joint angles* are wrong?

Angles: OpenSim IK (released scaled model and setup, ik_run.py) on
  hyb_en   hybrid system, deep ensemble (landmarks + augmenter mid-ASIS)
  hyb_mc   hybrid system, MC dropout, first seed of the series
  en, loo4X ensemble / leave-one-member-out ensembles placed at the video mid-hip
           (joint angles are invariant to a per-frame translation of all markers;
           checked against hyb_en below)
  aug60    released augmenter markers resampled to 60 Hz, same IK pipeline
  released released OpenCap video IK (*.mot, 100 Hz, interpolated at the 60 Hz frame times)
Reference: released mocap IK (OpenSimData/Mocap/IK/*.mot, 100 Hz), interpolated at t + lag/60,
where lag is the per-trial time shift of the Uhlrich marker protocol (17 lateral markers,
|lag| <= 0.3 s) estimated for that estimate's markers. No angle offset is removed (primary);
an offset-removed variant is reported as sensitivity.

Frame angle error: mean absolute error (deg) over 10 DOF: hip flexion / adduction / rotation,
knee flexion, ankle dorsiflexion, both sides; also per joint group (hip, knee, ankle).
Signals: u_t = ensemble (or MC) variance on the 17 matched landmarks; IK RMS marker residual
of the markers fed to IK (own markers for the hybrid, released residual for the released IK).
Frames: paper frame set F with all quantities finite.
Metrics: within-trial rho (primary), global rho, nAUSE, mean error of kept frames at 75 / 50 %
coverage and of the flagged rest, AUROC/AP (p90, LOSO); subject-cluster bootstrap of
uncertainty - IK residual; accuracy of hybrid vs augmenter with bootstrap.
Usage: python opencap_eval/joint_angles.py
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from opencap_eval.common import DATA_ROOT_DEFAULT, LOWER_EXACT_IDX, OUTPUT_NAMES  # noqa: E402
from opencap_eval.ik_model_analysis import ik_scores, read_sto  # noqa: E402
from opencap_eval.qc_baselines import boot_delta, evaluate, loso_labels, pct_rank  # noqa: E402
from opencap_eval.run_inference import FPS, load_trial  # noqa: E402
from opencap_eval.uhlrich_qc import L17, aligned_framewise  # noqa: E402

CFG = "HRNet__2-cameras"
DET, CAMS = "HRNet", "2-cameras"
IKD = os.path.join(ROOT, "outputs/opencap_ik_model/ik")
OUT = os.path.join(ROOT, "outputs/opencap_joint_angles")
GROUPS = {"hip": ["hip_flexion_r", "hip_adduction_r", "hip_rotation_r", "hip_flexion_l", "hip_adduction_l", "hip_rotation_l"],
          "knee": ["knee_angle_r", "knee_angle_l"],
          "ankle": ["ankle_angle_r", "ankle_angle_l"]}
DOFS = GROUPS["hip"] + GROUPS["knee"] + GROUPS["ankle"]
LOO = [43, 44, 45, 46, 47]
N_BOOT, SEED = 1000, 20260727


def read_mot(path):
    cols, A = read_sto(path)
    A = A[np.r_[True, np.diff(A[:, 0]) > 0]]
    return A[:, 0], A[:, [cols.index(c) for c in DOFS]]


def at_times(t_src, X, t):
    out = np.full((len(t), X.shape[1]), np.nan)
    ok = (t >= t_src[0] - 1e-6) & (t <= t_src[-1] + 1e-6)
    for j in range(X.shape[1]):
        out[ok, j] = np.interp(t[ok], t_src, X[:, j])
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    idx = [OUTPUT_NAMES.index(m) for m in L17]
    L = LOWER_EXACT_IDX
    z = np.load(os.path.join(ROOT, f"outputs/opencap_seeds/s42__{CFG}.npz"))
    zl = np.load(os.path.join(ROOT, f"outputs/opencap_loo/loo__{CFG}.npz"))
    subj, trial, frame = z["subject"], z["trial"], z["frame"]
    key = np.char.add(np.char.add(subj, "/"), trial)
    F = np.load(os.path.join(ROOT, "outputs/headline_numbers/frame_set_F.npy"))
    n = len(frame)
    U = {"en": z["var_en"][:, L].mean(axis=(1, 2)), "mc": z["var_mc"][:, L].mean(axis=(1, 2))}
    for s in LOO:
        U[f"loo{s}"] = zl[f"var_loo{s}"][:, L].mean(axis=(1, 2))
    # marker sets used to estimate the per-trial lag (Uhlrich protocol)
    markers = {"hyb_en": lambda sel, d, fr: z["mu_en"][sel][:, idx] + d["aug_root"][fr][:, None],
               "hyb_mc": lambda sel, d, fr: z["mu_mc"][sel][:, idx] + d["aug_root"][fr][:, None],
               "en": lambda sel, d, fr: z["mu_en"][sel][:, idx] + d["aug_root"][fr][:, None],
               "aug60": lambda sel, d, fr: (d["aug_c"] + d["aug_root"][:, None])[fr][:, idx],
               "released": lambda sel, d, fr: (d["aug_c"] + d["aug_root"][:, None])[fr][:, idx]}
    for s in LOO:
        markers[f"loo{s}"] = (lambda s: lambda sel, d, fr: zl[f"mu_loo{s}"][sel][:, idx] + d["aug_root"][fr][:, None])(s)
    SRC = list(markers)
    E = {k: np.full((n, len(DOFS)), np.nan) for k in SRC}       # signed angle error (est - ref), deg
    E0 = {k: np.full((n, len(DOFS)), np.nan) for k in SRC}      # same, lag = 0
    IKR = {k: np.full(n, np.nan) for k in SRC}
    lags = {k: [] for k in SRC}
    max_en_hyb = 0.0
    for s_, t_ in sorted(set(zip(subj, trial))):
        sel = np.flatnonzero((subj == s_) & (trial == t_))
        sel = sel[np.argsort(frame[sel])]
        fr = frame[sel]
        d = load_trial(os.path.join(DATA_ROOT_DEFAULT, s_, "MarkerData", "Video", DET, CAMS, f"{t_}_videoAndMocap.trc"))
        t = d["t"][fr]
        g = (d["gt_c"] + d["gt_root"][:, None])[fr][:, idx] * 1000
        tm, Am = read_mot(os.path.join(DATA_ROOT_DEFAULT, s_, "OpenSimData", "Mocap", "IK", f"{t_}.mot"))
        ang = {}
        for k in SRC:
            if k == "released":
                p = os.path.join(DATA_ROOT_DEFAULT, s_, "OpenSimData", "Video", DET, CAMS, "IK", f"{t_}.mot")
                a = np.loadtxt(os.path.join(DATA_ROOT_DEFAULT, s_, "OpenSimData", "Video", DET, CAMS, "IK", f"{t_}_ik_marker_errors.sto"), skiprows=7)
                a = a[np.r_[True, np.diff(a[:, 0]) > 0]]
                ok = (t >= a[0, 0] - 1e-6) & (t <= a[-1, 0] + 1e-6)
                IKR[k][sel[ok]] = np.interp(t[ok], a[:, 0], a[:, 2]) * 1000
            else:
                p = os.path.join(IKD, k, s_, f"{t_}.mot")
                IKR[k][sel] = ik_scores(k, s_, t_, t)["ik_rms"]
            ang[k] = at_times(*read_mot(p), t)
            _, lag = aligned_framewise(g, markers[k](sel, d, fr) * 1000)
            lags[k].append(int(lag))
            E[k][sel] = ang[k] - at_times(tm, Am, t + lag / FPS)
            E0[k][sel] = ang[k] - at_times(tm, Am, t)
        max_en_hyb = max(max_en_hyb, float(np.nanmax(np.abs(ang["en"] - ang["hyb_en"]))))
    print("max |angle(en) - angle(hyb_en)| deg:", max_en_hyb, flush=True)

    def frame_err(Ek, cols=None, offset=False):
        X = Ek if cols is None else Ek[:, [DOFS.index(c) for c in cols]]
        if offset:  # remove per-trial mean signed error per DOF (sensitivity)
            X = X.copy()
            for k_ in np.unique(key):
                m_ = key == k_
                X[m_] -= np.nanmean(X[m_], 0)
        return np.nanmean(np.abs(X), 1) if np.isfinite(X).any() else np.full(len(X), np.nan)

    def block(u, e, ik, m, boot=True):
        tr, sb = key[m], subj[m]
        y = loso_labels(e[m], sb)
        r = dict(unc=evaluate(u[m], e[m], tr, y), ik_rms=evaluate(ik[m], e[m], tr, y))
        comb = (pct_rank(u[m]) + pct_rank(ik[m])) / 2
        r["rankavg_unc_ik"] = evaluate(comb, e[m], tr, y)
        for sig in ("unc", "ik_rms", "rankavg_unc_ik"):
            sc = {"unc": u[m], "ik_rms": ik[m], "rankavg_unc_ik": comb}[sig]
            o = np.argsort(sc, kind="stable")
            for c in (0.75, 0.5):
                kk = int(round(c * m.sum()))
                r[sig][f"flagged_mean@{int(c * 100)}"] = float(e[m][o[kk:]].mean())
        if boot:
            r["boot_unc_minus_ik"] = boot_delta(u[m], ik[m], e[m], tr, sb, n_boot=N_BOOT, seed=SEED)
            r["boot_rankavg_minus_ik"] = boot_delta(comb, ik[m], e[m], tr, sb, n_boot=N_BOOT, seed=SEED)
        return r

    res = dict(dofs=DOFS, lag_frames={k: dict(median=float(np.median(v)), max_abs=int(np.max(np.abs(v)))) for k, v in lags.items()},
               check_max_abs_angle_en_vs_hyb_en_deg=max_en_hyb)
    # --- 1. self-check: hybrid system's angles, ranked by its own uncertainty vs IK residual of its own markers
    cases = {"selfcheck_hybrid_ensemble": ("hyb_en", U["en"]), "selfcheck_hybrid_mc_s42": ("hyb_mc", U["mc"]),
             "monitor_released_augmenter_ik": ("released", U["en"]), "monitor_aug60_ik": ("aug60", U["en"])}
    for name, (k, u) in cases.items():
        e = frame_err(E[k])
        m = F & np.isfinite(e) & np.isfinite(IKR[k]) & np.isfinite(u)
        r = dict(n_frames=int(m.sum()), all_dofs=block(u, e, IKR[k], m))
        for gname, cols in GROUPS.items():
            r[gname] = block(u, frame_err(E[k], cols), IKR[k], m, boot=(name == "selfcheck_hybrid_ensemble"))
        r["sensitivity_offset_removed"] = block(u, frame_err(E[k], offset=True), IKR[k], m, boot=False)
        r["sensitivity_lag0"] = block(u, frame_err(E0[k]), IKR[k], m & np.isfinite(frame_err(E0[k])), boot=False)
        res[name] = r
        a = r["all_dofs"]
        print(name, "n", m.sum(), "rho_trial unc %.3f ik %.3f comb %.3f" % (a["unc"]["rho_within_trial"], a["ik_rms"]["rho_within_trial"], a["rankavg_unc_ik"]["rho_within_trial"]),
              "| err 100/75/50 %.2f %.2f %.2f flagged50 %.2f" % (a["unc"]["risk@100"], a["unc"]["risk@75"], a["unc"]["risk@50"], a["unc"]["flagged_mean@50"]),
              "| d(unc-ik)", a["boot_unc_minus_ik"]["rho_within_trial"], flush=True)
    # --- 2. LOO SD for the ensemble self-check (angles invariant to placement; uncertainty of the 4-member ensemble)
    loo = {}
    for s in LOO:
        k = f"loo{s}"
        e = frame_err(E[k]); m = F & np.isfinite(e) & np.isfinite(IKR[k])
        b = block(U[k], e, IKR[k], m)
        loo[k] = dict(unc_rho_trial=b["unc"]["rho_within_trial"], ik_rho_trial=b["ik_rms"]["rho_within_trial"],
                      delta_median=b["boot_unc_minus_ik"]["rho_within_trial"]["median"], delta_ci=b["boot_unc_minus_ik"]["rho_within_trial"]["ci_95"],
                      err100=b["unc"]["risk@100"], err75=b["unc"]["risk@75"], err50=b["unc"]["risk@50"])
    agg = {f: dict(mean=float(np.mean([v[f] for v in loo.values()])), sd=float(np.std([v[f] for v in loo.values()], ddof=1)))
           for f in ("unc_rho_trial", "ik_rho_trial", "delta_median", "err100", "err75", "err50")}
    agg["n_delta_ci_excluding_0"] = int(sum(v["delta_ci"][0] > 0 or v["delta_ci"][1] < 0 for v in loo.values()))
    res["loo_selfcheck"] = dict(per_member=loo, aggregate=agg)
    print("LOO", json.dumps(agg), flush=True)
    # --- 3. accuracy: hybrid vs augmenter angle MAE (per-trial means, all frames of F), cluster bootstrap
    keys = sorted(set(zip(subj, trial)))
    tsub = np.array([k[0] for k in keys])
    rng = np.random.default_rng(SEED)
    boots = [rng.choice(np.unique(tsub), len(np.unique(tsub))) for _ in range(N_BOOT)]
    acc = {}
    for gname, cols in [("all_dofs", None)] + list(GROUPS.items()):
        pt = {}
        for k in ("hyb_en", "hyb_mc", "aug60", "released"):
            e = frame_err(E[k], cols)
            pt[k] = np.array([np.nanmean(e[F & (subj == a) & (trial == b)]) for a, b in keys])
        g = dict(mean_deg={k: float(np.nanmean(v)) for k, v in pt.items()})
        for k, ref in (("hyb_en", "aug60"), ("hyb_en", "released"), ("hyb_mc", "aug60")):
            dlt = pt[k] - pt[ref]
            bs = [np.nanmean(np.concatenate([dlt[tsub == x] for x in b])) for b in boots]
            g[f"{k}_minus_{ref}"] = dict(mean=float(np.nanmean(dlt)), ci_95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
        acc[gname] = g
    res["accuracy_on_F"] = acc
    print("accuracy", json.dumps(acc["all_dofs"]), flush=True)
    json.dump(res, open(os.path.join(OUT, "joint_angles.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
