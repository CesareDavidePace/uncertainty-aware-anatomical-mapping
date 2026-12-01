"""Reconcile the OpenCap augmenter error of Phase 1 (47.6 mm, HRNet/2 cams)
with the 32 mm reported by Uhlrich et al. (2023, PLoS Comput Biol).

Their protocol (Methods, Validation, Error analysis):
  * absolute 3D positions (no root centring);
  * markers: C7, acromia, ASIS, PSIS, medial+lateral femoral epicondyles,
    medial+lateral malleoli, calcanei, 2nd and 5th metatarsal heads;
  * synchronise by the time delay that minimises the mean marker distance
    (averaged over markers and time), then subtract the average position
    offset from the OpenCap positions;
  * error = mean per-marker Euclidean distance, averaged over markers and
    activities.
Medial epicondyles/malleoli exist only in the static mocap trial; they are
reconstructed in dynamic trials from the thigh/shank technical clusters with
a least-squares rigid transform (Kabsch), the standard approach.

The script walks from our Phase-1 protocol to theirs one factor at a time.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from opencap_eval.common import DATA_ROOT_DEFAULT, activity_of, list_trials, read_trc  # noqa: E402

DET, CAM = "HRNet", "2-cameras"
# (mocap marker, augmenter marker)
LATERAL_SET = [("C7", "C7_study"), ("R_Shoulder", "r_shoulder_study"), ("L_Shoulder", "L_shoulder_study"),
               ("r.ASIS", "r.ASIS_study"), ("L.ASIS", "L.ASIS_study"), ("r.PSIS", "r.PSIS_study"), ("L.PSIS", "L.PSIS_study"),
               ("r_knee", "r_knee_study"), ("L_knee", "L_knee_study"), ("r_ankle", "r_ankle_study"), ("L_ankle", "L_ankle_study"),
               ("r_calc", "r_calc_study"), ("L_calc", "L_calc_study"), ("r_toe", "r_toe_study"), ("L_toe", "L_toe_study"),
               ("r_5meta", "r_5meta_study"), ("L_5meta", "L_5meta_study")]
MEDIAL = [("r_mknee", "r_mknee_study"), ("L_mknee", "L_mknee_study"),
          ("r_mankle", "r_mankle_study"), ("L_mankle", "L_mankle_study")]
CLUSTERS = {"r_mknee": ["r_thigh1", "r_thigh2", "r_thigh3", "r_thigh4", "r_thigh5", "r_knee"],
            "L_mknee": ["L_thigh1", "L_thigh2", "L_thigh3", "L_thigh4", "L_knee"],
            "r_mankle": ["r_sh2", "r_sh3", "r_sh4", "r_ankle", "r_knee"],
            "L_mankle": ["L_sh2", "L_sh3", "L_ankle", "L_knee"]}
ARMS = [("R_elbow_lat", "r_lelbow_study"), ("R_elbow_med", "r_melbow_study"), ("R_wrist_radius", "r_lwrist_study"),
        ("R_wrist_ulna", "r_mwrist_study"), ("L_elbow_lat", "L_lelbow_study"), ("L_elbow_med", "L_melbow_study"),
        ("L_wrist_radius", "L_lwrist_study"), ("L_wrist_ulna", "L_mwrist_study")]


def kabsch(A, B):
    """R, t such that R @ A_i + t ~= B_i (A, B: (n, 3))."""
    ca, cb = A.mean(0), B.mean(0)
    H = (A - ca).T @ (B - cb)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1, 1, d])
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca


def reconstruct_medial(static, dyn_get, n_frames):
    out = {}
    for med, cl in CLUSTERS.items():
        S = np.stack([np.nanmean(static.get(c), 0) for c in cl])
        m0 = np.nanmean(static.get(med), 0)
        D = np.stack([dyn_get(c) for c in cl], 1)  # (T, n, 3)
        rec = np.full((n_frames, 3), np.nan)
        for t in range(n_frames):
            if np.isfinite(D[t]).all():
                R, tr = kabsch(S, D[t])
                rec[t] = R @ m0 + tr
        out[med] = rec
    return out


def err_series(gt, est):
    return np.linalg.norm(est - gt, axis=-1)  # (T, M)


def align(gt, est, max_lag=30, time_shift=True):
    """Their alignment: time delay minimising mean distance, then subtract mean offset."""
    best = (0, np.inf)
    lags = range(-max_lag, max_lag + 1) if time_shift else [0]
    for lag in lags:
        g = gt[max(0, lag):len(gt) + min(0, lag)]
        e = est[max(0, -lag):len(est) + min(0, -lag)]
        d = np.nanmean(np.linalg.norm(e - g, axis=-1))
        if d < best[1]:
            best = (lag, d)
    lag = best[0]
    g = gt[max(0, lag):len(gt) + min(0, lag)]
    e = est[max(0, -lag):len(est) + min(0, -lag)]
    off = np.nanmean((e - g).reshape(-1, 3), 0)
    return g, e - off, lag, off


def main():
    root = DATA_ROOT_DEFAULT
    rows = []
    for subj, trial in list_trials(root):
        act = activity_of(trial)
        if act == "static":
            continue
        v = read_trc(os.path.join(root, subj, "MarkerData", "Video", DET, CAM, f"{trial}_videoAndMocap.trc"))
        st = read_trc(os.path.join(root, subj, "MarkerData", "Mocap", "static1.trc"))
        T = len(v.time)
        med = reconstruct_medial(st, v.get, T)
        get_gt = lambda n: med[n] if n in med else v.get(n)
        r = dict(subj=subj, trial=trial, act=act)
        for label, pairs in (("lat17", LATERAL_SET), ("uhlrich21", LATERAL_SET + MEDIAL), ("lat17_arms25", LATERAL_SET + ARMS)):
            gt = np.stack([get_gt(a) for a, _ in pairs], 1)
            au = np.stack([v.get(b) for _, b in pairs], 1)
            au_or = np.stack([v.get(b + "_offsetRemoved") for _, b in pairs], 1)
            r[f"{label}_abs_raw"] = float(np.nanmean(err_series(gt, au)))
            r[f"{label}_abs_offsetRemovedCols"] = float(np.nanmean(err_series(gt, au_or)))
            g, e, lag, off = align(gt, au, time_shift=False)
            r[f"{label}_offset_only"] = float(np.nanmean(err_series(g, e)))
            g, e, lag, off = align(gt, au)
            r[f"{label}_uhlrich"] = float(np.nanmean(err_series(g, e)))
            r[f"{label}_lag_frames"] = lag
            r[f"{label}_offset_mm"] = [float(x) for x in off]
            # root-relative (our Phase-1 convention), 100 Hz
            gr = 0.5 * (v.get("r.ASIS") + v.get("L.ASIS"))[:, None]
            ar = 0.5 * (v.get("r.ASIS_study") + v.get("L.ASIS_study"))[:, None]
            r[f"{label}_rootrel"] = float(np.nanmean(err_series(gt - gr, au - ar)))
        r["medial_recon_static_residual_mm"] = None
        rows.append(r)

    def agg(key, by_activity=False):
        vals = np.array([r[key] for r in rows])
        if not by_activity:
            return float(vals.mean())  # mean over trials
        acts = sorted({r["act"] for r in rows})
        return float(np.mean([np.mean([r[key] for r in rows if r["act"] == a]) for a in acts]))

    print(f"{len(rows)} trials, {DET}/{CAM}; values = mean per-marker error (mm), averaged over trials "
          f"| [averaged over the 8 activities]")
    steps = [
        ("A  Phase-1 protocol, 25 landmarks (17 + 8 arm), root-relative", "lat17_arms25_rootrel"),
        ("B  drop arms -> 17 lower/trunk landmarks, root-relative", "lat17_rootrel"),
        ("C  absolute lab frame, no alignment", "lat17_abs_raw"),
        ("C' absolute, '_offsetRemoved' columns of the .trc", "lat17_abs_offsetRemovedCols"),
        ("D  absolute + mean-offset removal", "lat17_offset_only"),
        ("E  absolute + time delay + mean-offset removal (Uhlrich)", "lat17_uhlrich"),
        ("F  E with medial epicondyles/malleoli (Uhlrich marker set, 21)", "uhlrich21_uhlrich"),
        ("   F root-relative instead of aligned", "uhlrich21_rootrel"),
        ("   E with arms (25), Uhlrich alignment", "lat17_arms25_uhlrich"),
    ]
    out = {}
    for label, key in steps:
        a, b = agg(key), agg(key, True)
        out[key] = dict(label=label.strip(), mean_over_trials=a, mean_over_activities=b)
        print(f"{label:70s} {a:6.2f} | [{b:6.2f}]")
    lags = [r["uhlrich21_lag_frames"] for r in rows]
    print("time delay found (frames @100 Hz): median", np.median(lags), "range", min(lags), max(lags))
    per_act = {a: float(np.mean([r["uhlrich21_uhlrich"] for r in rows if r["act"] == a])) for a in sorted({r["act"] for r in rows})}
    print("F per activity:", {k: round(v, 1) for k, v in per_act.items()})
    json.dump(dict(steps=out, per_activity_F=per_act, trials=rows), open("outputs/opencap_phase1/reconcile_augmenter.json", "w"), indent=1)


if __name__ == "__main__":
    main()
