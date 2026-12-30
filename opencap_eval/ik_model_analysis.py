"""Model uncertainty vs OpenSim IK marker error computed on the model's own markers
(HRNet 2 cameras; ensemble and MC dropout, first seed), target = the model's own error on the 17
lower-body + trunk landmarks. Same frames for every method (inside the IK window of all runs).

Scores: unc (matched-17 variance), ik_rms / ik_max (IK on the model markers, all 43 tasks),
ik17 (RMS of the IK residual over the 17 landmarks, from the reported model marker locations);
context: IK error of the released augmenter (60 Hz, same setup) and model-augmenter disagreement.
Combination: rank average unc + IK. Subject-cluster bootstrap (300) of the differences.
Within-trial rho is the main metric, global rho secondary.
Usage: python opencap_eval/ik_model_analysis.py
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from opencap_eval.common import AUGMENTER_NAMES, DATA_ROOT_DEFAULT, LOWER_EXACT_IDX  # noqa: E402
from opencap_eval.metrics import frame_error  # noqa: E402
from opencap_eval.qc_baselines import boot_delta, evaluate, loso_labels, pct_rank  # noqa: E402
from opencap_eval.run_inference import load_trial  # noqa: E402

D = os.path.join(ROOT, "outputs/opencap_ik_model")
NPZ = os.path.join(ROOT, "outputs/opencap_seeds/s42__HRNet__2-cameras.npz")
M17 = [AUGMENTER_NAMES[i] for i in LOWER_EXACT_IDX]


def read_sto(path):
    L = open(path).read().splitlines()
    h = next(i for i, l in enumerate(L) if l.startswith("endheader"))
    cols = L[h + 1].split("\t")
    return cols, np.loadtxt(path, skiprows=h + 2, ndmin=2)


def read_trc_xyz(path, names):
    L = open(path).read().splitlines()
    mk = L[3].split("\t")[2::3]
    A = np.loadtxt(path, skiprows=6, ndmin=2)
    t = A[:, 1]
    X = A[:, 2:].reshape(len(A), -1, 3)
    return t, X[:, [mk.index(n) for n in names]]


def ik_scores(src, subj, trial, t_frames):
    """Per-frame ik_rms, ik_max (mm) and ik17 (mm), NaN outside the IK window."""
    base = os.path.join(D, "ik", src, subj)
    out = {k: np.full(len(t_frames), np.nan) for k in ("ik_rms", "ik_max", "ik17")}
    f = os.path.join(base, f"{trial}_ik_marker_errors.sto")
    if not os.path.exists(f):
        return out
    cols, E = read_sto(f)
    _, ML = read_sto(os.path.join(base, f"{trial}_ik_model_marker_locations.sto"))
    mcols = read_sto(os.path.join(base, f"{trial}_ik_model_marker_locations.sto"))[0]
    tt, Xin = read_trc_xyz(os.path.join(D, "trc", src, subj, f"{trial}.trc"), M17)
    idx = {round(x, 4): i for i, x in enumerate(np.round(t_frames, 4))}
    Xm = np.stack([ML[:, [mcols.index(f"{n}_t{c}") for c in "xyz"]] for n in M17], 1) * 1000
    tin = {round(x, 4): i for i, x in enumerate(np.round(tt, 4))}
    for r in range(len(E)):
        k = round(E[r, 0], 4)
        if k in idx and k in tin:
            i = idx[k]
            out["ik_rms"][i] = E[r, cols.index("marker_error_RMS")] * 1000
            out["ik_max"][i] = E[r, cols.index("marker_error_max")] * 1000
            res = np.linalg.norm(Xm[r] - Xin[tin[k]], axis=-1)
            out["ik17"][i] = np.sqrt(np.mean(res ** 2))
    return out


def main():
    z = np.load(NPZ)
    subj, trial, frame = z["subject"], z["trial"], z["frame"]
    key = np.char.add(np.char.add(subj, "/"), trial)
    L = LOWER_EXACT_IDX
    n = len(frame)
    S = {src: {k: np.full(n, np.nan) for k in ("ik_rms", "ik_max", "ik17")} for src in ("en", "mc", "aug60")}
    for k_ in np.unique(key):
        s_, t_ = k_.split("/")
        sel = np.flatnonzero(key == k_)
        d = load_trial(os.path.join(DATA_ROOT_DEFAULT, s_, "MarkerData", "Video", "HRNet", "2-cameras", f"{t_}_videoAndMocap.trc"))
        tf = d["t"][frame[sel]]
        for src in S:
            sc = ik_scores(src, s_, t_, tf)
            for kk, v in sc.items():
                S[src][kk][sel] = v
    common = np.all([np.isfinite(S[s][k]) for s in S for k in S[s]], 0)
    fset = os.path.join(ROOT, "outputs/headline_numbers/frame_set_F.npy")
    if os.path.exists(fset):  # paper frame set F
        Fm = np.load(fset)
        assert not (Fm & ~common).any()
        common = Fm
    gt, aug = z["gt_c"], z["aug_c"]
    res = dict(n_frames=int(n), n_common_ik_frames=int(common.sum()))
    m = common
    trb, sb = key[m], subj[m]
    for tag in ("en", "mc"):
        mu, var = z[f"mu_{tag}"], z[f"var_{tag}"]
        e = frame_error(mu, gt, L)[m]
        M = {"unc": var[:, L].mean(axis=(1, 2))[m],
             "ik_rms (model markers)": S[tag]["ik_rms"][m],
             "ik_max (model markers)": S[tag]["ik_max"][m],
             "ik17 (model markers)": S[tag]["ik17"][m],
             "ik_rms (augmenter markers)": S["aug60"]["ik_rms"][m],
             "model-augmenter disagreement": (np.linalg.norm(mu[:, L] - aug[:, L], axis=-1).mean(1) * 1000)[m]}
        M["rankavg(unc, ik_rms model)"] = 0.5 * (pct_rank(M["unc"]) + pct_rank(M["ik_rms (model markers)"]))
        M["rankavg(unc, ik17 model)"] = 0.5 * (pct_rank(M["unc"]) + pct_rank(M["ik17 (model markers)"]))
        y = loso_labels(e, sb)
        r = {"metrics": {k: evaluate(v, e, trb, y) for k, v in M.items()},
             "mean_ik_rms_model_mm": float(np.nanmean(M["ik_rms (model markers)"])),
             "mean_ik_rms_augmenter_mm": float(np.nanmean(M["ik_rms (augmenter markers)"]))}
        r["boot"] = {
            "unc - ik_rms(model)": boot_delta(M["unc"], M["ik_rms (model markers)"], e, trb, sb),
            "unc - ik17(model)": boot_delta(M["unc"], M["ik17 (model markers)"], e, trb, sb),
            "rankavg(unc,ik_rms) - ik_rms(model)": boot_delta(M["rankavg(unc, ik_rms model)"], M["ik_rms (model markers)"], e, trb, sb),
            "rankavg(unc,ik_rms) - unc": boot_delta(M["rankavg(unc, ik_rms model)"], M["unc"], e, trb, sb),
            "rankavg(unc,ik17) - unc": boot_delta(M["rankavg(unc, ik17 model)"], M["unc"], e, trb, sb),
        }
        res[tag] = r
        print(tag, {k: round(v["rho_within_trial"], 3) for k, v in r["metrics"].items()}, flush=True)
    json.dump(res, open(os.path.join(D, "ik_model_analysis.json"), "w"), indent=1)

    # ---- markdown ----------------------------------------------------------------
    cols = ["rho_within_trial", "rho", "nause", "risk@10", "risk@25", "risk@50", "risk@75", "risk@100", "auroc_p90", "ap_p90"]
    T = [f"# Model uncertainty vs IK error on the model's markers (HRNet 2 cameras)\n",
         f"{res['n_common_ik_frames']} of {n} frames (inside the IK window of every run). Target: the model's own error, "
         "17 lower-body + trunk landmarks. Main metric: ρ within trial; global ρ secondary.\n"]
    for tag, title in (("en", "Ensemble (5 members, seeds 43–47)"), ("mc", "MC dropout, first seed")):
        r = res[tag]
        T.append(f"## {title}\n\nMean IK RMS: model markers {r['mean_ik_rms_model_mm']:.1f} mm, "
                 f"augmenter markers {r['mean_ik_rms_augmenter_mm']:.1f} mm.\n")
        T.append("| method | " + " | ".join(cols) + " |")
        T.append("|---|" + "---|" * len(cols))
        for k, v in r["metrics"].items():
            T.append(f"| {k} | " + " | ".join(("%.3f" if abs(v[c]) < 1.5 else "%.2f") % v[c] for c in cols) + " |")
        T.append("\nSubject-cluster bootstrap (300), Δ = first − second "
                 "(ρ within trial, AP: >0 favours the first; nAUSE, risk@50: <0 favours the first):")
        for k, b in r["boot"].items():
            T.append(f"- {k}: " + "; ".join(f"{mm} {x['median']:+.3f} [{x['ci_95'][0]:+.3f}, {x['ci_95'][1]:+.3f}]" for mm, x in b.items()))
        T.append("")
    open(os.path.join(D, "ik_model_analysis.md"), "w").write("\n".join(T) + "\n")
    print("\n".join(T))


if __name__ == "__main__":
    main()
