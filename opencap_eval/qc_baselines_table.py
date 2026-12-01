"""Single method x metric table from outputs/opencap_qc_baselines/qc_baselines_*.json.

Rows: practical baselines, model-augmenter disagreement, model uncertainty, LOSO combinations
(ensemble version; MC = mean ± SD over 6 seeds), near-oracle reference last.
Main target: augmenter error on the 17 landmarks (Phase-1 protocol). Also own error and the
augmenter error under the Uhlrich protocol. Plus range over the 9 configurations and
subject-cluster bootstrap deltas.
Usage: python opencap_eval/qc_baselines_table.py
"""
import glob
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "outputs/opencap_qc_baselines")
PRIMARY = "HRNet__2-cameras"
BASE = ["ik_rms", "ik_max", "acc_mean", "jerk_mean", "jerk_max", "bone_mean", "bone_max", "det_disagree"]
COLS = [("qc_augmenter", "rho_within_trial"), ("qc_augmenter", "rho"), ("qc_augmenter", "nause"),
        ("qc_augmenter", "risk@25"), ("qc_augmenter", "risk@50"), ("qc_augmenter", "risk@75"),
        ("qc_augmenter", "auroc_p90"), ("qc_augmenter", "ap_p90"),
        ("qc_augmenter_uhlrich", "rho_within_trial"), ("qc_augmenter_uhlrich", "rho"),
        ("own_error", "rho_within_trial"), ("own_error", "rho")]
HDR = ["QC ρ within-trial", "QC ρ", "QC nAUSE", "QC risk@25", "QC risk@50", "QC risk@75", "QC AUROC p90",
       "QC AP p90", "QC-Uhlrich ρ within-trial", "QC-Uhlrich ρ", "own ρ within-trial", "own ρ"]


def rows_for(res, subset):
    """name -> {col: (mean, sd or None)}"""
    en = res[subset]["en"]["en"]
    mc = list(res[subset]["mc"].values())
    out = {}

    def get(run, name):
        return {c: run[t][name][m] for (t, m), c in zip(COLS, HDR)} if name in run["qc_augmenter"] else None

    def find(run, prefix):
        return next(k for k in run["qc_augmenter"] if k.startswith(prefix))

    for b in BASE:
        if b in en["qc_augmenter"]:
            out[b] = {c: (v, None) for c, v in get(en, b).items()}
    for label, key in (("model–augmenter disagreement", "modaug"), ("UNCERTAINTY", None),
                       ("rankavg(baselines)", "rankavg(baselines)"), ("rankavg(baselines+unc)", "rankavg(baselines+unc)"),
                       ("rankavg(best baseline, unc)", "rankavg(best="),
                       ("rankavg(existing controls)", "rankavg(existing)"), ("rankavg(existing controls+unc)", "rankavg(existing+unc)"),
                       ("logit LOSO (existing controls)", "logit(existing)"), ("logit LOSO (existing controls+unc)", "logit(existing+unc)"),
                       ("logit LOSO (baselines)", "logit(baselines)"),
                       ("logit LOSO (baselines+unc)", "logit(baselines+unc)")):
        for tag, runs in (("en", [en]), ("mc", mc)):
            names = [(f"unc_{tag}" if key is None else (find(r, key) if key.endswith("=") else key)) for r in runs]
            vals = [get(r, n) for r, n in zip(runs, names)]
            lab = (f"uncertainty ({'ensemble' if tag == 'en' else 'MC, 6 seeds'})" if key is None
                   else f"{label} [{'ens' if tag == 'en' else 'MC'}]")
            out[lab] = {c: (float(np.mean([v[c] for v in vals])), float(np.std([v[c] for v in vals], ddof=1)) if len(vals) > 1 else None)
                        for c in HDR}
    out["cam_disagree (NEAR-ORACLE)"] = {c: (v, None) for c, v in get(en, "cam_disagree (near-oracle)").items()}
    return out


def fmt(v):
    m, s = v
    f = "%.3f" if abs(m) < 1.5 else "%.1f"
    return (f % m) + ("" if s is None else (" ± " + f % s))


def boot_lines(res, subset):
    L = []
    for tag in ("en", "mc"):
        runs = res[subset][tag]
        for k in ("boot_unc_minus_best", "boot_unc_minus_ik_rms", "boot_rankavg_xu_minus_x", "boot_logit_xu_minus_x", "boot_rankavg_bu_minus_b", "boot_logit_bu_minus_b"):
            if k not in next(iter(runs.values())):
                continue
            parts = []
            for m in ("rho_within_trial", "nause", "risk@50", "ap_p90"):
                if tag == "en":
                    b = runs["en"][k][m]
                    parts.append(f"{m} {b['median']:+.3f} [{b['ci_95'][0]:+.3f}, {b['ci_95'][1]:+.3f}]")
                else:  # per-seed medians, and how many seeds have a CI excluding 0 in the favourable direction
                    meds = [r[k][m]["median"] for r in runs.values()]
                    good = sum((r[k][m]["ci_95"][0] > 0) if m in ("rho_within_trial", "ap_p90") else (r[k][m]["ci_95"][1] < 0)
                               for r in runs.values())
                    parts.append(f"{m} {np.mean(meds):+.3f} ± {np.std(meds, ddof=1):.3f} (CI excl. 0 favourably: {good}/6)")
            best = {r.get("best_practical_baseline_by_within_trial_rho") for r in runs.values()}
            L.append(f"- [{tag}] {k} (best baseline: {', '.join(sorted(best))}): " + "; ".join(parts))
    return L


def main():
    files = sorted(glob.glob(os.path.join(D, "qc_baselines_*.json")))
    R = {json.load(open(f))["config"]: json.load(open(f)) for f in files}
    P = R[PRIMARY]
    L = [f"# QC baselines vs model uncertainty, OpenCap ({len(R)} configurations)\n",
         f"Primary {PRIMARY}: {P['n_frames']} frames, {P['n_common_frames']} with every non-IK score, "
         f"{P['n_ik_frames']} inside the IK window. Missing per score: {P['nan_or_missing_per_score']}.",
         "Targets on the 17 lower-body + trunk landmarks. QC = augmenter error (Phase-1 protocol); "
         "QC-Uhlrich = augmenter error after Uhlrich alignment; own = the model's own error (ensemble or MC).",
         "Higher ρ / AUROC / AP better, lower nAUSE / risk better. LOSO = leave-one-subject-out "
         "(p90 threshold and feature scaling from the training subjects only).\n"]
    for subset, title in (("ik_subset", "IK subset (all methods)"), ("all_frames", "All frames (no IK baselines)")):
        L.append(f"## {PRIMARY}, {title}\n")
        rows = rows_for(P, subset)
        L.append("| method | " + " | ".join(HDR) + " |")
        L.append("|---|" + "---|" * len(HDR))
        for name, v in rows.items():
            bold = name.startswith("uncertainty")
            L.append(f"| {'**' + name + '**' if bold else name} | " + " | ".join(fmt(v[c]) for c in HDR) + " |")
        L.append("\nSubject-cluster bootstrap (300), Δ = first − second on the QC target "
                 "(ρ within-trial and AP: >0 favours the first; nAUSE and risk@50: <0 favours the first):")
        L += boot_lines(P, subset)
        L.append("")
    # robustness over the 9 configurations: QC within-trial rho and QC rho
    L.append("## Range over the 9 configurations (IK subset, QC target)\n")
    keys = ["ik_rms", "det_disagree", "jerk_mean", "bone_mean", "model–augmenter disagreement [ens]",
            "uncertainty (ensemble)", "uncertainty (MC, 6 seeds)", "rankavg(baselines) [ens]",
            "rankavg(baselines+unc) [ens]", "rankavg(existing controls) [ens]", "rankavg(existing controls+unc) [ens]",
            "logit LOSO (existing controls) [ens]", "logit LOSO (existing controls+unc) [ens]", "logit LOSO (baselines) [ens]", "logit LOSO (baselines+unc) [ens]",
            "cam_disagree (NEAR-ORACLE)"]
    L.append("| method | " + " | ".join(R) + " |")
    L.append("|---|" + "---|" * len(R))
    allrows = {c: rows_for(r, "ik_subset") for c, r in R.items()}
    for k in keys:
        L.append(f"| {k} | " + " | ".join(f"{allrows[c][k]['QC ρ within-trial'][0]:.3f} / {allrows[c][k]['QC ρ'][0]:.3f}"
                                         for c in R) + " |")
    L.append("\n(cells: ρ within-trial / global ρ)")
    # how often uncertainty beats the best practical baseline (ensemble, IK subset)
    wins = []
    for c, r in R.items():
        b = r["ik_subset"]["en"]["en"]["boot_unc_minus_best"]["rho_within_trial"]
        wins.append(f"{c}: {b['median']:+.3f} [{b['ci_95'][0]:+.3f}, {b['ci_95'][1]:+.3f}]")
    L.append("\nΔ ρ within-trial, ensemble uncertainty − best practical baseline, per configuration: " + "; ".join(wins))
    txt = "\n".join(L) + "\n"
    open(os.path.join(D, "qc_baselines_table.md"), "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
