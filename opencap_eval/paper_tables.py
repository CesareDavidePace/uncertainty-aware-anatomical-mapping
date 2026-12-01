"""LaTeX tables for the ESWA manuscript, generated from the analysis JSON files only.
Writes paper/manuscript_eswa/tables/*.tex. Usage: python opencap_eval/paper_tables.py
"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(os.environ.get("UAM_PAPER_DIR", os.path.join(ROOT, "paper/manuscript_eswa")), "tables")
J = lambda p: json.load(open(os.path.join(ROOT, p)))
SEEDS = [42, 43, 44, 45, 46, 47]


def ms(v, f="%.3f"):
    v = np.asarray(list(v), float)
    return (f % v.mean()) + r" $\pm$ " + (f % v.std(ddof=1))


def write(name, s):
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, name), "w").write(s)
    print("wrote", name)


def table_training():
    """Ensemble cell: full 5-member value, then (SD over the 5 leave-one-member-out 4-member ensembles)."""
    comp = J("outputs/revision2_composition_final/composition.json")
    agg = J("outputs/revision2_final/mc6seeds_summary.json")
    loo_mpjpe = J("outputs/revision2_final/ensemble_loo_summary.json")["aggregate"]["exact17_lower.mpjpe_mm"]["sd"]
    loo_path = os.path.join(ROOT, "outputs/revision2_composition_loo/composition.json")
    loo = [v["exact17_matched"] for k, v in json.load(open(loo_path)).items() if "_loo_" in k] if os.path.exists(loo_path) else None
    m = [comp[f"lstm_mc_canon_s{s}"]["exact17_matched"] for s in SEEDS]
    e = comp["deep_ensemble_canon"]["exact17_matched"]
    st = lambda d, k: d["stratified"][k]
    gl = lambda d, k: d["global_"][k]

    def ens(fun, k, f="%.3f"):
        v = f % fun(e, k)
        sd = r"\TODO{LOO}" if loo is None else f % np.std([fun(x, k) for x in loo], ddof=1)
        return v + r" ($\pm$ " + sd + ")"
    rows = [("Mean landmark error (mm)", ms(agg["aggregate"]["exact17_lower.mpjpe_mm"]["per_seed"].values(), "%.2f"),
             "%.2f" % agg["references"]["deep_ensemble_canon"]["exact17_lower.mpjpe_mm"] + r" ($\pm$ " + "%.2f" % loo_mpjpe + ")"),
            (r"$\rho$ within clip", ms([st(x, "within_clip_rho_mean") for x in m]), ens(st, "within_clip_rho_mean")),
            (r"$\rho$ within dataset", ms([st(x, "within_dataset_pooled_percentile_rho") for x in m]), ens(st, "within_dataset_pooled_percentile_rho")),
            (r"$\rho$ global", ms([gl(x, "spearman") for x in m]), ens(gl, "spearman")),
            ("nAUSE global", ms([gl(x, "nause") for x in m]), ens(gl, "nause")),
            ("nAUSE within dataset", ms([st(x, "within_dataset_percentile_nause") for x in m]), ens(st, "within_dataset_percentile_nause"))]
    s = [r"\begin{tabular}{lcc}", r"\toprule", r"Metric & MC dropout (6 seeds) & Deep ensemble (5 members) \\", r"\midrule"]
    s += [f"{a} & {b} & {c} \\\\" for a, b, c in rows]
    s += [r"\bottomrule", r"\end{tabular}"]
    write("tab_training_domain.tex", "\n".join(s) + "\n")


def table_opencap_own():
    q = J("outputs/opencap_qc_baselines/qc_baselines_HRNet__2-cameras.json")["ik_subset"]
    en = q["en"]["en"]["own_error"]["unc_en"]
    mc = [q["mc"][str(s)]["own_error"]["unc_mc"] for s in SEEDS]
    keys = [("rho_within_trial", r"$\rho$ within trial", "%.3f"), ("rho", r"$\rho$ global", "%.3f"),
            ("nause", "nAUSE", "%.3f"), ("risk@100", "Error, all frames (mm)", "%.2f"),
            ("risk@75", "Error at 75\\% coverage (mm)", "%.2f"), ("risk@50", "Error at 50\\% coverage (mm)", "%.2f"),
            ("auroc_p90", "AUROC, error $>$ p90", "%.3f"), ("ap_p90", "AP, error $>$ p90", "%.3f")]
    lp = os.path.join(ROOT, "outputs/opencap_loo/loo_opencap.json")
    loo = J("outputs/opencap_loo/loo_opencap.json")["aggregate_mean_sd_over_5_loo"] if os.path.exists(lp) else None
    s = [r"\begin{tabular}{lcc}", r"\toprule", r"Metric & MC dropout (6 seeds) & Deep ensemble \\", r"\midrule"]
    for k, lab, f in keys:
        sd = "" if loo is None else r" ($\pm$ " + (f % loo[f"own_root_relative.{k}"]["sd"]) + ")"
        s.append(f"{lab} & {ms([x[k] for x in mc], f)} & {f % en[k]}{sd} \\\\")
    s += [r"\bottomrule", r"\end{tabular}"]
    write("tab_opencap_own.tex", "\n".join(s) + "\n")


def table_qc():
    q = J("outputs/opencap_qc_baselines/qc_baselines_HRNet__2-cameras.json")["ik_subset"]
    en = q["en"]["en"]
    mcs = [q["mc"][str(s)] for s in SEEDS]
    rows = [("IK residual, RMS", "ik_rms", "x"), ("IK residual, max", "ik_max", "x"),
            ("Keypoint acceleration", "acc_mean", "x"), ("Keypoint jerk, mean", "jerk_mean", "x"),
            ("Keypoint jerk, max", "jerk_max", "x"), ("Bone-length inconsistency, mean", "bone_mean", "x"),
            ("Bone-length inconsistency, max", "bone_max", "x"), ("Detector disagreement", "det_disagree", "x"),
            ("Model--augmenter disagreement (ensemble)", "modaug", "x"),
            ("\\textbf{Uncertainty, deep ensemble}", "unc_en", "x"),
            ("\\textbf{Uncertainty, MC dropout (6 seeds)}", "unc_mc", "mc"),
            ("Existing checks, rank average", "rankavg(existing)", "x"),
            ("Existing checks + ensemble uncertainty, rank average", "rankavg(existing+unc)", "x"),
            ("Existing checks, logistic (LOSO)", "logit(existing)", "x"),
            ("Existing checks + ensemble uncertainty, logistic (LOSO)", "logit(existing+unc)", "x"),
            ("\\textit{Camera-count disagreement (near-oracle)}", "cam_disagree (near-oracle)", "x")]
    cols = [("qc_augmenter", "rho_within_trial"), ("qc_augmenter", "rho"), ("qc_augmenter", "nause"),
            ("qc_augmenter", "risk@50"), ("qc_augmenter", "risk@75"),
            ("qc_augmenter_uhlrich", "rho_within_trial"), ("qc_augmenter_uhlrich", "rho"), ("qc_augmenter_uhlrich", "risk@50")]
    s = [r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule",
         r" & \multicolumn{5}{c}{Root-relative protocol} & \multicolumn{3}{c}{Uhlrich protocol} \\",
         r"\cmidrule(lr){2-6}\cmidrule(lr){7-9}",
         r"Signal & $\rho_{\mathrm{trial}}$ & $\rho$ & nAUSE & Err@50\% & Err@75\% & $\rho_{\mathrm{trial}}$ & $\rho$ & Err@50\% \\",
         r"\midrule"]
    f = lambda v, k: ("%.1f" if k.startswith("risk") else "%.3f") % v
    for lab, key, kind in rows:
        cells = []
        for t, k in cols:
            if kind == "x":
                cells.append(f(en[t][key][k], k))
            else:
                v = np.array([m[t][key][k] for m in mcs])
                cells.append(f(v.mean(), k) + r"\,$\pm$\," + f(v.std(ddof=1), k))
        s.append(lab + " & " + " & ".join(cells) + r" \\")
        if key in ("det_disagree", "unc_mc", "logit(existing+unc)"):
            s.append(r"\midrule")
    allm = en["qc_augmenter"]["unc_en"]["risk@100"]
    allu = en["qc_augmenter_uhlrich"]["unc_en"]["risk@100"]
    s += [r"\bottomrule", r"\end{tabular}"]
    write("tab_qc.tex", "\n".join(s) + "\n")
    write("tab_qc_note.tex", f"Augmenter error on all frames: {allm:.1f}\\,mm (root-relative), {allu:.1f}\\,mm (Uhlrich protocol).")


def table_selfcheck():
    r = J("outputs/opencap_ik_model/ik_model_analysis.json")
    h = J("outputs/opencap_hybrid/hybrid_selfcheck.json")["selfcheck"]
    lp = os.path.join(ROOT, "outputs/opencap_loo/loo_opencap.json")
    loo = J("outputs/opencap_loo/loo_opencap.json")["aggregate_mean_sd_over_5_loo"] if os.path.exists(lp) else None
    blocks = [("Root-relative error (frame set $\\mathcal{F}$)",
               [("Model uncertainty", lambda t: r[t]["metrics"]["unc"]),
                ("IK residual of the model's markers (RMS)", lambda t: r[t]["metrics"]["ik_rms (model markers)"]),
                ("IK residual of the model's markers, 17 landmarks", lambda t: r[t]["metrics"]["ik17 (model markers)"]),
                ("Uncertainty + IK residual, rank average", lambda t: r[t]["metrics"]["rankavg(unc, ik_rms model)"])]),
              ("Hybrid output, Uhlrich protocol", 
               [("Model uncertainty", lambda t: h[t]["metrics"]["unc"]),
                ("IK residual of the hybrid markers (RMS)", lambda t: h[t]["metrics"]["ik_rms (hybrid markers)"]),
                ("IK residual of the hybrid markers, 17 landmarks", lambda t: h[t]["metrics"]["ik17 (hybrid markers)"]),
                ("Uncertainty + IK residual, rank average", lambda t: h[t]["metrics"]["rankavg(unc, ik_rms)"])])]
    s = [r"\begin{tabular}{lcccccc}", r"\toprule",
         r" & \multicolumn{3}{c}{Deep ensemble} & \multicolumn{3}{c}{MC dropout (seed 42)} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         r"Signal & $\rho_{\mathrm{trial}}$ & $\rho$ & nAUSE & $\rho_{\mathrm{trial}}$ & $\rho$ & nAUSE \\"]
    for title, rows in blocks:
        s += [r"\midrule", r"\multicolumn{7}{l}{\textit{" + title + r"}} \\"]
        blk = "selfcheck_root_relative" if title.startswith("Root") else "selfcheck_hybrid_uhlrich"
        for lab, fn in rows:
            c = []
            sig = "unc" if lab == "Model uncertainty" else ("ik" if "(RMS)" in lab else None)
            for tag in ("en", "mc"):
                mm = fn(tag)
                for k in ("rho_within_trial", "rho", "nause"):
                    cell = "%.3f" % mm[k]
                    if tag == "en" and loo is not None and sig is not None:
                        cell += r" ($\pm$ %.3f)" % loo[f"{blk}.{sig}.{k}"]["sd"]
                    c.append(cell)
            s.append(lab + " & " + " & ".join(c) + r" \\")
    s += [r"\bottomrule", r"\end{tabular}"]
    write("tab_selfcheck.tex", "\n".join(s) + "\n")


def table_cost():
    b = J("outputs/benchmark_cost/benchmark_cost.json")["cpu"]
    rows = [("Single network, one pass", b["single_pass_ms_per_frame"], b["weights_mb_per_network"], 1),
            ("MC dropout, $M=10$", b["mc_M10_ms_per_frame"], b["weights_mb_per_network"], 10),
            ("MC dropout, $M=20$", b["mc_M20_ms_per_frame"], b["weights_mb_per_network"], 20),
            ("MC dropout, $M=50$", b["mc_M50_ms_per_frame"], b["weights_mb_per_network"], 50),
            ("Deep ensemble, 5 members", b["ensemble5_ms_per_frame"], b["ensemble5_weights_mb"], 5)]
    s = [r"\begin{tabular}{lcccc}", r"\toprule",
         r"Estimator & Forward passes & ms/frame & ms per 10-s trial & Weights (MB) \\", r"\midrule"]
    for lab, t, w, n in rows:
        s.append(f"{lab} & {n} & {t:.3f} & {t * 600:.0f} & {w:.1f} \\\\")
    s += [r"\bottomrule", r"\end{tabular}"]
    write("tab_cost.tex", "\n".join(s) + "\n")


if __name__ == "__main__":
    table_training()
    table_opencap_own()
    table_qc()
    table_selfcheck()
    table_cost()
