"""Supplementary tables/figures (S1-S7) for the ESWA manuscript, generated from analysis outputs only.
Writes paper/manuscript_eswa/supp_tables/*.tex and supp figures.
Usage: python opencap_eval/supp_tables.py
"""
import glob
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(os.environ.get("UAM_PAPER_DIR", os.path.join(ROOT, "paper/manuscript_eswa")), "supp_tables")
FIG = os.path.join(os.environ.get("UAM_PAPER_DIR", os.path.join(ROOT, "paper/manuscript_eswa")), "figures")
J = lambda p: json.load(open(os.path.join(ROOT, p)))
SEEDS = [42, 43, 44, 45, 46, 47]
CFGS = [f"{d}__{c}" for d in ("HRNet", "OpenPose_highAccuracy", "OpenPose_default") for c in ("2-cameras", "3-cameras", "5-cameras")]
CFGLAB = lambda c: c.replace("OpenPose_highAccuracy", "OP-HA").replace("OpenPose_default", "OP-def").replace("__", ", ").replace("-cameras", " cam")
REV = os.path.join(ROOT, "outputs/revision2_amass_recomputed/summary.json")  # legacy models, recomputed


def ms(v, f="%.3f"):
    v = np.asarray(list(v), float)
    return (f % v.mean()) + r"\,$\pm$\," + (f % v.std(ddof=1))


def tab(name, header, rows, align=None, size=None):
    os.makedirs(OUT, exist_ok=True)
    align = align or "l" + "c" * (len(header) - 1)
    s = ([size] if size else []) + [r"\begin{tabular}{" + align + "}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    for r in rows:
        s.append(r if isinstance(r, str) else " & ".join(r) + r" \\")
    s += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(OUT, name), "w").write("\n".join(s) + "\n")
    print("wrote", name)


# ---------------------------------------------------------------- S1 legacy models
def s1():
    d = json.load(open(REV))
    names = [("lstm_mc", "LSTM, MC dropout ($M=50$)"), ("deep_ensemble", "LSTM deep ensemble (5)"),
             ("lstm_hetero_hardclamp", "LSTM heteroscedastic + MC, hard clamp"),
             ("lstm_hetero_softclamp", "LSTM heteroscedastic + MC, soft bound"),
             ("transformer_head005", "Transformer, head dropout 0.05 (MC)"),
             ("transformer_nohead", "Transformer, deterministic")]
    rows = []
    for k, lab in names:
        m = d[k]["metrics"]["exact17_lower"]
        rho = "--" if k == "transformer_nohead" else "%.3f" % m["spearman"]
        na = "--" if k == "transformer_nohead" else "%.3f" % m["nause"]
        rows.append([lab, "%.2f" % m["mpjpe_mm"], rho, na, "%.2f" % m["risk_at_coverage_mm"]["50"]])
    tab("s1_legacy.tex", ["Model (legacy label order)", "Error (mm)", r"$\rho$ global", "nAUSE", "Err@50\\% (mm)"], rows)


# ---------------------------------------------------------------- S2 composition
def s2():
    c = J("outputs/revision2_composition_final/composition.json")
    defs = [("paper_unc", "All 43 outputs"), ("valid_only_unc", "Landmarks with ground truth"),
            ("exact17_matched", "17 landmarks (matched)"), ("exact25_matched", "25 landmarks (matched)")]
    rows = []
    for dk, dl in defs:
        e = c["deep_ensemble_canon"][dk]
        mc = [c[f"lstm_mc_canon_s{s}"][dk] for s in SEEDS]
        for lab, get in ((r"$\rho$ global", lambda x: x["global_"]["spearman"]), (r"$\rho$ full clips", lambda x: x["full"]["spearman"]),
                         (r"$\rho$ body-only clips", lambda x: x["bodyonly"]["spearman"]),
                         (r"$\rho$ within dataset", lambda x: x["stratified"]["within_dataset_pooled_percentile_rho"]),
                         (r"$\rho$ within clip", lambda x: x["stratified"]["within_clip_rho_mean"])):
            rows.append([dl if lab == r"$\rho$ global" else "", lab, "%.3f" % get(e), ms(get(x) for x in mc)])
        rows.append(r"\midrule" if dk != defs[-1][0] else "")
    rows = [r for r in rows if r != ""]
    tab("s2_definitions.tex", ["Uncertainty score over", "Metric", "Ensemble", "MC dropout (6 seeds)"], rows, align="llcc")
    # deciles of the ensemble: body-only share, all-43 vs matched-17
    rows = []
    a, b = c["deep_ensemble_canon"]["paper_unc"]["deciles"], c["deep_ensemble_canon"]["exact17_matched"]["deciles"]
    for x, y in zip(a, b):
        rows.append([str(x["decile"]), "%.1f" % x["mean_error_mm"], "%.2f" % x["share_bodyonly"], "%.1f" % y["mean_error_mm"], "%.2f" % y["share_bodyonly"]])
    tab("s2_deciles.tex", ["Uncertainty decile", "Error (mm)", "Body-only share", "Error (mm)", "Body-only share"], rows)


# ---------------------------------------------------------------- S3 nine configurations
def s3():
    S = J("outputs/opencap_seeds/opencap_seeds_summary.json")["summary"]
    rows = []
    for cfg in CFGS:
        x = S[cfg]
        q = J(f"outputs/opencap_qc_baselines/qc_baselines_{cfg}.json")["ik_subset"]
        own_en = q["en"]["en"]["own_error"]["unc_en"]["rho_within_trial"]
        own_mc = [q["mc"][str(s)]["own_error"]["unc_mc"]["rho_within_trial"] for s in SEEDS]
        qc_en = q["en"]["en"]["qc_augmenter"]["unc_en"]["rho_within_trial"]
        qc_ik = q["en"]["en"]["qc_augmenter"]["ik_rms"]["rho_within_trial"]
        rows.append([CFGLAB(cfg), "%.1f" % x["mc_seeds"]["m17.qc_aug.mpjpe_mm"]["mean"], "%.1f" % x["ensemble"]["m17.mpjpe_mm"],
                     ms(x["mc_seeds"]["m17.mpjpe_mm"]["per_seed"].values(), "%.1f"),
                     "%.3f" % own_en, ms(own_mc), "%.3f" % qc_en, "%.3f" % qc_ik])
    tab("s3_configs.tex", ["Configuration", "Augmenter err", "Ensemble err", "MC err", r"Ens. $\rho_{\mathrm{trial}}$",
                           r"MC $\rho_{\mathrm{trial}}$", r"QC: unc. $\rho_{\mathrm{trial}}$", r"QC: IK $\rho_{\mathrm{trial}}$"], rows, size=r"\footnotesize")
    # per activity, primary configuration, matched-17, all frames (global rho within each activity)
    acts = None
    per = {}
    for s in SEEDS:
        M = J(f"outputs/opencap_seeds/metrics_s{s}__HRNet__2-cameras.json")
        per[s] = M["mc"]["matched17"]["per_activity"]
        acts = sorted(per[s])
        if s == 42:
            en = M["en"]["matched17"]["per_activity"]
            n_act = {a: M["mc"]["per_activity"][a]["n"] for a in acts}
    lab = {"DJ": "Drop jump", "DJAsym": "Drop jump, asymmetric", "STS": "Sit-to-stand", "STSweakLegs": "Sit-to-stand, reduced leg use",
           "squats": "Squat", "squatsAsym": "Squat, asymmetric", "walking": "Walking", "walkingTS": "Walking, trunk sway"}
    rows = [[lab.get(a, a), str(n_act[a]), "%.3f" % en[a]["spearman"], ms(per[s][a]["spearman"] for s in SEEDS),
             "%.3f" % en[a]["nause"], ms(per[s][a]["nause"] for s in SEEDS)] for a in acts]
    tab("s3_activity.tex", ["Activity", "Frames", r"Ens. $\rho$", r"MC $\rho$", "Ens. nAUSE", "MC nAUSE"], rows)


# ---------------------------------------------------------------- S4 calibration
def s4():
    C = J("outputs/opencap_calibration/calibration.json")
    rows = []
    for cfg in CFGS:
        e, mc = C[cfg]["ensemble"], C[cfg]["mc"]
        r = [CFGLAB(cfg)]
        for v in ("raw", "scale_only_loso"):
            r += ["%.3f" % e[v]["coverage@95"], ms(m[v]["coverage@95"] for m in mc.values()), "%.3f" % e[v]["ece"], ms(m[v]["ece"] for m in mc.values())]
        r += ["%.3f" % e["recalibrated"]["coverage@95"]]
        rows.append(r)
    tab("s4_calibration.tex", ["Configuration", "Ens. cov95", "MC cov95", "Ens. ECE", "MC ECE",
                               "Ens. cov95", "MC cov95", "Ens. ECE", "MC ECE", "Ens. cov95 (diag.)"], rows, size=r"\scriptsize")
    # PIT histograms, primary configuration
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    e, m42 = C["HRNet__2-cameras"]["ensemble"], C["HRNet__2-cameras"]["mc"]["s42"]
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.2), sharey=True)
    x = np.arange(10) / 10 + 0.05
    for a, (lab, d) in zip(ax, (("Deep ensemble", e), ("MC dropout, seed 42", m42))):
        for v, col, ls in (("raw", "#d1495b", "-"), ("scale_only_loso", "#1b6ca8", "-")):
            h = np.array(d[v]["pit_hist10"], float)
            a.step(x, h / h.sum() * 10, where="mid", color=col, ls=ls, label="raw" if v == "raw" else "scale-only (LOSO)")
        a.axhline(1, color="k", lw=0.8, ls=":")
        a.set(title=lab, xlabel="PIT")
    ax[0].set_ylabel("Density")
    ax[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, "supp_pit.pdf"))
    print("wrote supp_pit.pdf")


# ---------------------------------------------------------------- S5 fixed threshold
def s5():
    rows = []
    M = {s: J(f"outputs/opencap_seeds/metrics_s{s}__HRNet__2-cameras.json") for s in SEEDS}
    fe = M[42]["en"]["matched17"]["fixed_threshold_50mm"]
    fm = [M[s]["mc"]["matched17"]["fixed_threshold_50mm"] for s in SEEDS]
    rows.append(["Video (all 47{,}822 frames), deep ensemble", "%.3f" % fe["outlier_prevalence"], "%.3f" % fe["roc_auc"], "%.3f" % fe["pr_auc"]])
    rows.append(["Video, MC dropout (6 seeds)", ms(x["outlier_prevalence"] for x in fm), ms(x["roc_auc"] for x in fm), ms(x["pr_auc"] for x in fm)])
    d = J("outputs/revision2_final/summary.json")
    te = d["deep_ensemble_canon"]["metrics"]["exact17_lower"]["fixed_threshold_50mm"]
    tm = [d[f"lstm_mc_canon_s{s}"]["metrics"]["exact17_lower"]["fixed_threshold_50mm"] for s in SEEDS]
    rows.append(["Training domain$^{a}$, deep ensemble", "%.4f" % te["outlier_prevalence"], "%.3f" % te["roc_auc"], "%.3f" % te["pr_auc"]])
    rows.append(["Training domain$^{a}$, MC dropout (6 seeds)", ms((x["outlier_prevalence"] for x in tm), "%.4f"), ms(x["roc_auc"] for x in tm), ms(x["pr_auc"] for x in tm)])
    tab("s5_fixed50.tex", ["Data and estimator", "Prevalence", "AUROC", "AUPRC"], rows)


# ---------------------------------------------------------------- S6 per seed
def s6():
    c = J("outputs/revision2_composition_final/composition.json")
    q = J("outputs/opencap_qc_baselines/qc_baselines_HRNet__2-cameras.json")["ik_subset"]
    hy = J("outputs/opencap_hybrid/hybrid.json")
    agg = J("outputs/revision2_final/mc6seeds_summary.json")["aggregate"]["exact17_lower.mpjpe_mm"]["per_seed"]
    rows = []
    for s in SEEDS:
        x = c[f"lstm_mc_canon_s{s}"]["exact17_matched"]
        o = q["mc"][str(s)]["own_error"]["unc_mc"]
        h = hy["diff_vs_augmenter_mm"][f"mc_s{s}"]
        rows.append([str(s), "%.2f" % agg[f"lstm_mc_canon_s{s}"], "%.3f" % x["stratified"]["within_clip_rho_mean"],
                     "%.3f" % x["stratified"]["within_dataset_pooled_percentile_rho"], "%.3f" % x["global_"]["spearman"],
                     "%.2f" % o["risk@100"], "%.3f" % o["rho_within_trial"], "%.3f" % o["rho"],
                     "%+.2f [%+.2f, %+.2f]" % (h["mean"], h["ci_95"][0], h["ci_95"][1])])
    tab("s6_seeds.tex", ["Seed", "Err (mm)", r"$\rho$ clip", r"$\rho$ dataset", r"$\rho$ global", "Err (mm)", r"$\rho_{\mathrm{trial}}$",
                         r"$\rho$ global", r"Hybrid $-$ aug. (mm)"], rows, size=r"\footnotesize")
    L = J("outputs/revision2_final/ensemble_loo_summary.json")["aggregate"]["exact17_lower.mpjpe_mm"]["per_seed"]
    loo_path = os.path.join(ROOT, "outputs/revision2_composition_loo/composition.json")
    loo = json.load(open(loo_path)) if os.path.exists(loo_path) else {}
    rows = []
    for s in range(43, 48):
        k = f"deep_ensemble_canon_loo_s{s}"
        x = loo.get(k, {}).get("exact17_matched")
        cell = (lambda f: "%.3f" % f(x)) if x else (lambda f: r"\TODO{T4}")
        rows.append([str(s), "%.2f" % L[k], cell(lambda y: y["stratified"]["within_clip_rho_mean"]),
                     cell(lambda y: y["stratified"]["within_dataset_pooled_percentile_rho"]), cell(lambda y: y["global_"]["spearman"]),
                     cell(lambda y: y["global_"]["nause"])])
    tab("s6_loo.tex", ["Member left out", "Err (mm)", r"$\rho$ clip", r"$\rho$ dataset", r"$\rho$ global", "nAUSE"], rows)


# ---------------------------------------------------------------- S7 provenance
def s7():
    c = J("outputs/revision2_composition_final/composition.json")["deep_ensemble_canon"]["exact17_matched"]["per_dataset"]
    meta = [("dataset0", "Falisse2017EMGDrivenOE_dataset1", "Functional knee-joint motions", False),
            ("dataset1", "Uhlrich2022MuscleCR_dataset2", "Walking, gait retraining", True),
            ("dataset5", "Rosenberg2020PredictingWR_dataset3", "Walking with ankle exoskeletons", False),
            ("dataset7", "Swinnen2019HabitualFS_dataset4", "Running", True),
            ("dataset8", "Swinnen2021ChangingSF_dataset5", "Running", False),
            ("dataset9", "Thompson2017BiomechanicalEO_dataset6,ThompsonKolesar2018AgeIB_dataset7", "Cutting (preplanned, unanticipated), double- and single-leg jumps", True),
            ("dataset10", "mocap_cs_cmu_edu_dataset8", "Varied (CMU database)", False),
            ("dataset11", "Gatti2020HipAA_dataset10,Gatti2021EquationsTP_dataset9", "Cycling", False),
            ("dataset23", "VanHooren2022MuscleFA_dataset11", "Hamstring exercises", False),
            ("dataset24", "Schreiber2019AMD_dataset12", "Walking at several speeds", False),
            ("dataset25", "Koelewijn2019MetabolicCC_dataset13", "Walking", True),
            ("dataset26", "Lencioni2019HumanKK_dataset14", "Walking, stairs", True),
            ("dataset27", "Szczsna2021OpticalMC_dataset15", "Karate techniques", False)]
    rows = [[d.replace("dataset", "Dataset"), r"\citet{" + ref + "}", act, "yes" if bo else "no",
             "{:,}".format(int(c[d]["n"])).replace(",", "{,}")] for d, ref, act, bo in meta]
    tab("s7_datasets.tex", ["ID", "Source", "Activities", "No arm markers", "Test frames"], rows, align="llp{4.2cm}cc", size=r"\footnotesize")


if __name__ == "__main__":
    s1(); s2(); s3(); s4(); s5(); s6(); s7()
