"""Every number of the abstract and highlights, from one script, with its source and definition.

OpenCap numbers use ONE frame set F (HRNet, 2 cameras): frames of the run_inference npz
(desynchronised trials excluded) that lie inside the IK window of the released OpenCap IK
(augmenter markers) AND of the IK runs on the ensemble and MC-s42 markers, and for which every
non-IK baseline is finite. Landmarks: 17 lower-body + trunk (matched definition: error and
uncertainty on the same 17). Main metric: Spearman rho within trial (mean over trials).
AMASS-side numbers (Falisse et al. 2025 marker-enhancer data) are read from the revision-2 outputs.
Outputs: outputs/headline_numbers/headline_numbers.{json,md}
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from opencap_eval.common import DATA_ROOT_DEFAULT, LOWER_EXACT_IDX  # noqa: E402
from opencap_eval.ik_model_analysis import ik_scores  # noqa: E402
from opencap_eval.metrics import frame_error  # noqa: E402
from opencap_eval.qc_baselines import (boot_delta, pct_rank, risk, trial_scores,  # noqa: E402
                                       within_trial_rho)
from opencap_eval.run_inference import load_trial  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

CFG = "HRNet__2-cameras"
NPZ = os.path.join(ROOT, "outputs/opencap_seeds")
OUT = os.path.join(ROOT, "outputs/headline_numbers")
SEEDS = [42, 43, 44, 45, 46, 47]
EXISTING = ["ik_rms", "ik_max", "acc_mean", "jerk_mean", "jerk_max", "bone_mean", "bone_max", "det_disagree"]


def main():
    os.makedirs(OUT, exist_ok=True)
    L = LOWER_EXACT_IDX
    z = np.load(os.path.join(NPZ, f"s42__{CFG}.npz"))
    subj, trial, frame = z["subject"], z["trial"], z["frame"]
    key = np.char.add(np.char.add(subj, "/"), trial)
    n = len(frame)
    B = {k: np.full(n, np.nan) for k in EXISTING + ["cam_disagree", "_aug_err_uhlrich"]}
    IKM = {src: np.full(n, np.nan) for src in ("en", "mc")}
    for k_ in np.unique(key):
        s_, t_ = k_.split("/")
        sel = np.flatnonzero(key == k_)
        T = trial_scores("HRNet", "2-cameras", s_, t_)
        for name, x in T.items():
            B[name][sel] = x[frame[sel]]
        d = load_trial(os.path.join(DATA_ROOT_DEFAULT, s_, "MarkerData", "Video", "HRNet", "2-cameras", f"{t_}_videoAndMocap.trc"))
        tf = d["t"][frame[sel]]
        for src in IKM:
            IKM[src][sel] = ik_scores(src, s_, t_, tf)["ik_rms"]
    F = np.all([np.isfinite(B[k]) for k in EXISTING + ["cam_disagree"]], 0) & np.isfinite(IKM["en"]) & np.isfinite(IKM["mc"])
    F &= np.isfinite(B["_aug_err_uhlrich"])
    np.save(os.path.join(OUT, "frame_set_F.npy"), F)  # boolean mask over the rows of s42__HRNet__2-cameras.npz
    tr, sb = key[F], subj[F]
    gt, aug = z["gt_c"][F], z["aug_c"][F]
    e_aug = frame_error(aug, gt, L)
    e_aug_uh = B["_aug_err_uhlrich"][F]
    u_en = z["var_en"][F][:, L].mean(axis=(1, 2))
    e_en = frame_error(z["mu_en"][F], gt, L)
    H = {"frame_set_F": dict(config=CFG, n_frames_npz=int(n), n_frames_F=int(F.sum()), n_trials=int(len(np.unique(tr))),
                             n_subjects=int(len(np.unique(sb))))}

    # (0) calibration of the ensemble on F (raw predictive Gaussian, 17 landmarks x 3 axes, root-relative)
    from opencap_eval.calibration import calib
    H["calibration_ensemble_F"] = calib(z["mu_en"][F], z["var_en"][F], gt, sb)
    # (1) own-error ranking under shift: ensemble vs MC (6 seeds)
    H["own_rho_within_trial_ensemble"] = within_trial_rho(u_en, e_en, tr)[0]
    H["own_rho_global_ensemble"] = float(spearmanr(u_en, e_en).correlation)
    mc_w, mc_g = [], []
    for s in SEEDS:
        zs = np.load(os.path.join(NPZ, f"s{s}__{CFG}.npz"))
        u = zs["var_mc"][F][:, L].mean(axis=(1, 2))
        e = frame_error(zs["mu_mc"][F], gt, L)
        mc_w.append(within_trial_rho(u, e, tr)[0])
        mc_g.append(float(spearmanr(u, e).correlation))
    H["own_rho_within_trial_mc_seeds"] = dict(mean=float(np.mean(mc_w)), sd=float(np.std(mc_w, ddof=1)), per_seed=mc_w)
    H["own_rho_global_mc_seeds"] = dict(mean=float(np.mean(mc_g)), sd=float(np.std(mc_g, ddof=1)))

    # (2) self-check: ensemble uncertainty vs IK residual of the ensemble's own markers (target: ensemble error)
    ik_en = IKM["en"][F]
    H["selfcheck_rho_within_trial_ik_on_ensemble_markers"] = within_trial_rho(ik_en, e_en, tr)[0]
    H["selfcheck_rho_global_ik_on_ensemble_markers"] = float(spearmanr(ik_en, e_en).correlation)
    H["selfcheck_boot_unc_minus_ik"] = boot_delta(u_en, ik_en, e_en, tr, sb)

    # (3) QC of the released augmenter: ensemble uncertainty vs released IK residual, and combination
    Bx = {k: B[k][F] for k in EXISTING}
    for tname, e in (("root_relative", e_aug), ("uhlrich", e_aug_uh)):
        q = {"augmenter_error_mm_all": float(e.mean()),
             "augmenter_error_mm_at50_by_ensemble_unc": risk(u_en, e, 0.5),
             "augmenter_error_mm_at75_by_ensemble_unc": risk(u_en, e, 0.75),
             "rho_within_trial_ensemble_unc": within_trial_rho(u_en, e, tr)[0],
             "rho_within_trial_released_ik_rms": within_trial_rho(Bx["ik_rms"], e, tr)[0],
             "rho_global_ensemble_unc": float(spearmanr(u_en, e).correlation),
             "rho_global_released_ik_rms": float(spearmanr(Bx["ik_rms"], e).correlation)}
        ra_x = np.nanmean(np.stack([pct_rank(Bx[k]) for k in EXISTING]), 0)
        ra_xu = np.nanmean(np.stack([pct_rank(Bx[k]) for k in EXISTING] + [pct_rank(u_en)]), 0)
        q["rho_within_trial_rankavg_existing"] = within_trial_rho(ra_x, e, tr)[0]
        q["rho_within_trial_rankavg_existing_plus_unc"] = within_trial_rho(ra_xu, e, tr)[0]
        q["boot_rankavg_existing_plus_unc_minus_existing"] = boot_delta(ra_xu, ra_x, e, tr, sb)
        q["boot_unc_minus_released_ik_rms"] = boot_delta(u_en, Bx["ik_rms"], e, tr, sb)
        H[f"qc_augmenter_{tname}"] = q

    # (4) ceiling: best within-trial rho of any single signal (own error and QC, root-relative)
    sig = dict(Bx, unc_en=u_en, cam_disagree=B["cam_disagree"][F], ik_on_ensemble_markers=ik_en,
               model_aug_disagreement=np.linalg.norm(z["mu_en"][F][:, L] - aug[:, L], axis=-1).mean(1))
    H["max_within_trial_rho_any_signal"] = {
        t: max(((k, within_trial_rho(v, e, tr)[0]) for k, v in sig.items()), key=lambda kv: kv[1])
        for t, e in (("own_error_ensemble", e_en), ("qc_augmenter_root_relative", e_aug), ("qc_augmenter_uhlrich", e_aug_uh))}

    # (5) training-domain numbers (Falisse et al. 2025 marker-enhancer data, test split)
    comp = json.load(open(os.path.join(ROOT, "outputs/revision2_composition_final/composition.json")))
    st = lambda d: d["stratified"]
    mc17 = [comp[f"lstm_mc_canon_s{s}"]["exact17_matched"] for s in SEEDS]
    en17 = comp["deep_ensemble_canon"]["exact17_matched"]
    v = [st(m)["within_dataset_pooled_percentile_rho"] for m in mc17]
    H["train_domain_within_dataset_rho_mc_seeds"] = dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)))
    H["train_domain_within_dataset_rho_ensemble"] = st(en17)["within_dataset_pooled_percentile_rho"]
    v = [st(m)["within_clip_rho_mean"] for m in mc17]
    H["train_domain_within_clip_rho_mc_seeds"] = dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)))
    H["train_domain_within_clip_rho_ensemble"] = st(en17)["within_clip_rho_mean"]
    # pitfall 3: single training run vs six seeds (original uncertainty definition, global rho)
    v = [comp[f"lstm_mc_canon_s{s}"]["paper_unc"]["global_"]["spearman"] for s in SEEDS]
    H["pitfall_single_run_global_rho"] = comp["lstm_mc"]["paper_unc"]["global_"]["spearman"]
    H["pitfall_six_seeds_global_rho"] = dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)), min=float(min(v)), max=float(max(v)))
    # pitfall 1: canonical ensemble, uncertainty averaged over all 43 outputs vs on evaluated landmarks
    ce = comp["deep_ensemble_canon"]
    H["pitfall_definition_ensemble_global_rho_all43"] = ce["paper_unc"]["global_"]["spearman"]
    H["pitfall_definition_ensemble_global_rho_matched"] = {k: ce[k]["global_"]["spearman"] for k in ("valid_only_unc", "exact17_matched", "exact25_matched")}
    json.dump(H, open(os.path.join(OUT, "headline_numbers.json"), "w"), indent=1, default=float)

    # ---- number -> source -> definition table --------------------------------------
    f3 = lambda x: f"{x:.3f}"
    q, qu = H["qc_augmenter_root_relative"], H["qc_augmenter_uhlrich"]
    b = q["boot_rankavg_existing_plus_unc_minus_existing"]["rho_within_trial"]
    bu = qu["boot_rankavg_existing_plus_unc_minus_existing"]["rho_within_trial"]
    sc = H["selfcheck_boot_unc_minus_ik"]["rho_within_trial"]
    FS = (f"F = {H['frame_set_F']['n_frames_F']} frames ({H['frame_set_F']['n_trials']} trials, "
          f"{H['frame_set_F']['n_subjects']} subjects), {CFG}, inside every IK window, all baselines finite")
    rows = [
        ("Ensemble own-error ρ within trial", f3(H["own_rho_within_trial_ensemble"]), "F; 17 landmarks; root-relative; target = ensemble error"),
        ("MC own-error ρ within trial (6 seeds)", f"{H['own_rho_within_trial_mc_seeds']['mean']:.3f} ± {H['own_rho_within_trial_mc_seeds']['sd']:.3f}", "F; 17; root-relative; target = each seed's error"),
        ("(secondary) global ρ ensemble / MC", f"{H['own_rho_global_ensemble']:.3f} / {H['own_rho_global_mc_seeds']['mean']:.3f} ± {H['own_rho_global_mc_seeds']['sd']:.3f}", "F; 17; root-relative"),
        ("Training domain: within-dataset ρ ensemble", f3(H["train_domain_within_dataset_rho_ensemble"]), "test split, 13 datasets of Falisse et al. (2025); 17 landmarks (error and uncertainty matched); pooled within-dataset percentiles"),
        ("Training domain: within-dataset ρ MC (6 seeds)", f"{H['train_domain_within_dataset_rho_mc_seeds']['mean']:.3f} ± {H['train_domain_within_dataset_rho_mc_seeds']['sd']:.3f}", "same"),
        ("Training domain: within-clip ρ ensemble / MC", f"{H['train_domain_within_clip_rho_ensemble']:.3f} / {H['train_domain_within_clip_rho_mc_seeds']['mean']:.3f} ± {H['train_domain_within_clip_rho_mc_seeds']['sd']:.3f}", "same; mean over 60-frame clips"),
        ("Self-check: ensemble unc ρ within trial", f3(H["own_rho_within_trial_ensemble"]), "F; target = ensemble error (same number as row 1)"),
        ("Self-check: IK residual of ensemble markers ρ within trial", f3(H["selfcheck_rho_within_trial_ik_on_ensemble_markers"]), "F; OpenSim IK, released scaled models + setup, RMS over 43 tasks; target = ensemble error"),
        ("Self-check Δρ (unc − IK), 95% CI", f"{sc['median']:+.3f} [{sc['ci_95'][0]:+.3f}, {sc['ci_95'][1]:+.3f}]", "F; subject-cluster bootstrap, 300 resamples"),
        ("QC: ensemble unc ρ within trial vs released IK residual", f"{q['rho_within_trial_ensemble_unc']:.3f} vs {q['rho_within_trial_released_ik_rms']:.3f}", "F; target = augmenter error, 17, ROOT-RELATIVE"),
        ("QC: same, Uhlrich protocol", f"{qu['rho_within_trial_ensemble_unc']:.3f} vs {qu['rho_within_trial_released_ik_rms']:.3f}", "F; target = augmenter error after per-trial time-lag + offset alignment"),
        ("QC: Δρ within trial, rank avg (existing checks + unc) − existing, 95% CI", f"{b['median']:+.3f} [{b['ci_95'][0]:+.3f}, {b['ci_95'][1]:+.3f}]", "F; existing = IK RMS/max, acc, jerk mean/max, bone mean/max, HRNet-vs-OpenPose; root-relative"),
        ("QC: same Δρ, Uhlrich protocol", f"{bu['median']:+.3f} [{bu['ci_95'][0]:+.3f}, {bu['ci_95'][1]:+.3f}]", "F; Uhlrich protocol"),
        ("QC: augmenter error all → 50% most confident (mm)", f"{q['augmenter_error_mm_all']:.1f} → {q['augmenter_error_mm_at50_by_ensemble_unc']:.1f}", "F; 17; ROOT-RELATIVE; ranked by ensemble uncertainty"),
        ("QC: same, Uhlrich protocol (mm)", f"{qu['augmenter_error_mm_all']:.1f} → {qu['augmenter_error_mm_at50_by_ensemble_unc']:.1f}", "F; Uhlrich protocol"),
        ("Ceiling: max within-trial ρ of any signal", "; ".join(f"{t}: {k} {v:.3f}" for t, (k, v) in H["max_within_trial_rho_any_signal"].items()), "F; all single signals incl. uncertainty, IK, baselines, near-oracle"),
        ("Calibration: ensemble 95% interval coverage, raw / scale-only LOSO (nominal 0.95)", f"{H['calibration_ensemble_F']['raw']['coverage@95']:.3f} / {H['calibration_ensemble_F']['scale_only_loso']['coverage@95']:.3f} (diagnostic, with per-subject bias removed: {H['calibration_ensemble_F']['recalibrated']['coverage@95']:.3f})", "F; per-coordinate Gaussian N(mu, var), 17 landmarks x 3 axes, root-relative; scale-only = one global variance scale fitted leave-one-subject-out (deployable); diagnostic variant needs the participant's reference data"),
        ("Calibration: ensemble ECE raw", f"{H['calibration_ensemble_F']['raw']['ece']:.3f}", "F; PIT-based ECE (Pierzchlewicz et al. 2022)"),
        ("Pitfall 3: same recipe, six seeds: training-domain global ρ (min–max)", f"{H['pitfall_six_seeds_global_rho']['min']:.3f}–{H['pitfall_six_seeds_global_rho']['max']:.3f} (mean {H['pitfall_six_seeds_global_rho']['mean']:.3f} ± {H['pitfall_six_seeds_global_rho']['sd']:.3f})", "test split; MC dropout, canonical recipe, seeds 42–47; original score definition (all 43 outputs)"),
        ("Pitfall 3: same recipe, six seeds: OpenCap own-error ρ within trial", f"{H['own_rho_within_trial_mc_seeds']['mean']:.3f} ± {H['own_rho_within_trial_mc_seeds']['sd']:.3f} (range {min(H['own_rho_within_trial_mc_seeds']['per_seed']):.3f}–{max(H['own_rho_within_trial_mc_seeds']['per_seed']):.3f})", "F; 17; root-relative"),
        ("Pitfall: ensemble global ρ, all-43 vs matched definitions", f"{H['pitfall_definition_ensemble_global_rho_all43']:.3f} → " + f"{min(H['pitfall_definition_ensemble_global_rho_matched'].values()):.3f}–{max(H['pitfall_definition_ensemble_global_rho_matched'].values()):.3f}", "test split; canonical ensemble; matched = valid-only, 17-landmark, 25-landmark"),
    ]
    T = ["# Abstract / highlights numbers: value, source, definition\n", FS + ".\n",
         "Source for every row: outputs/headline_numbers/headline_numbers.json, produced by opencap_eval/headline_numbers.py "
         "(inputs: outputs/opencap_seeds/*HRNet__2-cameras.npz, OpenCap TRC/IK files, outputs/opencap_ik_model/ik/, "
         "outputs/revision2_composition_final/composition.json).\n",
         "| # | quantity | value | definition (frame set, landmarks, protocol) |", "|---|---|---|---|"]
    T += [f"| {i + 1} | {a} | {v} | {d} |" for i, (a, v, d) in enumerate(rows)]
    open(os.path.join(OUT, "headline_numbers.md"), "w").write("\n".join(T) + "\n")
    print("\n".join(T))


if __name__ == "__main__":
    main()
