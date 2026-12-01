# Abstract / highlights numbers: value, source, definition

F = 42043 frames (160 trials, 10 subjects), HRNet__2-cameras, inside every IK window, all baselines finite.

Source for every row: outputs/headline_numbers/headline_numbers.json, produced by opencap_eval/headline_numbers.py (inputs: outputs/opencap_seeds/*HRNet__2-cameras.npz, OpenCap TRC/IK files, outputs/opencap_ik_model/ik/, outputs/revision2_composition_final/composition.json).

| # | quantity | value | definition (frame set, landmarks, protocol) |
|---|---|---|---|
| 1 | Ensemble own-error ρ within trial | 0.348 | F; 17 landmarks; root-relative; target = ensemble error |
| 2 | MC own-error ρ within trial (6 seeds) | 0.174 ± 0.041 | F; 17; root-relative; target = each seed's error |
| 3 | (secondary) global ρ ensemble / MC | 0.635 / 0.498 ± 0.036 | F; 17; root-relative |
| 4 | Training domain: within-dataset ρ ensemble | 0.359 | test split, 13 datasets of Falisse et al. (2025); 17 landmarks (error and uncertainty matched); pooled within-dataset percentiles |
| 5 | Training domain: within-dataset ρ MC (6 seeds) | 0.507 ± 0.031 | same |
| 6 | Training domain: within-clip ρ ensemble / MC | 0.154 / 0.346 ± 0.034 | same; mean over 60-frame clips |
| 7 | Self-check: ensemble unc ρ within trial | 0.348 | F; target = ensemble error (same number as row 1) |
| 8 | Self-check: IK residual of ensemble markers ρ within trial | 0.139 | F; OpenSim IK, released scaled models + setup, RMS over 43 tasks; target = ensemble error |
| 9 | Self-check Δρ (unc − IK), 95% CI | +0.207 [+0.113, +0.286] | F; subject-cluster bootstrap, 300 resamples |
| 10 | QC: ensemble unc ρ within trial vs released IK residual | 0.200 vs 0.162 | F; target = augmenter error, 17, ROOT-RELATIVE |
| 11 | QC: same, Uhlrich protocol | 0.019 vs 0.114 | F; target = augmenter error after per-trial time-lag + offset alignment |
| 12 | QC: Δρ within trial, rank avg (existing checks + unc) − existing, 95% CI | +0.036 [+0.018, +0.055] | F; existing = IK RMS/max, acc, jerk mean/max, bone mean/max, HRNet-vs-OpenPose; root-relative |
| 13 | QC: same Δρ, Uhlrich protocol | +0.002 [-0.016, +0.022] | F; Uhlrich protocol |
| 14 | QC: augmenter error all → 50% most confident (mm) | 41.7 → 35.0 | F; 17; ROOT-RELATIVE; ranked by ensemble uncertainty |
| 15 | QC: same, Uhlrich protocol (mm) | 30.5 → 28.8 | F; Uhlrich protocol |
| 16 | Ceiling: max within-trial ρ of any signal | own_error_ensemble: unc_en 0.348; qc_augmenter_root_relative: unc_en 0.200; qc_augmenter_uhlrich: model_aug_disagreement 0.221 | F; all single signals incl. uncertainty, IK, baselines, near-oracle |
| 17 | Calibration: ensemble 95% interval coverage, raw / scale-only LOSO (nominal 0.95) | 0.366 / 0.946 (diagnostic, with per-subject bias removed: 0.947) | F; per-coordinate Gaussian N(mu, var), 17 landmarks x 3 axes, root-relative; scale-only = one global variance scale fitted leave-one-subject-out (deployable); diagnostic variant needs the participant's reference data |
| 18 | Calibration: ensemble ECE raw | 0.183 | F; PIT-based ECE (Pierzchlewicz et al. 2022) |
| 19 | Pitfall 3: same recipe, six seeds: training-domain global ρ (min–max) | 0.531–0.646 (mean 0.579 ± 0.041) | test split; MC dropout, canonical recipe, seeds 42–47; original score definition (all 43 outputs) |
| 20 | Pitfall 3: same recipe, six seeds: OpenCap own-error ρ within trial | 0.174 ± 0.041 (range 0.120–0.235) | F; 17; root-relative |
| 21 | Pitfall: ensemble global ρ, all-43 vs matched definitions | 0.171 → 0.588–0.805 | test split; canonical ensemble; matched = valid-only, 17-landmark, 25-landmark |
