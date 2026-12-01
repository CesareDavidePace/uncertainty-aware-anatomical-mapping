# QC baselines vs model uncertainty, OpenCap (9 configurations)

Primary HRNet__2-cameras: 47822 frames, 47789 with every non-IK score, 42043 inside the IK window. Missing per score: {'unc_en': 0, 'modaug_en': 0, 'ik_rms': 5753, 'ik_max': 5753, 'acc_mean': 0, 'jerk_mean': 0, 'jerk_max': 0, 'bone_mean': 0, 'bone_max': 0, 'det_disagree': 10, 'cam_disagree': 23}.
Targets on the 17 lower-body + trunk landmarks. QC = augmenter error (Phase-1 protocol); QC-Uhlrich = augmenter error after Uhlrich alignment; own = the model's own error (ensemble or MC).
Higher ρ / AUROC / AP better, lower nAUSE / risk better. LOSO = leave-one-subject-out (p90 threshold and feature scaling from the training subjects only).

## HRNet__2-cameras, IK subset (all methods)

| method | QC ρ within-trial | QC ρ | QC nAUSE | QC risk@25 | QC risk@50 | QC risk@75 | QC AUROC p90 | QC AP p90 | QC-Uhlrich ρ within-trial | QC-Uhlrich ρ | own ρ within-trial | own ρ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ik_rms | 0.162 | 0.526 | 0.468 | 33.9 | 34.9 | 37.4 | 0.844 | 0.428 | 0.114 | 0.337 | 0.223 | 0.546 |
| ik_max | 0.135 | 0.522 | 0.477 | 33.8 | 34.8 | 37.3 | 0.838 | 0.313 | 0.149 | 0.376 | 0.194 | 0.561 |
| acc_mean | 0.020 | 0.169 | 0.793 | 38.3 | 40.1 | 41.2 | 0.519 | 0.113 | 0.207 | 0.310 | 0.093 | 0.206 |
| jerk_mean | 0.050 | 0.199 | 0.782 | 38.3 | 39.6 | 40.6 | 0.567 | 0.132 | 0.151 | 0.186 | 0.158 | 0.252 |
| jerk_max | 0.059 | 0.181 | 0.795 | 38.4 | 39.6 | 40.6 | 0.574 | 0.134 | 0.067 | 0.205 | 0.136 | 0.223 |
| bone_mean | 0.133 | 0.108 | 0.938 | 41.0 | 40.8 | 40.8 | 0.488 | 0.122 | 0.030 | 0.140 | 0.172 | 0.078 |
| bone_max | 0.081 | 0.095 | 0.889 | 39.4 | 40.8 | 41.1 | 0.510 | 0.111 | 0.051 | 0.125 | 0.155 | 0.071 |
| det_disagree | 0.046 | 0.213 | 0.708 | 36.4 | 39.2 | 41.0 | 0.577 | 0.121 | 0.142 | 0.316 | 0.030 | 0.165 |
| model–augmenter disagreement [ens] | 0.171 | 0.468 | 0.459 | 32.8 | 36.0 | 38.5 | 0.776 | 0.252 | 0.221 | 0.483 | 0.189 | 0.560 |
| model–augmenter disagreement [MC] | 0.175 ± 0.029 | 0.489 ± 0.036 | 0.438 ± 0.030 | 32.2 ± 0.4 | 35.7 ± 0.5 | 38.5 ± 0.3 | 0.786 ± 0.020 | 0.266 ± 0.019 | 0.217 ± 0.038 | 0.478 ± 0.025 | 0.246 ± 0.045 | 0.615 ± 0.026 |
| **uncertainty (ensemble)** | 0.200 | 0.550 | 0.383 | 31.6 | 35.0 | 37.9 | 0.842 | 0.351 | 0.019 | 0.375 | 0.348 | 0.635 |
| **uncertainty (MC, 6 seeds)** | 0.168 ± 0.007 | 0.446 ± 0.007 | 0.446 ± 0.005 | 32.1 ± 0.1 | 35.9 ± 0.1 | 39.6 ± 0.1 | 0.738 ± 0.006 | 0.188 ± 0.004 | 0.197 ± 0.010 | 0.357 ± 0.003 | 0.174 ± 0.041 | 0.498 ± 0.036 |
| rankavg(baselines) [ens] | 0.207 | 0.473 | 0.439 | 32.7 | 36.0 | 38.9 | 0.727 | 0.235 | 0.203 | 0.472 | 0.274 | 0.515 |
| rankavg(baselines) [MC] | 0.209 ± 0.007 | 0.475 ± 0.008 | 0.437 ± 0.007 | 32.7 ± 0.1 | 35.9 ± 0.1 | 38.9 ± 0.0 | 0.728 ± 0.004 | 0.234 ± 0.002 | 0.198 ± 0.008 | 0.469 ± 0.006 | 0.285 ± 0.022 | 0.531 ± 0.021 |
| rankavg(baselines+unc) [ens] | 0.236 | 0.522 | 0.389 | 31.8 | 35.2 | 38.6 | 0.765 | 0.258 | 0.197 | 0.489 | 0.328 | 0.577 |
| rankavg(baselines+unc) [MC] | 0.241 ± 0.006 | 0.514 ± 0.007 | 0.399 ± 0.007 | 31.8 ± 0.1 | 35.4 ± 0.1 | 38.7 ± 0.0 | 0.752 ± 0.004 | 0.245 ± 0.003 | 0.235 ± 0.007 | 0.493 ± 0.005 | 0.310 ± 0.025 | 0.576 ± 0.022 |
| rankavg(best baseline, unc) [ens] | 0.226 | 0.546 | 0.375 | 31.1 | 35.5 | 38.0 | 0.832 | 0.353 | 0.142 | 0.461 | 0.324 | 0.642 |
| rankavg(best baseline, unc) [MC] | 0.210 ± 0.026 | 0.523 ± 0.020 | 0.411 ± 0.016 | 31.9 ± 0.6 | 35.3 ± 0.4 | 38.2 ± 0.4 | 0.802 ± 0.023 | 0.285 ± 0.055 | 0.218 ± 0.042 | 0.438 ± 0.038 | 0.255 ± 0.073 | 0.604 ± 0.034 |
| rankavg(existing controls) [ens] | 0.172 | 0.415 | 0.504 | 33.9 | 36.8 | 39.3 | 0.689 | 0.208 | 0.155 | 0.411 | 0.230 | 0.440 |
| rankavg(existing controls) [MC] | 0.172 ± 0.000 | 0.415 ± 0.000 | 0.504 ± 0.000 | 33.9 ± 0.0 | 36.8 ± 0.0 | 39.3 ± 0.0 | 0.689 ± 0.000 | 0.208 ± 0.000 | 0.155 ± 0.000 | 0.411 ± 0.000 | 0.235 ± 0.018 | 0.447 ± 0.020 |
| rankavg(existing controls+unc) [ens] | 0.209 | 0.483 | 0.429 | 32.6 | 35.8 | 38.8 | 0.739 | 0.234 | 0.156 | 0.444 | 0.293 | 0.524 |
| rankavg(existing controls+unc) [MC] | 0.213 ± 0.001 | 0.471 ± 0.002 | 0.441 ± 0.002 | 32.7 ± 0.0 | 36.0 ± 0.0 | 38.9 ± 0.0 | 0.723 ± 0.001 | 0.222 ± 0.001 | 0.201 ± 0.002 | 0.450 ± 0.001 | 0.267 ± 0.022 | 0.513 ± 0.022 |
| logit LOSO (existing controls) [ens] | 0.149 | 0.561 | 0.421 | 32.8 | 34.6 | 37.2 | 0.846 | 0.305 | 0.124 | 0.386 | 0.202 | 0.584 |
| logit LOSO (existing controls) [MC] | 0.149 ± 0.000 | 0.561 ± 0.000 | 0.421 ± 0.000 | 32.8 ± 0.0 | 34.6 ± 0.0 | 37.2 ± 0.0 | 0.846 ± 0.000 | 0.305 ± 0.000 | 0.124 ± 0.000 | 0.386 ± 0.000 | 0.223 ± 0.024 | 0.617 ± 0.026 |
| logit LOSO (existing controls+unc) [ens] | 0.180 | 0.561 | 0.420 | 32.7 | 34.5 | 37.3 | 0.842 | 0.294 | 0.120 | 0.385 | 0.246 | 0.596 |
| logit LOSO (existing controls+unc) [MC] | 0.150 ± 0.000 | 0.562 ± 0.000 | 0.421 ± 0.000 | 32.8 ± 0.0 | 34.6 ± 0.0 | 37.2 ± 0.0 | 0.846 ± 0.000 | 0.305 ± 0.000 | 0.125 ± 0.000 | 0.387 ± 0.000 | 0.225 ± 0.024 | 0.618 ± 0.026 |
| logit LOSO (baselines) [ens] | 0.166 | 0.562 | 0.416 | 32.3 | 34.6 | 37.4 | 0.836 | 0.292 | 0.151 | 0.418 | 0.242 | 0.611 |
| logit LOSO (baselines) [MC] | 0.170 ± 0.011 | 0.564 ± 0.009 | 0.414 ± 0.007 | 32.3 ± 0.1 | 34.6 ± 0.1 | 37.4 ± 0.1 | 0.837 ± 0.006 | 0.293 ± 0.010 | 0.145 ± 0.009 | 0.417 ± 0.011 | 0.273 ± 0.033 | 0.648 ± 0.024 |
| logit LOSO (baselines+unc) [ens] | 0.187 | 0.561 | 0.417 | 32.3 | 34.6 | 37.5 | 0.834 | 0.285 | 0.138 | 0.405 | 0.256 | 0.607 |
| logit LOSO (baselines+unc) [MC] | 0.169 ± 0.012 | 0.563 ± 0.010 | 0.414 ± 0.008 | 32.2 ± 0.1 | 34.6 ± 0.1 | 37.4 ± 0.1 | 0.836 ± 0.006 | 0.293 ± 0.012 | 0.141 ± 0.011 | 0.418 ± 0.013 | 0.272 ± 0.034 | 0.648 ± 0.024 |
| cam_disagree (NEAR-ORACLE) | 0.068 | 0.051 | 0.965 | 41.4 | 41.9 | 41.3 | 0.452 | 0.093 | 0.105 | 0.206 | 0.108 | 0.051 |

Subject-cluster bootstrap (300), Δ = first − second on the QC target (ρ within-trial and AP: >0 favours the first; nAUSE and risk@50: <0 favours the first):
- [en] boot_unc_minus_best (best baseline: modaug): rho_within_trial +0.019 [-0.121, +0.197]; nause -0.074 [-0.140, +0.003]; risk@50 -1.067 [-2.406, +0.118]; ap_p90 +0.084 [+0.006, +0.223]
- [en] boot_unc_minus_ik_rms (best baseline: modaug): rho_within_trial +0.039 [-0.036, +0.132]; nause -0.092 [-0.167, -0.017]; risk@50 -0.153 [-0.938, +0.583]; ap_p90 -0.061 [-0.351, +0.101]
- [en] boot_rankavg_xu_minus_x (best baseline: modaug): rho_within_trial +0.036 [+0.018, +0.055]; nause -0.080 [-0.123, -0.035]; risk@50 -1.007 [-1.733, -0.350]; ap_p90 +0.025 [+0.005, +0.056]
- [en] boot_logit_xu_minus_x (best baseline: modaug): rho_within_trial +0.032 [+0.014, +0.050]; nause -0.001 [-0.014, +0.013]; risk@50 -0.061 [-0.356, +0.083]; ap_p90 -0.009 [-0.076, +0.030]
- [en] boot_rankavg_bu_minus_b (best baseline: modaug): rho_within_trial +0.028 [+0.012, +0.046]; nause -0.053 [-0.086, -0.020]; risk@50 -0.740 [-1.347, -0.226]; ap_p90 +0.022 [+0.002, +0.050]
- [en] boot_logit_bu_minus_b (best baseline: modaug): rho_within_trial +0.021 [+0.001, +0.046]; nause +0.001 [-0.009, +0.010]; risk@50 -0.040 [-0.202, +0.043]; ap_p90 -0.007 [-0.033, +0.020]
- [mc] boot_unc_minus_best (best baseline: ik_rms, modaug): rho_within_trial -0.016 ± 0.030 (CI excl. 0 favourably: 0/6); nause -0.001 ± 0.034 (CI excl. 0 favourably: 0/6); risk@50 +0.361 ± 0.510 (CI excl. 0 favourably: 0/6); ap_p90 -0.125 ± 0.082 (CI excl. 0 favourably: 0/6)
- [mc] boot_unc_minus_ik_rms (best baseline: ik_rms, modaug): rho_within_trial +0.008 ± 0.007 (CI excl. 0 favourably: 0/6); nause -0.032 ± 0.005 (CI excl. 0 favourably: 0/6); risk@50 +0.769 ± 0.098 (CI excl. 0 favourably: 0/6); ap_p90 -0.231 ± 0.004 (CI excl. 0 favourably: 0/6)
- [mc] boot_rankavg_xu_minus_x (best baseline: ik_rms, modaug): rho_within_trial +0.041 ± 0.001 (CI excl. 0 favourably: 6/6); nause -0.067 ± 0.001 (CI excl. 0 favourably: 6/6); risk@50 -0.845 ± 0.019 (CI excl. 0 favourably: 6/6); ap_p90 +0.014 ± 0.001 (CI excl. 0 favourably: 6/6)
- [mc] boot_logit_xu_minus_x (best baseline: ik_rms, modaug): rho_within_trial +0.000 ± 0.000 (CI excl. 0 favourably: 0/6); nause -0.000 ± 0.000 (CI excl. 0 favourably: 1/6); risk@50 -0.002 ± 0.001 (CI excl. 0 favourably: 0/6); ap_p90 -0.000 ± 0.000 (CI excl. 0 favourably: 0/6)
- [mc] boot_rankavg_bu_minus_b (best baseline: ik_rms, modaug): rho_within_trial +0.032 ± 0.002 (CI excl. 0 favourably: 6/6); nause -0.042 ± 0.002 (CI excl. 0 favourably: 6/6); risk@50 -0.602 ± 0.032 (CI excl. 0 favourably: 6/6); ap_p90 +0.011 ± 0.001 (CI excl. 0 favourably: 0/6)
- [mc] boot_logit_bu_minus_b (best baseline: ik_rms, modaug): rho_within_trial -0.001 ± 0.002 (CI excl. 0 favourably: 0/6); nause -0.000 ± 0.001 (CI excl. 0 favourably: 0/6); risk@50 +0.018 ± 0.009 (CI excl. 0 favourably: 0/6); ap_p90 -0.000 ± 0.002 (CI excl. 0 favourably: 0/6)

## HRNet__2-cameras, All frames (no IK baselines)

| method | QC ρ within-trial | QC ρ | QC nAUSE | QC risk@25 | QC risk@50 | QC risk@75 | QC AUROC p90 | QC AP p90 | QC-Uhlrich ρ within-trial | QC-Uhlrich ρ | own ρ within-trial | own ρ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| acc_mean | 0.024 | 0.129 | 0.828 | 38.5 | 40.3 | 41.4 | 0.503 | 0.107 | 0.174 | 0.318 | 0.143 | 0.195 |
| jerk_mean | 0.064 | 0.162 | 0.814 | 38.4 | 39.8 | 40.8 | 0.544 | 0.119 | 0.159 | 0.217 | 0.197 | 0.238 |
| jerk_max | 0.076 | 0.149 | 0.824 | 38.7 | 39.8 | 40.8 | 0.554 | 0.123 | 0.121 | 0.227 | 0.181 | 0.214 |
| bone_mean | 0.066 | 0.097 | 0.949 | 40.9 | 40.6 | 40.7 | 0.483 | 0.111 | 0.072 | 0.168 | 0.148 | 0.091 |
| bone_max | 0.029 | 0.084 | 0.902 | 39.5 | 40.7 | 41.0 | 0.503 | 0.107 | 0.049 | 0.148 | 0.139 | 0.085 |
| det_disagree | 0.093 | 0.214 | 0.723 | 36.6 | 39.3 | 40.8 | 0.561 | 0.117 | 0.115 | 0.320 | 0.025 | 0.155 |
| model–augmenter disagreement [ens] | 0.188 | 0.429 | 0.508 | 33.8 | 36.4 | 38.4 | 0.778 | 0.259 | 0.196 | 0.448 | 0.251 | 0.544 |
| model–augmenter disagreement [MC] | 0.192 ± 0.021 | 0.448 ± 0.031 | 0.487 ± 0.029 | 33.3 ± 0.4 | 36.1 ± 0.4 | 38.4 ± 0.3 | 0.788 ± 0.020 | 0.273 ± 0.019 | 0.203 ± 0.035 | 0.443 ± 0.021 | 0.307 ± 0.038 | 0.597 ± 0.026 |
| **uncertainty (ensemble)** | 0.150 | 0.487 | 0.472 | 32.9 | 35.5 | 38.0 | 0.835 | 0.355 | 0.089 | 0.332 | 0.329 | 0.601 |
| **uncertainty (MC, 6 seeds)** | 0.150 ± 0.005 | 0.391 ± 0.006 | 0.528 ± 0.004 | 33.4 ± 0.1 | 36.3 ± 0.1 | 39.4 ± 0.1 | 0.734 ± 0.007 | 0.188 ± 0.004 | 0.230 ± 0.007 | 0.315 ± 0.004 | 0.190 ± 0.044 | 0.469 ± 0.038 |
| rankavg(baselines) [ens] | 0.146 | 0.270 | 0.667 | 36.3 | 38.6 | 40.2 | 0.588 | 0.148 | 0.191 | 0.394 | 0.254 | 0.322 |
| rankavg(baselines) [MC] | 0.147 ± 0.004 | 0.273 ± 0.007 | 0.662 ± 0.010 | 36.3 ± 0.2 | 38.6 ± 0.1 | 40.1 ± 0.0 | 0.590 ± 0.005 | 0.149 ± 0.002 | 0.190 ± 0.008 | 0.393 ± 0.005 | 0.265 ± 0.018 | 0.324 ± 0.021 |
| rankavg(baselines+unc) [ens] | 0.183 | 0.350 | 0.554 | 34.5 | 37.6 | 39.7 | 0.652 | 0.176 | 0.203 | 0.436 | 0.314 | 0.424 |
| rankavg(baselines+unc) [MC] | 0.185 ± 0.003 | 0.338 ± 0.007 | 0.570 ± 0.009 | 34.6 ± 0.2 | 37.8 ± 0.1 | 39.9 ± 0.0 | 0.635 ± 0.005 | 0.165 ± 0.003 | 0.241 ± 0.008 | 0.437 ± 0.004 | 0.300 ± 0.022 | 0.404 ± 0.019 |
| rankavg(best baseline, unc) [ens] | 0.203 | 0.494 | 0.449 | 32.4 | 35.8 | 38.0 | 0.830 | 0.354 | 0.170 | 0.420 | 0.333 | 0.619 |
| rankavg(best baseline, unc) [MC] | 0.207 ± 0.009 | 0.465 ± 0.017 | 0.474 ± 0.018 | 32.8 ± 0.2 | 35.9 ± 0.3 | 38.3 ± 0.2 | 0.793 ± 0.012 | 0.256 ± 0.011 | 0.251 ± 0.023 | 0.421 ± 0.010 | 0.297 ± 0.048 | 0.591 ± 0.030 |
| rankavg(existing controls) [ens] | 0.097 | 0.191 | 0.797 | 38.5 | 39.5 | 40.5 | 0.530 | 0.122 | 0.148 | 0.320 | 0.201 | 0.219 |
| rankavg(existing controls) [MC] | 0.097 ± 0.000 | 0.191 ± 0.000 | 0.797 ± 0.000 | 38.5 ± 0.0 | 39.5 ± 0.0 | 40.5 ± 0.0 | 0.530 ± 0.000 | 0.122 ± 0.000 | 0.148 ± 0.000 | 0.320 ± 0.000 | 0.202 ± 0.016 | 0.209 ± 0.021 |
| rankavg(existing controls+unc) [ens] | 0.140 | 0.285 | 0.645 | 36.2 | 38.4 | 40.0 | 0.603 | 0.152 | 0.164 | 0.374 | 0.271 | 0.339 |
| rankavg(existing controls+unc) [MC] | 0.144 ± 0.001 | 0.267 ± 0.002 | 0.669 ± 0.003 | 36.4 ± 0.0 | 38.7 ± 0.0 | 40.2 ± 0.0 | 0.582 ± 0.002 | 0.141 ± 0.001 | 0.202 ± 0.001 | 0.374 ± 0.001 | 0.246 ± 0.020 | 0.304 ± 0.019 |
| logit LOSO (existing controls) [ens] | 0.088 | 0.040 | 0.982 | 41.2 | 41.2 | 41.1 | 0.495 | 0.113 | 0.031 | -0.036 | 0.067 | 0.037 |
| logit LOSO (existing controls) [MC] | 0.088 ± 0.000 | 0.040 ± 0.000 | 0.982 ± 0.000 | 41.2 ± 0.0 | 41.2 ± 0.0 | 41.1 ± 0.0 | 0.495 ± 0.000 | 0.113 ± 0.000 | 0.031 ± 0.000 | -0.036 ± 0.000 | 0.067 ± 0.013 | 0.044 ± 0.011 |
| logit LOSO (existing controls+unc) [ens] | 0.208 | 0.466 | 0.509 | 34.1 | 35.3 | 38.0 | 0.819 | 0.305 | 0.105 | 0.280 | 0.359 | 0.557 |
| logit LOSO (existing controls+unc) [MC] | 0.111 ± 0.003 | 0.127 ± 0.010 | 0.883 ± 0.012 | 39.7 ± 0.2 | 40.2 ± 0.1 | 40.6 ± 0.1 | 0.547 ± 0.006 | 0.129 ± 0.002 | 0.082 ± 0.005 | 0.049 ± 0.010 | 0.122 ± 0.017 | 0.158 ± 0.021 |
| logit LOSO (baselines) [ens] | 0.202 | 0.399 | 0.554 | 34.5 | 36.4 | 38.6 | 0.752 | 0.211 | 0.173 | 0.354 | 0.264 | 0.512 |
| logit LOSO (baselines) [MC] | 0.206 ± 0.020 | 0.421 ± 0.032 | 0.531 ± 0.034 | 34.0 ± 0.5 | 36.1 ± 0.4 | 38.6 ± 0.3 | 0.763 ± 0.021 | 0.220 ± 0.015 | 0.177 ± 0.033 | 0.357 ± 0.021 | 0.311 ± 0.033 | 0.569 ± 0.029 |
| logit LOSO (baselines+unc) [ens] | 0.238 | 0.474 | 0.484 | 33.5 | 35.5 | 38.1 | 0.808 | 0.290 | 0.161 | 0.362 | 0.361 | 0.592 |
| logit LOSO (baselines+unc) [MC] | 0.204 ± 0.021 | 0.417 ± 0.033 | 0.536 ± 0.034 | 34.1 ± 0.5 | 36.2 ± 0.4 | 38.6 ± 0.3 | 0.762 ± 0.022 | 0.221 ± 0.017 | 0.168 ± 0.034 | 0.353 ± 0.022 | 0.303 ± 0.032 | 0.563 ± 0.028 |
| cam_disagree (NEAR-ORACLE) | 0.069 | 0.022 | 0.986 | 41.4 | 41.8 | 41.1 | 0.475 | 0.097 | 0.078 | 0.160 | 0.155 | 0.047 |

Subject-cluster bootstrap (300), Δ = first − second on the QC target (ρ within-trial and AP: >0 favours the first; nAUSE and risk@50: <0 favours the first):
- [en] boot_unc_minus_best (best baseline: modaug): rho_within_trial -0.043 [-0.130, +0.072]; nause -0.034 [-0.114, +0.057]; risk@50 -0.848 [-2.066, +0.357]; ap_p90 +0.081 [+0.008, +0.190]
- [en] boot_rankavg_xu_minus_x (best baseline: modaug): rho_within_trial +0.044 [+0.020, +0.060]; nause -0.152 [-0.211, -0.078]; risk@50 -1.131 [-2.025, -0.290]; ap_p90 +0.028 [+0.009, +0.046]
- [en] boot_logit_xu_minus_x (best baseline: modaug): rho_within_trial +0.120 [+0.028, +0.202]; nause -0.463 [-0.618, -0.236]; risk@50 -5.619 [-8.870, -2.763]; ap_p90 +0.188 [+0.033, +0.389]
- [en] boot_rankavg_bu_minus_b (best baseline: modaug): rho_within_trial +0.038 [+0.017, +0.055]; nause -0.118 [-0.169, -0.048]; risk@50 -0.994 [-1.841, -0.286]; ap_p90 +0.028 [+0.009, +0.044]
- [en] boot_logit_bu_minus_b (best baseline: modaug): rho_within_trial +0.033 [-0.012, +0.103]; nause -0.072 [-0.106, -0.033]; risk@50 -0.878 [-1.472, -0.305]; ap_p90 +0.077 [+0.011, +0.173]
- [mc] boot_unc_minus_best (best baseline: modaug): rho_within_trial -0.042 ± 0.025 (CI excl. 0 favourably: 0/6); nause +0.042 ± 0.025 (CI excl. 0 favourably: 0/6); risk@50 +0.176 ± 0.413 (CI excl. 0 favourably: 0/6); ap_p90 -0.079 ± 0.020 (CI excl. 0 favourably: 0/6)
- [mc] boot_rankavg_xu_minus_x (best baseline: modaug): rho_within_trial +0.047 ± 0.001 (CI excl. 0 favourably: 6/6); nause -0.131 ± 0.003 (CI excl. 0 favourably: 6/6); risk@50 -0.843 ± 0.027 (CI excl. 0 favourably: 6/6); ap_p90 +0.018 ± 0.001 (CI excl. 0 favourably: 6/6)
- [mc] boot_logit_xu_minus_x (best baseline: modaug): rho_within_trial +0.023 ± 0.003 (CI excl. 0 favourably: 6/6); nause -0.097 ± 0.012 (CI excl. 0 favourably: 6/6); risk@50 -1.007 ± 0.119 (CI excl. 0 favourably: 6/6); ap_p90 +0.015 ± 0.002 (CI excl. 0 favourably: 6/6)
- [mc] boot_rankavg_bu_minus_b (best baseline: modaug): rho_within_trial +0.039 ± 0.002 (CI excl. 0 favourably: 6/6); nause -0.101 ± 0.003 (CI excl. 0 favourably: 6/6); risk@50 -0.779 ± 0.031 (CI excl. 0 favourably: 6/6); ap_p90 +0.016 ± 0.001 (CI excl. 0 favourably: 6/6)
- [mc] boot_logit_bu_minus_b (best baseline: modaug): rho_within_trial -0.002 ± 0.001 (CI excl. 0 favourably: 0/6); nause +0.005 ± 0.002 (CI excl. 0 favourably: 0/6); risk@50 +0.049 ± 0.016 (CI excl. 0 favourably: 0/6); ap_p90 +0.001 ± 0.002 (CI excl. 0 favourably: 0/6)

## Range over the 9 configurations (IK subset, QC target)

| method | HRNet__2-cameras | HRNet__3-cameras | HRNet__5-cameras | OpenPose_default__2-cameras | OpenPose_default__3-cameras | OpenPose_default__5-cameras | OpenPose_highAccuracy__2-cameras | OpenPose_highAccuracy__3-cameras | OpenPose_highAccuracy__5-cameras |
|---|---|---|---|---|---|---|---|---|---|
| ik_rms | 0.162 / 0.526 | 0.203 / 0.488 | 0.123 / 0.408 | 0.228 / 0.554 | 0.294 / 0.541 | 0.185 / 0.445 | 0.247 / 0.594 | 0.280 / 0.527 | 0.249 / 0.464 |
| det_disagree | 0.046 / 0.213 | 0.139 / 0.221 | 0.133 / 0.206 | 0.132 / 0.243 | 0.173 / 0.263 | 0.193 / 0.198 | 0.040 / 0.170 | 0.069 / 0.157 | 0.139 / 0.173 |
| jerk_mean | 0.050 / 0.199 | 0.075 / 0.197 | 0.067 / 0.150 | 0.039 / 0.285 | 0.085 / 0.285 | 0.122 / 0.245 | 0.091 / 0.316 | 0.114 / 0.293 | 0.123 / 0.219 |
| bone_mean | 0.133 / 0.108 | 0.114 / 0.097 | 0.025 / -0.003 | 0.113 / 0.135 | 0.123 / 0.142 | 0.042 / 0.064 | 0.112 / 0.062 | 0.091 / 0.041 | 0.094 / 0.009 |
| model–augmenter disagreement [ens] | 0.171 / 0.468 | 0.213 / 0.473 | 0.302 / 0.468 | 0.139 / 0.525 | 0.199 / 0.573 | 0.245 / 0.496 | 0.209 / 0.493 | 0.266 / 0.522 | 0.288 / 0.487 |
| uncertainty (ensemble) | 0.200 / 0.550 | 0.152 / 0.530 | 0.164 / 0.460 | 0.256 / 0.595 | 0.289 / 0.611 | 0.252 / 0.506 | 0.245 / 0.603 | 0.262 / 0.597 | 0.270 / 0.507 |
| uncertainty (MC, 6 seeds) | 0.168 / 0.446 | 0.094 / 0.428 | 0.101 / 0.385 | 0.202 / 0.470 | 0.169 / 0.476 | 0.152 / 0.401 | 0.184 / 0.469 | 0.131 / 0.467 | 0.143 / 0.403 |
| rankavg(baselines) [ens] | 0.207 / 0.473 | 0.252 / 0.452 | 0.183 / 0.384 | 0.220 / 0.547 | 0.282 / 0.540 | 0.275 / 0.470 | 0.271 / 0.520 | 0.290 / 0.482 | 0.276 / 0.426 |
| rankavg(baselines+unc) [ens] | 0.236 / 0.522 | 0.276 / 0.497 | 0.204 / 0.427 | 0.247 / 0.587 | 0.304 / 0.579 | 0.302 / 0.499 | 0.298 / 0.566 | 0.320 / 0.529 | 0.304 / 0.465 |
| rankavg(existing controls) [ens] | 0.172 / 0.415 | 0.208 / 0.395 | 0.114 / 0.321 | 0.218 / 0.498 | 0.276 / 0.486 | 0.239 / 0.420 | 0.242 / 0.474 | 0.253 / 0.428 | 0.230 / 0.371 |
| rankavg(existing controls+unc) [ens] | 0.209 / 0.483 | 0.241 / 0.458 | 0.143 / 0.381 | 0.245 / 0.553 | 0.303 / 0.541 | 0.274 / 0.465 | 0.276 / 0.538 | 0.289 / 0.494 | 0.267 / 0.429 |
| logit LOSO (existing controls) [ens] | 0.149 / 0.561 | 0.194 / 0.500 | 0.109 / 0.424 | 0.279 / 0.551 | 0.329 / 0.544 | 0.260 / 0.488 | 0.227 / 0.627 | 0.266 / 0.543 | 0.247 / 0.539 |
| logit LOSO (existing controls+unc) [ens] | 0.180 / 0.561 | 0.224 / 0.508 | 0.156 / 0.431 | 0.296 / 0.581 | 0.365 / 0.583 | 0.289 / 0.521 | 0.233 / 0.629 | 0.285 / 0.552 | 0.274 / 0.551 |
| logit LOSO (baselines) [ens] | 0.166 / 0.562 | 0.223 / 0.506 | 0.202 / 0.429 | 0.276 / 0.590 | 0.338 / 0.610 | 0.306 / 0.537 | 0.245 / 0.634 | 0.300 / 0.561 | 0.300 / 0.549 |
| logit LOSO (baselines+unc) [ens] | 0.187 / 0.561 | 0.232 / 0.506 | 0.198 / 0.431 | 0.295 / 0.593 | 0.361 / 0.611 | 0.317 / 0.537 | 0.246 / 0.633 | 0.303 / 0.562 | 0.302 / 0.554 |
| cam_disagree (NEAR-ORACLE) | 0.068 / 0.051 | 0.081 / 0.021 | 0.077 / 0.079 | 0.043 / 0.091 | 0.100 / 0.097 | 0.102 / 0.072 | 0.057 / -0.034 | 0.063 / -0.055 | 0.098 / -0.057 |

(cells: ρ within-trial / global ρ)

Δ ρ within-trial, ensemble uncertainty − best practical baseline, per configuration: HRNet__2-cameras: +0.019 [-0.121, +0.197]; HRNet__3-cameras: -0.065 [-0.229, +0.116]; HRNet__5-cameras: -0.141 [-0.306, +0.017]; OpenPose_default__2-cameras: +0.030 [-0.076, +0.125]; OpenPose_default__3-cameras: -0.009 [-0.079, +0.081]; OpenPose_default__5-cameras: +0.008 [-0.080, +0.091]; OpenPose_highAccuracy__2-cameras: -0.005 [-0.095, +0.087]; OpenPose_highAccuracy__3-cameras: -0.020 [-0.095, +0.076]; OpenPose_highAccuracy__5-cameras: -0.019 [-0.120, +0.072]
