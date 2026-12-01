# TASK 2 – composition analysis


## Uncertainty = paper_unc

| model | ρ global | ρ full | ρ body-only | nAUSE global / full / body-only | ρ within-dataset (pooled pct) | ρ within-dataset (w. mean) | ρ within-clip (mean) | ρ between-clip | ρ between-dataset | Risk@10/25/50/75/100 |
|---|---|---|---|---|---|---|---|---|---|---|
| lstm_mc | 0.754 | 0.600 | 0.582 | 0.190 / 0.323 / 0.342 | 0.596 | 0.596 | 0.424 | 0.846 | 0.830 | 12.96 / 13.63 / 15.58 / 17.24 / 21.19 |
| deep_ensemble | 0.046 | 0.686 | -0.041 | 0.639 / 0.273 / 1.19 | 0.355 | 0.355 | 0.095 | 0.011 | 0.610 | 16.28 / 16.36 / 18.29 / 18.02 / 19.58 |
| deep_ensemble_canon | 0.171 | 0.647 | -0.094 | 0.619 / 0.333 / 1.19 | 0.280 | 0.280 | 0.044 | 0.192 | 0.626 | 16.14 / 15.84 / 16.77 / 16.39 / 18.60 |
| lstm_mc_canon_s42 | 0.598 | 0.619 | 0.303 | 0.304 / 0.295 / 0.649 | 0.497 | 0.497 | 0.310 | 0.730 | 0.857 | 15.71 / 15.76 / 16.30 / 17.39 / 20.60 |
| lstm_mc_canon_s43 | 0.531 | 0.604 | 0.489 | 0.434 / 0.343 / 0.447 | 0.555 | 0.555 | 0.391 | 0.665 | 0.863 | 17.16 / 15.62 / 15.26 / 16.27 / 19.82 |
| lstm_mc_canon_s44 | 0.574 | 0.595 | 0.422 | 0.397 / 0.347 / 0.558 | 0.542 | 0.542 | 0.351 | 0.706 | 0.830 | 16.43 / 15.20 / 15.39 / 16.57 / 19.89 |
| lstm_mc_canon_s45 | 0.547 | 0.585 | 0.409 | 0.433 / 0.365 / 0.546 | 0.518 | 0.518 | 0.330 | 0.679 | 0.874 | 16.69 / 15.08 / 15.07 / 16.36 / 19.68 |
| lstm_mc_canon_s46 | 0.579 | 0.622 | 0.311 | 0.359 / 0.314 / 0.620 | 0.491 | 0.491 | 0.311 | 0.734 | 0.934 | 16.27 / 15.54 / 15.74 / 16.95 / 20.31 |
| lstm_mc_canon_s47 | 0.646 | 0.621 | 0.455 | 0.306 / 0.332 / 0.459 | 0.567 | 0.567 | 0.392 | 0.768 | 0.885 | 15.16 / 14.99 / 15.68 / 17.21 / 21.05 |

### lstm_mc – per dataset (paper_unc)

| dataset | body-only | n frames | MPJPE | mean unc | ρ | nAUSE | Risk@10 | share of 10% most confident |
|---|---|---|---|---|---|---|---|---|
| dataset0 | False | 30480 | 33.41 | 0.000133 | 0.146 | 0.429 | 29.88 | 0.000 (overall 0.025) |
| dataset1 | True | 82980 | 13.31 | 3.57e-05 | 0.449 | 0.503 | 12.06 | 0.111 (overall 0.068) |
| dataset10 | False | 457620 | 26.59 | 0.000102 | 0.694 | 0.228 | 18.39 | 0.113 (overall 0.375) |
| dataset11 | False | 59220 | 18.53 | 0.000101 | 0.383 | 0.508 | 16.11 | 0.000 (overall 0.049) |
| dataset23 | False | 9420 | 43.52 | 0.00032 | 0.561 | 0.293 | 29.27 | 0.000 (overall 0.008) |
| dataset24 | False | 24060 | 18.15 | 6.2e-05 | 0.521 | 0.416 | 15.12 | 0.008 (overall 0.020) |
| dataset25 | True | 302100 | 13.56 | 3.39e-05 | 0.592 | 0.362 | 11.97 | 0.758 (overall 0.248) |
| dataset26 | True | 6000 | 22.97 | 4.02e-05 | 0.316 | 0.733 | 22.19 | 0.008 (overall 0.005) |
| dataset27 | False | 112080 | 25.62 | 0.000123 | 0.801 | 0.169 | 15.31 | 0.002 (overall 0.092) |
| dataset5 | False | 115500 | 16.79 | 6.6e-05 | 0.412 | 0.492 | 15.26 | 0.000 (overall 0.095) |
| dataset7 | True | 4620 | 27.96 | 8.29e-05 | 0.355 | 0.589 | 25.53 | 0.000 (overall 0.004) |
| dataset8 | False | 3060 | 28.94 | 0.000118 | 0.689 | 0.187 | 19.81 | 0.000 (overall 0.003) |
| dataset9 | True | 12600 | 28.17 | 7.39e-05 | 0.405 | 0.619 | 26.44 | 0.000 (overall 0.010) |

10% most confident: error 12.96 mm (overall 21.19); body-only share 0.878 (overall 0.335); frames above global p90 error: 2 {'dataset9': 1, 'dataset0': 1}
Highest-error landmarks in the bin: RElbow 29.4 (43.2), LElbow 27.6 (37.5), RWrist 25.1 (40.2), LWrist 24.8 (38.9), RMElbow 23.4 (39.3), RMWrist 22.3 (37.5), LMElbow 21.3 (36.6), LThigh1 20.6 (23.6), LPSIS 19.3 (23.6), RPSIS 19.0 (23.7)
top_indexes_in_bin: [('119658', 46), ('117142', 46), ('117144', 46), ('157177', 45), ('115462', 45), ('157176', 45), ('157179', 45), ('157180', 45), ('157181', 45), ('119659', 45)]
Error by uncertainty decile (all / full / body-only, body-only share): D1 13.0/17.53/12.32 (0.88); D2 13.8/19.21/12.85 (0.85); D3 15.0/18.71/13.42 (0.71); D4 17.4/18.71/14.33 (0.29); D5 18.7/19.02/15.73 (0.10); D6 19.4/19.55/17.10 (0.08); D7 20.7/20.88/18.45 (0.09); D8 23.8/24.28/19.92 (0.12); D9 27.6/28.64/19.86 (0.12); D10 42.7/44.96/25.82 (0.12)

### deep_ensemble – per dataset (paper_unc)

| dataset | body-only | n frames | MPJPE | mean unc | ρ | nAUSE | Risk@10 | share of 10% most confident |
|---|---|---|---|---|---|---|---|---|
| dataset0 | False | 30480 | 29.91 | 0.000173 | 0.084 | 0.470 | 24.84 | 0.016 (overall 0.025) |
| dataset1 | True | 82980 | 13.74 | 7.27e-05 | -0.032 | 1.37 | 16.71 | 0.000 (overall 0.068) |
| dataset10 | False | 457620 | 24.12 | 5.35e-05 | 0.722 | 0.218 | 16.68 | 0.589 (overall 0.375) |
| dataset11 | False | 59220 | 17.04 | 2.9e-05 | 0.523 | 0.431 | 15.06 | 0.000 (overall 0.049) |
| dataset23 | False | 9420 | 37.31 | 0.000213 | 0.798 | 0.163 | 27.75 | 0.000 (overall 0.008) |
| dataset24 | False | 24060 | 16.66 | 1.93e-05 | 0.316 | 0.663 | 15.24 | 0.082 (overall 0.020) |
| dataset25 | True | 302100 | 13.51 | 7.02e-05 | -0.179 | 1.52 | 16.71 | 0.000 (overall 0.248) |
| dataset26 | True | 6000 | 20.80 | 7.38e-05 | 0.213 | 0.867 | 20.36 | 0.000 (overall 0.005) |
| dataset27 | False | 112080 | 23.04 | 5.14e-05 | 0.779 | 0.199 | 13.92 | 0.154 (overall 0.092) |
| dataset5 | False | 115500 | 14.94 | 1.74e-05 | 0.133 | 0.803 | 15.24 | 0.160 (overall 0.095) |
| dataset7 | True | 4620 | 24.87 | 0.000112 | 0.270 | 0.747 | 23.99 | 0.000 (overall 0.004) |
| dataset8 | False | 3060 | 24.89 | 5.04e-05 | 0.720 | 0.169 | 17.55 | 0.000 (overall 0.003) |
| dataset9 | True | 12600 | 25.91 | 9.73e-05 | 0.289 | 0.793 | 26.68 | 0.000 (overall 0.010) |

10% most confident: error 16.28 mm (overall 19.58); body-only share 0.000 (overall 0.335); frames above global p90 error: 321 {'dataset0': 187, 'dataset10': 78, 'dataset27': 56}
Highest-error landmarks in the bin: RElbow 31.8 (40.2), LElbow 26.3 (35.0), RWrist 25.7 (37.1), RMElbow 25.4 (37.3), LWrist 24.5 (36.1), LMElbow 23.6 (34.1), RMWrist 22.0 (33.2), LMWrist 20.8 (33.4), RThigh1 18.0 (21.0), LThigh1 17.7 (22.1)
top_indexes_in_bin: [('9429', 82), ('9384', 77), ('9387', 75), ('9395', 74), ('9394', 72), ('9386', 68), ('9400', 66), ('9388', 64), ('9401', 63), ('9385', 62)]
Error by uncertainty decile (all / full / body-only, body-only share): D1 16.3/16.28/– (0.00); D2 16.1/16.08/– (0.00); D3 17.9/17.87/– (0.00); D4 19.7/19.73/– (0.00); D5 21.5/21.50/21.19 (0.00); D6 20.9/25.00/16.02 (0.46); D7 15.6/27.89/13.50 (0.85); D8 14.6/29.27/13.14 (0.91); D9 15.6/29.94/13.41 (0.87); D10 37.7/43.85/19.43 (0.25)

### deep_ensemble_canon – per dataset (paper_unc)

| dataset | body-only | n frames | MPJPE | mean unc | ρ | nAUSE | Risk@10 | share of 10% most confident |
|---|---|---|---|---|---|---|---|---|
| dataset0 | False | 30480 | 29.03 | 0.000147 | 0.020 | 0.522 | 24.47 | 0.021 (overall 0.025) |
| dataset1 | True | 82980 | 13.36 | 7.38e-05 | 0.063 | 1.31 | 16.37 | 0.000 (overall 0.068) |
| dataset10 | False | 457620 | 23.15 | 4.88e-05 | 0.662 | 0.280 | 16.91 | 0.579 (overall 0.375) |
| dataset11 | False | 59220 | 16.88 | 2.3e-05 | 0.594 | 0.374 | 14.39 | 0.000 (overall 0.049) |
| dataset23 | False | 9420 | 34.74 | 0.000205 | 0.732 | 0.187 | 25.69 | 0.000 (overall 0.008) |
| dataset24 | False | 24060 | 15.76 | 1.76e-05 | 0.279 | 0.744 | 15.29 | 0.093 (overall 0.020) |
| dataset25 | True | 302100 | 12.63 | 3.59e-05 | -0.262 | 1.47 | 14.79 | 0.005 (overall 0.248) |
| dataset26 | True | 6000 | 18.74 | 4.81e-05 | -0.464 | 1.45 | 21.33 | 0.000 (overall 0.005) |
| dataset27 | False | 112080 | 21.98 | 4.83e-05 | 0.741 | 0.248 | 14.29 | 0.108 (overall 0.092) |
| dataset5 | False | 115500 | 13.54 | 1.71e-05 | -0.185 | 1.10 | 14.92 | 0.194 (overall 0.095) |
| dataset7 | True | 4620 | 21.35 | 8.35e-05 | 0.032 | 1.02 | 23.13 | 0.000 (overall 0.004) |
| dataset8 | False | 3060 | 22.76 | 4.4e-05 | 0.737 | 0.239 | 17.72 | 0.000 (overall 0.003) |
| dataset9 | True | 12600 | 21.14 | 5.36e-05 | 0.150 | 0.930 | 22.55 | 0.000 (overall 0.010) |

10% most confident: error 16.14 mm (overall 18.60); body-only share 0.005 (overall 0.335); frames above global p90 error: 726 {'dataset0': 347, 'dataset10': 238, 'dataset27': 136, 'dataset9': 5}
Highest-error landmarks in the bin: RElbow 29.4 (39.3), LElbow 25.0 (33.6), RMElbow 24.7 (36.1), RWrist 24.5 (35.1), LWrist 22.9 (34.7), LMElbow 22.0 (32.9), RMWrist 21.1 (31.8), LMWrist 19.9 (31.0), LThigh3 18.5 (21.0), RThigh3 18.4 (20.0)
top_indexes_in_bin: [('9384', 81), ('9394', 79), ('9386', 78), ('9387', 76), ('9400', 74), ('9385', 73), ('9430', 73), ('9395', 70), ('9429', 70), ('9389', 68)]
Error by uncertainty decile (all / full / body-only, body-only share): D1 16.1/16.14/15.94 (0.00); D2 15.5/15.54/15.04 (0.08); D3 16.3/16.43/15.09 (0.11); D4 17.5/17.93/14.95 (0.16); D5 18.5/20.10/13.85 (0.26); D6 16.1/21.73/12.64 (0.62); D7 15.1/22.71/12.36 (0.73); D8 16.2/23.54/12.65 (0.68); D9 21.6/26.46/13.85 (0.39); D10 33.2/41.92/14.39 (0.32)

### lstm_mc_canon_s42 – per dataset (paper_unc)

| dataset | body-only | n frames | MPJPE | mean unc | ρ | nAUSE | Risk@10 | share of 10% most confident |
|---|---|---|---|---|---|---|---|---|
| dataset0 | False | 30480 | 31.09 | 0.000128 | 0.244 | 0.320 | 24.34 | 0.032 (overall 0.025) |
| dataset1 | True | 82980 | 15.89 | 4.61e-05 | 0.182 | 0.813 | 15.10 | 0.060 (overall 0.068) |
| dataset10 | False | 457620 | 24.55 | 9.19e-05 | 0.711 | 0.211 | 16.20 | 0.375 (overall 0.375) |
| dataset11 | False | 59220 | 18.48 | 9.39e-05 | 0.338 | 0.553 | 16.01 | 0.000 (overall 0.049) |
| dataset23 | False | 9420 | 41.28 | 0.000307 | 0.663 | 0.198 | 27.36 | 0.000 (overall 0.008) |
| dataset24 | False | 24060 | 17.40 | 5.55e-05 | 0.450 | 0.543 | 15.16 | 0.046 (overall 0.020) |
| dataset25 | True | 302100 | 15.37 | 4.43e-05 | 0.272 | 0.714 | 14.74 | 0.447 (overall 0.248) |
| dataset26 | True | 6000 | 19.49 | 4.96e-05 | 0.269 | 0.773 | 18.46 | 0.008 (overall 0.005) |
| dataset27 | False | 112080 | 23.76 | 0.000118 | 0.787 | 0.178 | 14.32 | 0.030 (overall 0.092) |
| dataset5 | False | 115500 | 15.81 | 5.87e-05 | 0.349 | 0.491 | 14.40 | 0.000 (overall 0.095) |
| dataset7 | True | 4620 | 25.79 | 0.000106 | 0.215 | 0.755 | 25.22 | 0.000 (overall 0.004) |
| dataset8 | False | 3060 | 24.37 | 0.000108 | 0.682 | 0.233 | 18.60 | 0.001 (overall 0.003) |
| dataset9 | True | 12600 | 22.55 | 7.88e-05 | 0.427 | 0.623 | 20.84 | 0.001 (overall 0.010) |

10% most confident: error 15.71 mm (overall 20.60); body-only share 0.516 (overall 0.335); frames above global p90 error: 116 {'dataset1': 87, 'dataset0': 24, 'dataset10': 3, 'dataset9': 2}
Highest-error landmarks in the bin: RElbow 31.8 (41.7), RMElbow 27.7 (38.7), RWrist 26.4 (38.2), LElbow 25.7 (36.7), LWrist 23.9 (37.4), RMWrist 23.7 (35.9), LMElbow 23.2 (34.9), LMWrist 20.5 (34.1), LPSIS 20.2 (23.0), RThigh1 19.8 (22.2)
top_indexes_in_bin: [('9430', 90), ('9395', 87), ('9385', 87), ('9394', 86), ('9386', 85), ('9384', 84), ('9383', 82), ('9393', 76), ('9429', 76), ('9428', 66)]
Error by uncertainty decile (all / full / body-only, body-only share): D1 15.7/16.55/14.92 (0.52); D2 15.7/17.31/15.06 (0.71); D3 16.1/17.35/15.28 (0.61); D4 16.6/17.55/15.54 (0.48); D5 17.4/18.12/15.51 (0.26); D6 18.3/18.73/15.64 (0.14); D7 19.7/20.26/16.18 (0.13); D8 22.3/23.21/17.83 (0.17); D9 25.3/26.81/18.28 (0.17); D10 38.8/41.90/21.99 (0.15)

### lstm_mc_canon_s43 – per dataset (paper_unc)

| dataset | body-only | n frames | MPJPE | mean unc | ρ | nAUSE | Risk@10 | share of 10% most confident |
|---|---|---|---|---|---|---|---|---|
| dataset0 | False | 30480 | 31.90 | 0.000129 | 0.230 | 0.427 | 29.18 | 0.052 (overall 0.025) |
| dataset1 | True | 82980 | 13.82 | 5.89e-05 | 0.252 | 0.666 | 12.89 | 0.000 (overall 0.068) |
| dataset10 | False | 457620 | 24.86 | 9.44e-05 | 0.699 | 0.238 | 17.24 | 0.699 (overall 0.375) |
| dataset11 | False | 59220 | 18.05 | 9.39e-05 | 0.411 | 0.451 | 15.77 | 0.000 (overall 0.049) |
| dataset23 | False | 9420 | 41.04 | 0.000288 | 0.594 | 0.287 | 25.28 | 0.001 (overall 0.008) |
| dataset24 | False | 24060 | 16.86 | 5.61e-05 | 0.498 | 0.469 | 14.04 | 0.074 (overall 0.020) |
| dataset25 | True | 302100 | 12.78 | 5.37e-05 | 0.473 | 0.486 | 11.58 | 0.063 (overall 0.248) |
| dataset26 | True | 6000 | 19.48 | 5.82e-05 | 0.246 | 0.773 | 18.82 | 0.002 (overall 0.005) |
| dataset27 | False | 112080 | 24.25 | 0.000117 | 0.787 | 0.179 | 14.52 | 0.097 (overall 0.092) |
| dataset5 | False | 115500 | 14.32 | 5.96e-05 | 0.398 | 0.462 | 13.03 | 0.009 (overall 0.095) |
| dataset7 | True | 4620 | 22.08 | 0.000114 | 0.239 | 0.654 | 21.30 | 0.000 (overall 0.004) |
| dataset8 | False | 3060 | 24.95 | 0.000109 | 0.711 | 0.206 | 19.30 | 0.002 (overall 0.003) |
| dataset9 | True | 12600 | 22.89 | 8.36e-05 | 0.414 | 0.658 | 21.79 | 0.001 (overall 0.010) |

10% most confident: error 17.16 mm (overall 19.82); body-only share 0.066 (overall 0.335); frames above global p90 error: 1138 {'dataset0': 998, 'dataset10': 132, 'dataset27': 4, 'dataset9': 4}
Highest-error landmarks in the bin: RElbow 32.3 (41.3), RMElbow 32.2 (39.7), LElbow 27.1 (36.3), LMElbow 26.3 (35.5), RWrist 25.2 (36.2), RMWrist 24.6 (33.9), LWrist 24.4 (36.8), LMWrist 22.1 (34.2), LThigh1 20.2 (22.0), RThigh1 19.4 (21.0)
top_indexes_in_bin: [('9385', 96), ('9386', 95), ('9384', 95), ('9395', 95), ('9430', 95), ('9394', 94), ('9429', 92), ('9383', 91), ('9387', 86), ('9388', 83)]
Error by uncertainty decile (all / full / body-only, body-only share): D1 17.2/17.54/11.77 (0.07); D2 14.7/17.30/11.93 (0.49); D3 14.4/17.12/12.26 (0.56); D4 14.7/17.45/12.60 (0.56); D5 15.3/17.82/12.89 (0.51); D6 16.6/18.67/13.15 (0.38); D7 18.7/20.17/13.71 (0.23); D8 21.8/23.39/15.56 (0.21); D9 25.3/27.25/17.26 (0.20); D10 39.6/42.70/22.19 (0.15)

### lstm_mc_canon_s44 – per dataset (paper_unc)

| dataset | body-only | n frames | MPJPE | mean unc | ρ | nAUSE | Risk@10 | share of 10% most confident |
|---|---|---|---|---|---|---|---|---|
| dataset0 | False | 30480 | 30.45 | 0.000119 | 0.141 | 0.455 | 27.33 | 0.044 (overall 0.025) |
| dataset1 | True | 82980 | 15.53 | 4.94e-05 | 0.067 | 0.927 | 15.66 | 0.041 (overall 0.068) |
| dataset10 | False | 457620 | 24.79 | 9.2e-05 | 0.685 | 0.248 | 17.53 | 0.580 (overall 0.375) |
| dataset11 | False | 59220 | 18.39 | 9.6e-05 | 0.303 | 0.600 | 16.44 | 0.000 (overall 0.049) |
| dataset23 | False | 9420 | 41.48 | 0.000289 | 0.631 | 0.231 | 26.26 | 0.000 (overall 0.008) |
| dataset24 | False | 24060 | 16.96 | 5.45e-05 | 0.527 | 0.465 | 14.28 | 0.064 (overall 0.020) |
| dataset25 | True | 302100 | 12.86 | 4.86e-05 | 0.481 | 0.499 | 11.68 | 0.197 (overall 0.248) |
| dataset26 | True | 6000 | 19.21 | 5.27e-05 | 0.276 | 0.799 | 19.13 | 0.007 (overall 0.005) |
| dataset27 | False | 112080 | 23.33 | 0.000118 | 0.795 | 0.172 | 14.09 | 0.061 (overall 0.092) |
| dataset5 | False | 115500 | 15.00 | 5.72e-05 | 0.482 | 0.389 | 13.36 | 0.004 (overall 0.095) |
| dataset7 | True | 4620 | 22.61 | 0.00011 | 0.329 | 0.586 | 20.90 | 0.000 (overall 0.004) |
| dataset8 | False | 3060 | 24.57 | 0.000106 | 0.748 | 0.177 | 17.74 | 0.001 (overall 0.003) |
| dataset9 | True | 12600 | 22.80 | 8.24e-05 | 0.393 | 0.658 | 21.32 | 0.001 (overall 0.010) |

10% most confident: error 16.43 mm (overall 19.89); body-only share 0.246 (overall 0.335); frames above global p90 error: 919 {'dataset0': 703, 'dataset10': 146, 'dataset1': 69, 'dataset27': 1}
Highest-error landmarks in the bin: RElbow 35.2 (41.4), RMElbow 30.8 (38.0), RWrist 30.7 (37.8), RMWrist 30.2 (37.5), LElbow 27.5 (34.8), LMElbow 27.4 (34.4), LWrist 26.3 (36.5), LMWrist 23.5 (33.9), RThigh1 18.8 (22.1), LThigh1 18.6 (21.1)
top_indexes_in_bin: [('9385', 94), ('9386', 94), ('9395', 93), ('9384', 92), ('9430', 91), ('9394', 91), ('9429', 88), ('9383', 87), ('9393', 82), ('9428', 79)]
Error by uncertainty decile (all / full / body-only, body-only share): D1 16.4/17.70/12.55 (0.25); D2 14.3/17.50/12.70 (0.66); D3 14.6/17.25/12.90 (0.61); D4 15.3/17.51/13.41 (0.53); D5 16.2/17.89/13.70 (0.39); D6 17.6/18.74/13.64 (0.23); D7 19.3/20.23/14.48 (0.16); D8 21.7/22.97/15.90 (0.18); D9 25.0/26.80/17.01 (0.18); D10 38.4/41.43/21.57 (0.15)

### lstm_mc_canon_s45 – per dataset (paper_unc)

| dataset | body-only | n frames | MPJPE | mean unc | ρ | nAUSE | Risk@10 | share of 10% most confident |
|---|---|---|---|---|---|---|---|---|
| dataset0 | False | 30480 | 33.51 | 0.000115 | 0.124 | 0.490 | 31.33 | 0.044 (overall 0.025) |
| dataset1 | True | 82980 | 12.46 | 5.1e-05 | 0.267 | 0.727 | 12.24 | 0.054 (overall 0.068) |
| dataset10 | False | 457620 | 24.87 | 9.29e-05 | 0.645 | 0.281 | 17.76 | 0.599 (overall 0.375) |
| dataset11 | False | 59220 | 18.44 | 9.11e-05 | 0.346 | 0.537 | 15.74 | 0.000 (overall 0.049) |
| dataset23 | False | 9420 | 40.93 | 0.000286 | 0.681 | 0.175 | 27.36 | 0.000 (overall 0.008) |
| dataset24 | False | 24060 | 16.55 | 5.6e-05 | 0.495 | 0.473 | 13.84 | 0.065 (overall 0.020) |
| dataset25 | True | 302100 | 12.44 | 5.13e-05 | 0.399 | 0.560 | 11.52 | 0.147 (overall 0.248) |
| dataset26 | True | 6000 | 19.85 | 5.34e-05 | 0.277 | 0.793 | 19.37 | 0.007 (overall 0.005) |
| dataset27 | False | 112080 | 23.38 | 0.000117 | 0.783 | 0.176 | 14.23 | 0.073 (overall 0.092) |
| dataset5 | False | 115500 | 15.15 | 5.54e-05 | 0.459 | 0.448 | 13.28 | 0.009 (overall 0.095) |
| dataset7 | True | 4620 | 23.83 | 0.000114 | 0.069 | 0.835 | 23.35 | 0.000 (overall 0.004) |
| dataset8 | False | 3060 | 24.19 | 0.000104 | 0.622 | 0.275 | 18.51 | 0.002 (overall 0.003) |
| dataset9 | True | 12600 | 20.60 | 8.45e-05 | 0.513 | 0.501 | 17.44 | 0.000 (overall 0.010) |

10% most confident: error 16.69 mm (overall 19.68); body-only share 0.207 (overall 0.335); frames above global p90 error: 2522 {'dataset0': 2414, 'dataset10': 108}
Highest-error landmarks in the bin: RElbow 32.2 (40.2), RWrist 30.4 (39.4), RMElbow 29.9 (37.8), RMWrist 28.4 (36.2), LMElbow 26.1 (34.1), LElbow 25.0 (34.6), LWrist 25.0 (37.4), LMWrist 22.7 (33.6), LThigh1 19.6 (21.2), RThigh1 19.4 (22.4)
top_indexes_in_bin: [('9385', 93), ('9386', 93), ('9384', 93), ('9394', 92), ('9395', 91), ('9430', 91), ('9429', 89), ('9383', 87), ('9393', 81), ('9428', 79)]
Error by uncertainty decile (all / full / body-only, body-only share): D1 16.7/17.94/11.93 (0.21); D2 14.0/17.49/11.85 (0.62); D3 14.1/17.38/11.93 (0.59); D4 14.8/17.76/12.15 (0.53); D5 15.7/18.06/12.27 (0.40); D6 17.4/18.94/12.42 (0.23); D7 19.4/20.85/13.18 (0.19); D8 21.9/23.61/15.03 (0.20); D9 25.0/27.33/16.01 (0.21); D10 37.7/41.22/20.13 (0.16)

### lstm_mc_canon_s46 – per dataset (paper_unc)

| dataset | body-only | n frames | MPJPE | mean unc | ρ | nAUSE | Risk@10 | share of 10% most confident |
|---|---|---|---|---|---|---|---|---|
| dataset0 | False | 30480 | 31.74 | 0.000122 | 0.113 | 0.461 | 28.10 | 0.043 (overall 0.025) |
| dataset1 | True | 82980 | 13.87 | 5.09e-05 | 0.271 | 0.656 | 12.75 | 0.053 (overall 0.068) |
| dataset10 | False | 457620 | 24.91 | 9.32e-05 | 0.705 | 0.219 | 16.85 | 0.551 (overall 0.375) |
| dataset11 | False | 59220 | 18.87 | 9.18e-05 | 0.390 | 0.485 | 16.29 | 0.000 (overall 0.049) |
| dataset23 | False | 9420 | 40.56 | 0.000297 | 0.596 | 0.255 | 27.04 | 0.000 (overall 0.008) |
| dataset24 | False | 24060 | 17.18 | 5.72e-05 | 0.447 | 0.523 | 14.87 | 0.062 (overall 0.020) |
| dataset25 | True | 302100 | 14.22 | 4.99e-05 | 0.269 | 0.699 | 13.59 | 0.218 (overall 0.248) |
| dataset26 | True | 6000 | 18.76 | 5.29e-05 | 0.287 | 0.760 | 18.00 | 0.007 (overall 0.005) |
| dataset27 | False | 112080 | 24.12 | 0.000118 | 0.784 | 0.179 | 14.59 | 0.058 (overall 0.092) |
| dataset5 | False | 115500 | 15.30 | 5.73e-05 | 0.264 | 0.589 | 14.47 | 0.005 (overall 0.095) |
| dataset7 | True | 4620 | 23.30 | 0.000106 | 0.416 | 0.489 | 20.07 | 0.000 (overall 0.004) |
| dataset8 | False | 3060 | 24.04 | 0.000107 | 0.671 | 0.232 | 18.75 | 0.001 (overall 0.003) |
| dataset9 | True | 12600 | 22.35 | 8.15e-05 | 0.420 | 0.618 | 20.32 | 0.001 (overall 0.010) |

10% most confident: error 16.27 mm (overall 20.31); body-only share 0.279 (overall 0.335); frames above global p90 error: 661 {'dataset0': 608, 'dataset10': 46, 'dataset9': 4, 'dataset27': 3}
Highest-error landmarks in the bin: RElbow 32.3 (41.1), RWrist 31.3 (39.8), RMElbow 28.4 (38.3), LWrist 27.6 (38.1), LElbow 27.5 (37.1), RMWrist 26.3 (36.1), LMElbow 25.9 (37.1), LMWrist 24.3 (36.2), RThigh1 19.3 (22.6), LThigh1 19.3 (21.6)
top_indexes_in_bin: [('9385', 94), ('9395', 92), ('9429', 92), ('9386', 91), ('9384', 90), ('9430', 90), ('9394', 89), ('9383', 87), ('9393', 81), ('9428', 79)]
Error by uncertainty decile (all / full / body-only, body-only share): D1 16.3/17.33/13.54 (0.28); D2 15.0/17.55/13.70 (0.67); D3 15.3/17.67/13.75 (0.61); D4 15.7/17.60/14.02 (0.53); D5 16.5/17.80/14.10 (0.36); D6 17.8/18.82/14.02 (0.20); D7 19.8/20.79/14.68 (0.16); D8 22.2/23.58/16.28 (0.19); D9 25.5/27.55/17.02 (0.19); D10 39.0/42.33/21.62 (0.16)

### lstm_mc_canon_s47 – per dataset (paper_unc)

| dataset | body-only | n frames | MPJPE | mean unc | ρ | nAUSE | Risk@10 | share of 10% most confident |
|---|---|---|---|---|---|---|---|---|
| dataset0 | False | 30480 | 33.45 | 0.000126 | 0.235 | 0.344 | 27.64 | 0.029 (overall 0.025) |
| dataset1 | True | 82980 | 14.43 | 5.01e-05 | 0.208 | 0.810 | 14.22 | 0.061 (overall 0.068) |
| dataset10 | False | 457620 | 26.49 | 9.88e-05 | 0.696 | 0.235 | 18.32 | 0.341 (overall 0.375) |
| dataset11 | False | 59220 | 19.33 | 9.59e-05 | 0.424 | 0.427 | 16.77 | 0.000 (overall 0.049) |
| dataset23 | False | 9420 | 43.50 | 0.000309 | 0.664 | 0.229 | 26.42 | 0.000 (overall 0.008) |
| dataset24 | False | 24060 | 17.95 | 6.04e-05 | 0.560 | 0.432 | 14.69 | 0.044 (overall 0.020) |
| dataset25 | True | 302100 | 13.54 | 4.7e-05 | 0.467 | 0.460 | 12.04 | 0.498 (overall 0.248) |
| dataset26 | True | 6000 | 19.81 | 5.19e-05 | 0.231 | 0.843 | 19.99 | 0.006 (overall 0.005) |
| dataset27 | False | 112080 | 25.84 | 0.000122 | 0.800 | 0.169 | 15.67 | 0.021 (overall 0.092) |
| dataset5 | False | 115500 | 14.95 | 6.08e-05 | 0.556 | 0.281 | 12.48 | 0.000 (overall 0.095) |
| dataset7 | True | 4620 | 24.74 | 0.00011 | 0.359 | 0.551 | 21.85 | 0.000 (overall 0.004) |
| dataset8 | False | 3060 | 27.16 | 0.00011 | 0.773 | 0.142 | 18.09 | 0.000 (overall 0.003) |
| dataset9 | True | 12600 | 25.38 | 8.03e-05 | 0.272 | 0.775 | 25.22 | 0.001 (overall 0.010) |

10% most confident: error 15.16 mm (overall 21.05); body-only share 0.565 (overall 0.335); frames above global p90 error: 37 {'dataset0': 30, 'dataset9': 4, 'dataset10': 3}
Highest-error landmarks in the bin: RElbow 38.0 (46.2), RMElbow 32.1 (42.9), RWrist 29.7 (40.9), LMElbow 29.5 (39.5), LElbow 27.5 (38.2), RMWrist 26.7 (37.6), LWrist 24.8 (40.3), LMWrist 23.2 (36.0), LPSIS 21.3 (24.4), LThigh3 20.5 (23.1)
top_indexes_in_bin: [('9385', 88), ('9430', 87), ('9395', 86), ('9384', 81), ('9394', 77), ('9429', 76), ('9383', 76), ('9386', 67), ('9428', 65), ('9382', 60)]
Error by uncertainty decile (all / full / body-only, body-only share): D1 15.2/18.46/12.63 (0.57); D2 14.7/18.59/13.15 (0.72); D3 15.4/18.41/13.48 (0.62); D4 15.9/17.74/13.82 (0.47); D5 17.3/18.25/14.10 (0.23); D6 18.7/19.27/14.41 (0.12); D7 20.7/21.37/15.67 (0.12); D8 23.5/24.75/17.25 (0.17); D9 27.2/29.15/17.77 (0.17); D10 42.1/45.61/22.77 (0.15)

## Uncertainty = valid_only_unc

| model | ρ global | ρ full | ρ body-only | nAUSE global / full / body-only | ρ within-dataset (pooled pct) | ρ within-dataset (w. mean) | ρ within-clip (mean) | ρ between-clip | ρ between-dataset | Risk@10/25/50/75/100 |
|---|---|---|---|---|---|---|---|---|---|---|
| lstm_mc | 0.747 | 0.600 | 0.581 | 0.199 / 0.323 / 0.342 | 0.596 | 0.596 | 0.425 | 0.840 | 0.830 | 13.08 / 13.73 / 15.59 / 17.25 / 21.19 |
| deep_ensemble | 0.768 | 0.686 | 0.262 | 0.183 / 0.273 / 0.558 | 0.461 | 0.461 | 0.211 | 0.861 | 0.879 | 13.05 / 13.20 / 14.41 / 15.96 / 19.58 |
| deep_ensemble_canon | 0.733 | 0.647 | 0.199 | 0.216 / 0.333 / 0.723 | 0.367 | 0.367 | 0.112 | 0.854 | 0.962 | 12.62 / 12.42 / 13.94 / 15.22 / 18.60 |
| lstm_mc_canon_s42 | 0.646 | 0.619 | 0.322 | 0.253 / 0.295 / 0.622 | 0.502 | 0.502 | 0.313 | 0.771 | 0.819 | 14.93 / 15.36 / 16.17 / 17.29 / 20.60 |
| lstm_mc_canon_s43 | 0.730 | 0.604 | 0.521 | 0.212 / 0.343 / 0.401 | 0.566 | 0.566 | 0.395 | 0.835 | 0.912 | 12.61 / 13.23 / 14.66 / 16.10 / 19.82 |
| lstm_mc_canon_s44 | 0.707 | 0.595 | 0.492 | 0.234 / 0.347 / 0.445 | 0.545 | 0.545 | 0.353 | 0.825 | 0.857 | 13.02 / 13.73 / 15.05 / 16.43 / 19.89 |
| lstm_mc_canon_s45 | 0.726 | 0.585 | 0.435 | 0.230 / 0.365 / 0.497 | 0.526 | 0.526 | 0.337 | 0.846 | 0.874 | 12.57 / 13.04 / 14.55 / 16.15 / 19.68 |
| lstm_mc_canon_s46 | 0.698 | 0.622 | 0.314 | 0.233 / 0.314 / 0.614 | 0.495 | 0.495 | 0.314 | 0.837 | 0.940 | 14.04 / 14.35 / 15.45 / 16.79 / 20.31 |
| lstm_mc_canon_s47 | 0.721 | 0.621 | 0.465 | 0.217 / 0.332 / 0.449 | 0.568 | 0.568 | 0.391 | 0.839 | 0.912 | 13.45 / 14.04 / 15.49 / 17.08 / 21.05 |

### lstm_mc – per dataset (valid_only_unc)

| dataset | body-only | n frames | MPJPE | mean unc | ρ | nAUSE | Risk@10 | share of 10% most confident |
|---|---|---|---|---|---|---|---|---|
| dataset0 | False | 30480 | 33.41 | 0.000133 | 0.146 | 0.429 | 29.88 | 0.000 (overall 0.025) |
| dataset1 | True | 82980 | 13.31 | 3.81e-05 | 0.447 | 0.502 | 12.05 | 0.105 (overall 0.068) |
| dataset10 | False | 457620 | 26.59 | 0.000102 | 0.694 | 0.228 | 18.39 | 0.131 (overall 0.375) |
| dataset11 | False | 59220 | 18.53 | 0.000101 | 0.383 | 0.508 | 16.11 | 0.000 (overall 0.049) |
| dataset23 | False | 9420 | 43.52 | 0.00032 | 0.561 | 0.293 | 29.27 | 0.000 (overall 0.008) |
| dataset24 | False | 24060 | 18.15 | 6.2e-05 | 0.521 | 0.416 | 15.12 | 0.011 (overall 0.020) |
| dataset25 | True | 302100 | 13.56 | 3.62e-05 | 0.592 | 0.362 | 11.97 | 0.742 (overall 0.248) |
| dataset26 | True | 6000 | 22.97 | 4.26e-05 | 0.316 | 0.732 | 22.25 | 0.008 (overall 0.005) |
| dataset27 | False | 112080 | 25.62 | 0.000123 | 0.801 | 0.169 | 15.31 | 0.002 (overall 0.092) |
| dataset5 | False | 115500 | 16.79 | 6.6e-05 | 0.412 | 0.492 | 15.26 | 0.000 (overall 0.095) |
| dataset7 | True | 4620 | 27.96 | 8.82e-05 | 0.359 | 0.586 | 25.51 | 0.000 (overall 0.004) |
| dataset8 | False | 3060 | 28.94 | 0.000118 | 0.689 | 0.187 | 19.81 | 0.000 (overall 0.003) |
| dataset9 | True | 12600 | 28.17 | 7.84e-05 | 0.406 | 0.617 | 26.40 | 0.000 (overall 0.010) |

10% most confident: error 13.08 mm (overall 21.19); body-only share 0.855 (overall 0.335); frames above global p90 error: 3 {'dataset0': 3}
Highest-error landmarks in the bin: RElbow 30.5 (43.2), LElbow 27.8 (37.5), RWrist 25.4 (40.2), LWrist 25.0 (38.9), RMElbow 23.9 (39.3), RMWrist 22.6 (37.5), LMElbow 21.5 (36.6), LThigh1 20.6 (23.6), LPSIS 19.3 (23.6), RPSIS 19.1 (23.7)
top_indexes_in_bin: [('157177', 46), ('157176', 46), ('157179', 46), ('157180', 46), ('157181', 46), ('119658', 46), ('117142', 46), ('117144', 46), ('157178', 45), ('115462', 45)]
Error by uncertainty decile (all / full / body-only, body-only share): D1 13.1/17.62/12.32 (0.86); D2 14.0/19.47/12.83 (0.83); D3 14.9/18.54/13.38 (0.70); D4 17.3/18.72/14.19 (0.31); D5 18.7/19.04/15.47 (0.10); D6 19.3/19.57/16.76 (0.08); D7 20.7/20.93/18.06 (0.09); D8 23.8/24.36/19.87 (0.12); D9 27.6/28.70/19.72 (0.12); D10 42.6/45.06/25.57 (0.13)

### deep_ensemble – per dataset (valid_only_unc)

| dataset | body-only | n frames | MPJPE | mean unc | ρ | nAUSE | Risk@10 | share of 10% most confident |
|---|---|---|---|---|---|---|---|---|
| dataset0 | False | 30480 | 29.91 | 0.000173 | 0.084 | 0.470 | 24.84 | 0.000 (overall 0.025) |
| dataset1 | True | 82980 | 13.74 | 1.03e-05 | 0.273 | 0.647 | 12.88 | 0.021 (overall 0.068) |
| dataset10 | False | 457620 | 24.12 | 5.35e-05 | 0.722 | 0.218 | 16.68 | 0.001 (overall 0.375) |
| dataset11 | False | 59220 | 17.04 | 2.9e-05 | 0.523 | 0.431 | 15.06 | 0.000 (overall 0.049) |
| dataset23 | False | 9420 | 37.31 | 0.000213 | 0.798 | 0.163 | 27.75 | 0.000 (overall 0.008) |
| dataset24 | False | 24060 | 16.66 | 1.93e-05 | 0.316 | 0.663 | 15.24 | 0.000 (overall 0.020) |
| dataset25 | True | 302100 | 13.51 | 7.9e-06 | 0.147 | 0.757 | 13.08 | 0.977 (overall 0.248) |
| dataset26 | True | 6000 | 20.80 | 1.58e-05 | 0.544 | 0.438 | 16.46 | 0.001 (overall 0.005) |
| dataset27 | False | 112080 | 23.04 | 5.14e-05 | 0.779 | 0.199 | 13.92 | 0.000 (overall 0.092) |
| dataset5 | False | 115500 | 14.94 | 1.74e-05 | 0.133 | 0.803 | 15.24 | 0.000 (overall 0.095) |
| dataset7 | True | 4620 | 24.87 | 4.53e-05 | 0.522 | 0.378 | 20.24 | 0.000 (overall 0.004) |
| dataset8 | False | 3060 | 24.89 | 5.04e-05 | 0.720 | 0.169 | 17.55 | 0.000 (overall 0.003) |
| dataset9 | True | 12600 | 25.91 | 4.78e-05 | 0.405 | 0.611 | 23.49 | 0.000 (overall 0.010) |

10% most confident: error 13.05 mm (overall 19.58); body-only share 0.999 (overall 0.335); frames above global p90 error: 0 {}
Highest-error landmarks in the bin: RElbow 44.1 (40.2), RMElbow 34.9 (37.3), RWrist 30.4 (37.1), LElbow 27.0 (35.0), LWrist 26.8 (36.1), LMElbow 22.8 (34.1), LThigh1 22.7 (22.1), LPSIS 22.1 (22.0), RPSIS 21.9 (21.9), RMWrist 20.2 (33.2)
top_indexes_in_bin: [('119755', 56), ('120306', 56), ('119760', 56), ('119745', 56), ('119815', 56), ('120177', 56), ('119868', 55), ('120003', 55), ('120018', 55), ('119889', 55)]
Error by uncertainty decile (all / full / body-only, body-only share): D1 13.0/16.36/13.04 (1.00); D2 13.2/15.35/13.15 (0.96); D3 13.7/15.88/13.22 (0.82); D4 15.8/16.40/14.62 (0.31); D5 16.2/16.10/20.02 (0.03); D6 17.6/17.48/22.16 (0.02); D7 19.7/19.49/23.79 (0.04); D8 21.1/20.83/24.69 (0.07); D9 24.9/24.87/25.98 (0.07); D10 40.4/40.48/38.22 (0.02)

### deep_ensemble_canon – per dataset (valid_only_unc)

| dataset | body-only | n frames | MPJPE | mean unc | ρ | nAUSE | Risk@10 | share of 10% most confident |
|---|---|---|---|---|---|---|---|---|
| dataset0 | False | 30480 | 29.03 | 0.000147 | 0.020 | 0.522 | 24.47 | 0.000 (overall 0.025) |
| dataset1 | True | 82980 | 13.36 | 6.93e-06 | 0.284 | 0.707 | 12.91 | 0.030 (overall 0.068) |
| dataset10 | False | 457620 | 23.15 | 4.88e-05 | 0.662 | 0.280 | 16.91 | 0.000 (overall 0.375) |
| dataset11 | False | 59220 | 16.88 | 2.3e-05 | 0.594 | 0.374 | 14.39 | 0.000 (overall 0.049) |
| dataset23 | False | 9420 | 34.74 | 0.000205 | 0.732 | 0.187 | 25.69 | 0.000 (overall 0.008) |
| dataset24 | False | 24060 | 15.76 | 1.76e-05 | 0.279 | 0.744 | 15.29 | 0.000 (overall 0.020) |
| dataset25 | True | 302100 | 12.63 | 5.5e-06 | 0.006 | 0.997 | 13.22 | 0.965 (overall 0.248) |
| dataset26 | True | 6000 | 18.74 | 1.01e-05 | 0.170 | 0.929 | 19.74 | 0.004 (overall 0.005) |
| dataset27 | False | 112080 | 21.98 | 4.83e-05 | 0.741 | 0.248 | 14.29 | 0.000 (overall 0.092) |
| dataset5 | False | 115500 | 13.54 | 1.71e-05 | -0.185 | 1.10 | 14.92 | 0.000 (overall 0.095) |
| dataset7 | True | 4620 | 21.35 | 3.09e-05 | 0.324 | 0.655 | 20.62 | 0.000 (overall 0.004) |
| dataset8 | False | 3060 | 22.76 | 4.4e-05 | 0.737 | 0.239 | 17.72 | 0.000 (overall 0.003) |
| dataset9 | True | 12600 | 21.14 | 2.76e-05 | 0.311 | 0.773 | 21.45 | 0.000 (overall 0.010) |

10% most confident: error 12.62 mm (overall 18.60); body-only share 1.000 (overall 0.335); frames above global p90 error: 4 {'dataset26': 4}
Highest-error landmarks in the bin: LPSIS 23.6 (21.8), RPSIS 21.4 (21.3), LThigh1 19.6 (20.9), LThigh3 19.5 (21.0), LThigh2 18.9 (19.6), RThigh1 18.8 (20.8), RThigh2 17.0 (19.8), RThigh3 16.1 (20.0), R5meta 15.9 (18.5), LMKnee 14.6 (17.8)
top_indexes_in_bin: [('119977', 59), ('115693', 52), ('120010', 51), ('120433', 51), ('115831', 51), ('119876', 50), ('119901', 49), ('115726', 49), ('119797', 48), ('116122', 48)]
Error by uncertainty decile (all / full / body-only, body-only share): D1 12.6/–/12.62 (1.00); D2 12.2/15.59/12.19 (1.00); D3 12.8/15.73/12.73 (0.97); D4 16.3/16.25/16.49 (0.21); D5 15.8/15.56/22.01 (0.03); D6 16.4/16.29/21.05 (0.03); D7 18.1/17.99/19.75 (0.03); D8 20.6/20.65/20.37 (0.04); D9 23.7/23.63/25.01 (0.02); D10 37.5/37.51/36.09 (0.01)

### lstm_mc_canon_s42 – per dataset (valid_only_unc)

| dataset | body-only | n frames | MPJPE | mean unc | ρ | nAUSE | Risk@10 | share of 10% most confident |
|---|---|---|---|---|---|---|---|---|
| dataset0 | False | 30480 | 31.09 | 0.000128 | 0.244 | 0.320 | 24.34 | 0.001 (overall 0.025) |
| dataset1 | True | 82980 | 15.89 | 3.13e-05 | 0.192 | 0.800 | 15.01 | 0.109 (overall 0.068) |
| dataset10 | False | 457620 | 24.55 | 9.19e-05 | 0.711 | 0.211 | 16.20 | 0.134 (overall 0.375) |
| dataset11 | False | 59220 | 18.48 | 9.39e-05 | 0.338 | 0.553 | 16.01 | 0.000 (overall 0.049) |
| dataset23 | False | 9420 | 41.28 | 0.000307 | 0.663 | 0.198 | 27.36 | 0.000 (overall 0.008) |
| dataset24 | False | 24060 | 17.40 | 5.55e-05 | 0.450 | 0.543 | 15.16 | 0.011 (overall 0.020) |
| dataset25 | True | 302100 | 15.37 | 2.97e-05 | 0.292 | 0.681 | 14.62 | 0.733 (overall 0.248) |
| dataset26 | True | 6000 | 19.49 | 3.56e-05 | 0.269 | 0.777 | 18.53 | 0.010 (overall 0.005) |
| dataset27 | False | 112080 | 23.76 | 0.000118 | 0.787 | 0.178 | 14.32 | 0.002 (overall 0.092) |
| dataset5 | False | 115500 | 15.81 | 5.87e-05 | 0.349 | 0.491 | 14.40 | 0.000 (overall 0.095) |
| dataset7 | True | 4620 | 25.79 | 7.72e-05 | 0.205 | 0.776 | 25.54 | 0.000 (overall 0.004) |
| dataset8 | False | 3060 | 24.37 | 0.000108 | 0.682 | 0.233 | 18.60 | 0.000 (overall 0.003) |
| dataset9 | True | 12600 | 22.55 | 6.33e-05 | 0.392 | 0.669 | 21.34 | 0.001 (overall 0.010) |

10% most confident: error 14.93 mm (overall 20.60); body-only share 0.853 (overall 0.335); frames above global p90 error: 99 {'dataset1': 89, 'dataset9': 8, 'dataset0': 2}
Highest-error landmarks in the bin: RElbow 26.9 (41.7), RWrist 24.6 (38.2), LPSIS 20.9 (23.0), LWrist 20.8 (37.4), RThigh1 20.8 (22.2), RMElbow 20.5 (38.7), RThigh2 20.2 (21.8), LElbow 19.7 (36.7), RThigh3 19.6 (22.1), RMWrist 19.5 (35.9)
top_indexes_in_bin: [('115463', 48), ('115462', 47), ('119658', 47), ('118820', 47), ('157177', 46), ('118819', 46), ('117980', 46), ('116301', 46), ('139831', 46), ('117144', 46)]
Error by uncertainty decile (all / full / body-only, body-only share): D1 14.9/15.13/14.89 (0.85); D2 15.6/17.44/15.18 (0.82); D3 16.0/17.06/15.51 (0.70); D4 16.8/17.36/15.58 (0.33); D5 17.6/17.84/15.92 (0.11); D6 18.4/18.53/16.71 (0.08); D7 19.7/19.84/17.86 (0.09); D8 22.3/22.79/18.75 (0.12); D9 25.5/26.34/19.11 (0.11); D10 39.3/41.33/23.01 (0.11)

### lstm_mc_canon_s43 – per dataset (valid_only_unc)

| dataset | body-only | n frames | MPJPE | mean unc | ρ | nAUSE | Risk@10 | share of 10% most confident |
|---|---|---|---|---|---|---|---|---|
| dataset0 | False | 30480 | 31.90 | 0.000129 | 0.230 | 0.427 | 29.18 | 0.000 (overall 0.025) |
| dataset1 | True | 82980 | 13.82 | 3.11e-05 | 0.279 | 0.666 | 13.02 | 0.087 (overall 0.068) |
| dataset10 | False | 457620 | 24.86 | 9.44e-05 | 0.699 | 0.238 | 17.24 | 0.131 (overall 0.375) |
| dataset11 | False | 59220 | 18.05 | 9.39e-05 | 0.411 | 0.451 | 15.77 | 0.000 (overall 0.049) |
| dataset23 | False | 9420 | 41.04 | 0.000288 | 0.594 | 0.287 | 25.28 | 0.000 (overall 0.008) |
| dataset24 | False | 24060 | 16.86 | 5.61e-05 | 0.498 | 0.469 | 14.04 | 0.009 (overall 0.020) |
| dataset25 | True | 302100 | 12.78 | 2.9e-05 | 0.511 | 0.437 | 11.37 | 0.761 (overall 0.248) |
| dataset26 | True | 6000 | 19.48 | 3.45e-05 | 0.266 | 0.767 | 19.17 | 0.009 (overall 0.005) |
| dataset27 | False | 112080 | 24.25 | 0.000117 | 0.787 | 0.179 | 14.52 | 0.002 (overall 0.092) |
| dataset5 | False | 115500 | 14.32 | 5.96e-05 | 0.398 | 0.462 | 13.03 | 0.000 (overall 0.095) |
| dataset7 | True | 4620 | 22.08 | 7.7e-05 | 0.295 | 0.612 | 21.07 | 0.000 (overall 0.004) |
| dataset8 | False | 3060 | 24.95 | 0.000109 | 0.711 | 0.206 | 19.30 | 0.000 (overall 0.003) |
| dataset9 | True | 12600 | 22.89 | 6.35e-05 | 0.391 | 0.691 | 22.34 | 0.001 (overall 0.010) |

10% most confident: error 12.61 mm (overall 19.82); body-only share 0.858 (overall 0.335); frames above global p90 error: 3 {'dataset9': 3}
Highest-error landmarks in the bin: RMElbow 26.6 (39.7), RElbow 26.1 (41.3), RWrist 22.2 (36.2), LMElbow 21.3 (35.5), LWrist 20.5 (36.8), RMWrist 20.1 (33.9), LThigh1 20.1 (22.0), LMWrist 19.1 (34.2), LThigh2 19.1 (20.9), LElbow 19.1 (36.3)
top_indexes_in_bin: [('117980', 48), ('119658', 48), ('117142', 48), ('119659', 48), ('115462', 47), ('157176', 47), ('118823', 47), ('157178', 47), ('118820', 47), ('115463', 47)]
Error by uncertainty decile (all / full / body-only, body-only share): D1 12.6/16.95/11.89 (0.86); D2 13.5/18.18/12.51 (0.83); D3 14.3/17.38/12.96 (0.71); D4 16.1/17.51/13.38 (0.35); D5 16.9/17.20/14.32 (0.11); D6 17.7/17.91/15.37 (0.08); D7 19.2/19.42/16.54 (0.09); D8 22.0/22.54/17.76 (0.11); D9 25.9/26.70/18.99 (0.11); D10 40.1/42.09/23.60 (0.11)

### lstm_mc_canon_s44 – per dataset (valid_only_unc)

| dataset | body-only | n frames | MPJPE | mean unc | ρ | nAUSE | Risk@10 | share of 10% most confident |
|---|---|---|---|---|---|---|---|---|
| dataset0 | False | 30480 | 30.45 | 0.000119 | 0.141 | 0.455 | 27.33 | 0.001 (overall 0.025) |
| dataset1 | True | 82980 | 15.53 | 3.13e-05 | 0.068 | 0.927 | 15.56 | 0.088 (overall 0.068) |
| dataset10 | False | 457620 | 24.79 | 9.2e-05 | 0.685 | 0.248 | 17.53 | 0.140 (overall 0.375) |
| dataset11 | False | 59220 | 18.39 | 9.6e-05 | 0.303 | 0.600 | 16.44 | 0.000 (overall 0.049) |
| dataset23 | False | 9420 | 41.48 | 0.000289 | 0.631 | 0.231 | 26.26 | 0.000 (overall 0.008) |
| dataset24 | False | 24060 | 16.96 | 5.45e-05 | 0.527 | 0.465 | 14.28 | 0.013 (overall 0.020) |
| dataset25 | True | 302100 | 12.86 | 2.89e-05 | 0.494 | 0.459 | 11.40 | 0.747 (overall 0.248) |
| dataset26 | True | 6000 | 19.21 | 3.58e-05 | 0.286 | 0.793 | 18.89 | 0.009 (overall 0.005) |
| dataset27 | False | 112080 | 23.33 | 0.000118 | 0.795 | 0.172 | 14.09 | 0.002 (overall 0.092) |
| dataset5 | False | 115500 | 15.00 | 5.72e-05 | 0.482 | 0.389 | 13.36 | 0.000 (overall 0.095) |
| dataset7 | True | 4620 | 22.61 | 7.93e-05 | 0.414 | 0.533 | 20.74 | 0.000 (overall 0.004) |
| dataset8 | False | 3060 | 24.57 | 0.000106 | 0.748 | 0.177 | 17.74 | 0.000 (overall 0.003) |
| dataset9 | True | 12600 | 22.80 | 6.32e-05 | 0.366 | 0.701 | 21.96 | 0.001 (overall 0.010) |

10% most confident: error 13.02 mm (overall 19.89); body-only share 0.844 (overall 0.335); frames above global p90 error: 87 {'dataset1': 72, 'dataset9': 9, 'dataset0': 6}
Highest-error landmarks in the bin: RElbow 33.6 (41.4), RWrist 30.6 (37.8), RMWrist 29.2 (37.5), RMElbow 26.4 (38.0), LElbow 25.0 (34.8), LWrist 24.9 (36.5), LMElbow 23.1 (34.4), LMWrist 20.4 (33.9), RThigh1 18.5 (22.1), LPSIS 17.8 (21.8)
top_indexes_in_bin: [('115462', 47), ('118819', 47), ('117141', 47), ('118820', 47), ('117142', 47), ('119659', 47), ('157176', 46), ('117980', 46), ('157177', 46), ('119658', 46)]
Error by uncertainty decile (all / full / body-only, body-only share): D1 13.0/17.01/12.29 (0.84); D2 14.1/18.38/13.06 (0.81); D3 14.7/17.58/13.59 (0.71); D4 16.3/17.49/14.03 (0.36); D5 17.1/17.51/14.43 (0.12); D6 18.0/18.24/15.20 (0.09); D7 19.5/19.80/16.39 (0.10); D8 21.8/22.35/17.46 (0.11); D9 25.5/26.31/18.61 (0.11); D10 38.9/40.84/22.83 (0.11)

### lstm_mc_canon_s45 – per dataset (valid_only_unc)

| dataset | body-only | n frames | MPJPE | mean unc | ρ | nAUSE | Risk@10 | share of 10% most confident |
|---|---|---|---|---|---|---|---|---|
| dataset0 | False | 30480 | 33.51 | 0.000115 | 0.124 | 0.490 | 31.33 | 0.000 (overall 0.025) |
| dataset1 | True | 82980 | 12.46 | 3.01e-05 | 0.289 | 0.702 | 12.04 | 0.122 (overall 0.068) |
| dataset10 | False | 457620 | 24.87 | 9.29e-05 | 0.645 | 0.281 | 17.76 | 0.132 (overall 0.375) |
| dataset11 | False | 59220 | 18.44 | 9.11e-05 | 0.346 | 0.537 | 15.74 | 0.000 (overall 0.049) |
| dataset23 | False | 9420 | 40.93 | 0.000286 | 0.681 | 0.175 | 27.36 | 0.000 (overall 0.008) |
| dataset24 | False | 24060 | 16.55 | 5.6e-05 | 0.495 | 0.473 | 13.84 | 0.012 (overall 0.020) |
| dataset25 | True | 302100 | 12.44 | 2.86e-05 | 0.427 | 0.527 | 11.40 | 0.722 (overall 0.248) |
| dataset26 | True | 6000 | 19.85 | 3.42e-05 | 0.279 | 0.801 | 19.70 | 0.010 (overall 0.005) |
| dataset27 | False | 112080 | 23.38 | 0.000117 | 0.783 | 0.176 | 14.23 | 0.002 (overall 0.092) |
| dataset5 | False | 115500 | 15.15 | 5.54e-05 | 0.459 | 0.448 | 13.28 | 0.000 (overall 0.095) |
| dataset7 | True | 4620 | 23.83 | 7.92e-05 | 0.057 | 0.877 | 23.93 | 0.000 (overall 0.004) |
| dataset8 | False | 3060 | 24.19 | 0.000104 | 0.622 | 0.275 | 18.51 | 0.000 (overall 0.003) |
| dataset9 | True | 12600 | 20.60 | 6.45e-05 | 0.476 | 0.550 | 18.23 | 0.001 (overall 0.010) |

10% most confident: error 12.57 mm (overall 19.68); body-only share 0.854 (overall 0.335); frames above global p90 error: 5 {'dataset0': 5}
Highest-error landmarks in the bin: RWrist 29.3 (39.4), RElbow 26.6 (40.2), RMWrist 25.0 (36.2), RMElbow 22.3 (37.8), LMElbow 21.2 (34.1), LWrist 20.4 (37.4), LMWrist 20.2 (33.6), LPSIS 20.1 (22.1), RPSIS 19.3 (21.8), RThigh1 18.4 (22.4)
top_indexes_in_bin: [('117144', 48), ('118820', 48), ('116301', 47), ('119658', 47), ('117981', 47), ('117980', 46), ('115462', 46), ('118819', 46), ('157179', 46), ('118823', 46)]
Error by uncertainty decile (all / full / body-only, body-only share): D1 12.6/17.33/11.76 (0.85); D2 13.2/18.82/11.99 (0.82); D3 13.9/17.78/12.28 (0.70); D4 15.9/17.54/12.55 (0.34); D5 17.2/17.66/13.44 (0.12); D6 18.0/18.36/14.19 (0.08); D7 19.7/20.07/15.92 (0.10); D8 22.2/22.88/16.76 (0.12); D9 25.8/26.80/17.51 (0.11); D10 38.5/40.45/21.78 (0.11)

### lstm_mc_canon_s46 – per dataset (valid_only_unc)

| dataset | body-only | n frames | MPJPE | mean unc | ρ | nAUSE | Risk@10 | share of 10% most confident |
|---|---|---|---|---|---|---|---|---|
| dataset0 | False | 30480 | 31.74 | 0.000122 | 0.113 | 0.461 | 28.10 | 0.000 (overall 0.025) |
| dataset1 | True | 82980 | 13.87 | 3.15e-05 | 0.312 | 0.633 | 12.69 | 0.081 (overall 0.068) |
| dataset10 | False | 457620 | 24.91 | 9.32e-05 | 0.705 | 0.219 | 16.85 | 0.133 (overall 0.375) |
| dataset11 | False | 59220 | 18.87 | 9.18e-05 | 0.390 | 0.485 | 16.29 | 0.000 (overall 0.049) |
| dataset23 | False | 9420 | 40.56 | 0.000297 | 0.596 | 0.255 | 27.04 | 0.000 (overall 0.008) |
| dataset24 | False | 24060 | 17.18 | 5.72e-05 | 0.447 | 0.523 | 14.87 | 0.012 (overall 0.020) |
| dataset25 | True | 302100 | 14.22 | 2.91e-05 | 0.278 | 0.683 | 13.50 | 0.761 (overall 0.248) |
| dataset26 | True | 6000 | 18.76 | 3.52e-05 | 0.304 | 0.742 | 18.03 | 0.010 (overall 0.005) |
| dataset27 | False | 112080 | 24.12 | 0.000118 | 0.784 | 0.179 | 14.59 | 0.002 (overall 0.092) |
| dataset5 | False | 115500 | 15.30 | 5.73e-05 | 0.264 | 0.589 | 14.47 | 0.000 (overall 0.095) |
| dataset7 | True | 4620 | 23.30 | 7.63e-05 | 0.410 | 0.509 | 20.68 | 0.000 (overall 0.004) |
| dataset8 | False | 3060 | 24.04 | 0.000107 | 0.671 | 0.232 | 18.75 | 0.000 (overall 0.003) |
| dataset9 | True | 12600 | 22.35 | 6.37e-05 | 0.374 | 0.674 | 21.03 | 0.001 (overall 0.010) |

10% most confident: error 14.04 mm (overall 20.31); body-only share 0.853 (overall 0.335); frames above global p90 error: 15 {'dataset0': 12, 'dataset9': 3}
Highest-error landmarks in the bin: RWrist 29.2 (39.8), LWrist 27.2 (38.1), RElbow 26.9 (41.1), LPSIS 24.3 (23.5), RPSIS 23.6 (22.7), LElbow 23.5 (37.1), RMWrist 23.0 (36.1), RThigh1 21.9 (22.6), RMElbow 21.5 (38.3), LMWrist 21.4 (36.2)
top_indexes_in_bin: [('117981', 47), ('115463', 47), ('3239', 47), ('119659', 47), ('9384', 47), ('117980', 46), ('115462', 46), ('116301', 46), ('117141', 46), ('118820', 46)]
Error by uncertainty decile (all / full / body-only, body-only share): D1 14.0/16.13/13.68 (0.85); D2 14.5/18.27/13.69 (0.83); D3 15.0/17.30/14.01 (0.71); D4 16.5/17.59/14.14 (0.33); D5 17.3/17.62/14.65 (0.11); D6 18.1/18.29/15.52 (0.09); D7 19.8/20.11/16.66 (0.10); D8 22.4/23.00/17.63 (0.12); D9 26.0/26.97/18.57 (0.11); D10 39.6/41.60/23.28 (0.11)

### lstm_mc_canon_s47 – per dataset (valid_only_unc)

| dataset | body-only | n frames | MPJPE | mean unc | ρ | nAUSE | Risk@10 | share of 10% most confident |
|---|---|---|---|---|---|---|---|---|
| dataset0 | False | 30480 | 33.45 | 0.000126 | 0.235 | 0.344 | 27.64 | 0.000 (overall 0.025) |
| dataset1 | True | 82980 | 14.43 | 3.39e-05 | 0.197 | 0.827 | 14.26 | 0.101 (overall 0.068) |
| dataset10 | False | 457620 | 26.49 | 9.88e-05 | 0.696 | 0.235 | 18.32 | 0.128 (overall 0.375) |
| dataset11 | False | 59220 | 19.33 | 9.59e-05 | 0.424 | 0.427 | 16.77 | 0.000 (overall 0.049) |
| dataset23 | False | 9420 | 43.50 | 0.000309 | 0.664 | 0.229 | 26.42 | 0.000 (overall 0.008) |
| dataset24 | False | 24060 | 17.95 | 6.04e-05 | 0.560 | 0.432 | 14.69 | 0.012 (overall 0.020) |
| dataset25 | True | 302100 | 13.54 | 3.18e-05 | 0.477 | 0.448 | 11.99 | 0.748 (overall 0.248) |
| dataset26 | True | 6000 | 19.81 | 3.73e-05 | 0.231 | 0.855 | 20.30 | 0.009 (overall 0.005) |
| dataset27 | False | 112080 | 25.84 | 0.000122 | 0.800 | 0.169 | 15.67 | 0.002 (overall 0.092) |
| dataset5 | False | 115500 | 14.95 | 6.08e-05 | 0.556 | 0.281 | 12.48 | 0.000 (overall 0.095) |
| dataset7 | True | 4620 | 24.74 | 7.8e-05 | 0.354 | 0.553 | 22.15 | 0.000 (overall 0.004) |
| dataset8 | False | 3060 | 27.16 | 0.00011 | 0.773 | 0.142 | 18.09 | 0.000 (overall 0.003) |
| dataset9 | True | 12600 | 25.38 | 6.33e-05 | 0.244 | 0.808 | 25.83 | 0.001 (overall 0.010) |

10% most confident: error 13.45 mm (overall 21.05); body-only share 0.859 (overall 0.335); frames above global p90 error: 13 {'dataset9': 13}
Highest-error landmarks in the bin: RElbow 35.0 (46.2), RWrist 28.7 (40.9), RMElbow 28.3 (42.9), LMElbow 26.6 (39.5), LPSIS 24.2 (24.4), LElbow 23.8 (38.2), RMWrist 23.7 (37.6), RPSIS 22.7 (23.6), LWrist 22.1 (40.3), LThigh3 20.7 (23.1)
top_indexes_in_bin: [('117980', 47), ('119658', 47), ('115462', 47), ('117141', 47), ('117981', 47), ('118820', 47), ('157179', 46), ('157178', 46), ('117145', 46), ('157180', 46)]
Error by uncertainty decile (all / full / body-only, body-only share): D1 13.4/17.64/12.76 (0.86); D2 14.3/19.08/13.30 (0.83); D3 15.1/18.48/13.76 (0.71); D4 17.0/18.32/14.03 (0.32); D5 17.6/17.96/14.93 (0.10); D6 18.7/18.95/16.46 (0.09); D7 20.6/20.88/17.61 (0.10); D8 23.5/24.21/18.26 (0.11); D9 27.6/28.64/19.05 (0.11); D10 42.7/45.04/24.02 (0.11)

## Uncertainty = exact17_matched

| model | ρ global | ρ full | ρ body-only | nAUSE global / full / body-only | ρ within-dataset (pooled pct) | ρ within-dataset (w. mean) | ρ within-clip (mean) | ρ between-clip | ρ between-dataset | Risk@10/25/50/75/100 |
|---|---|---|---|---|---|---|---|---|---|---|
| lstm_mc | 0.684 | 0.583 | 0.513 | 0.257 / 0.315 / 0.389 | 0.559 | 0.559 | 0.418 | 0.771 | 0.846 | 12.89 / 13.03 / 14.11 / 15.49 / 19.10 |
| deep_ensemble | 0.617 | 0.598 | 0.217 | 0.277 / 0.320 / 0.550 | 0.409 | 0.409 | 0.207 | 0.739 | 0.951 | 12.24 / 12.61 / 13.11 / 14.12 / 17.34 |
| deep_ensemble_canon | 0.588 | 0.581 | 0.201 | 0.316 / 0.362 / 0.693 | 0.359 | 0.359 | 0.154 | 0.727 | 0.868 | 11.94 / 11.97 / 12.52 / 13.38 / 16.38 |
| lstm_mc_canon_s42 | 0.545 | 0.623 | 0.268 | 0.325 / 0.279 / 0.632 | 0.488 | 0.488 | 0.326 | 0.593 | 0.813 | 13.84 / 14.13 / 14.48 / 15.27 / 18.34 |
| lstm_mc_canon_s43 | 0.641 | 0.596 | 0.452 | 0.293 / 0.327 / 0.437 | 0.541 | 0.541 | 0.390 | 0.719 | 0.841 | 12.63 / 12.58 / 13.16 / 14.24 / 17.72 |
| lstm_mc_canon_s44 | 0.604 | 0.594 | 0.390 | 0.298 / 0.309 / 0.500 | 0.508 | 0.508 | 0.341 | 0.699 | 0.846 | 13.05 / 13.20 / 13.76 / 14.68 / 17.85 |
| lstm_mc_canon_s45 | 0.603 | 0.562 | 0.330 | 0.330 / 0.358 / 0.549 | 0.470 | 0.470 | 0.303 | 0.720 | 0.890 | 12.80 / 12.62 / 13.13 / 14.20 / 17.44 |
| lstm_mc_canon_s46 | 0.593 | 0.618 | 0.294 | 0.297 / 0.290 / 0.599 | 0.488 | 0.488 | 0.331 | 0.695 | 0.868 | 13.46 / 13.46 / 13.91 / 14.81 / 18.12 |
| lstm_mc_canon_s47 | 0.615 | 0.610 | 0.398 | 0.293 / 0.308 / 0.490 | 0.545 | 0.545 | 0.381 | 0.697 | 0.852 | 13.59 / 13.68 / 14.18 / 15.22 / 18.88 |

### lstm_mc – per dataset (exact17_matched)

| dataset | body-only | n frames | MPJPE | mean unc | ρ | nAUSE | Risk@10 | share of 10% most confident |
|---|---|---|---|---|---|---|---|---|
| dataset0 | False | 30480 | 30.99 | 0.000123 | 0.126 | 0.401 | 25.33 | 0.017 (overall 0.025) |
| dataset1 | True | 82980 | 12.21 | 4.18e-05 | 0.524 | 0.396 | 10.35 | 0.068 (overall 0.068) |
| dataset10 | False | 457620 | 22.83 | 8.47e-05 | 0.646 | 0.271 | 15.67 | 0.265 (overall 0.375) |
| dataset11 | False | 59220 | 16.71 | 9.01e-05 | 0.311 | 0.558 | 14.51 | 0.000 (overall 0.049) |
| dataset23 | False | 9420 | 44.06 | 0.000312 | 0.677 | 0.198 | 24.86 | 0.000 (overall 0.008) |
| dataset24 | False | 24060 | 17.08 | 5.57e-05 | 0.588 | 0.354 | 13.16 | 0.027 (overall 0.020) |
| dataset25 | True | 302100 | 12.78 | 3.88e-05 | 0.493 | 0.443 | 11.27 | 0.595 (overall 0.248) |
| dataset26 | True | 6000 | 21.06 | 4.68e-05 | 0.360 | 0.710 | 20.04 | 0.006 (overall 0.005) |
| dataset27 | False | 112080 | 23.51 | 0.000109 | 0.823 | 0.146 | 12.60 | 0.021 (overall 0.092) |
| dataset5 | False | 115500 | 16.21 | 5.81e-05 | 0.420 | 0.475 | 14.13 | 0.000 (overall 0.095) |
| dataset7 | True | 4620 | 30.55 | 9.8e-05 | 0.397 | 0.497 | 27.10 | 0.000 (overall 0.004) |
| dataset8 | False | 3060 | 27.09 | 0.000104 | 0.603 | 0.264 | 17.04 | 0.000 (overall 0.003) |
| dataset9 | True | 12600 | 27.79 | 8.54e-05 | 0.325 | 0.704 | 27.28 | 0.000 (overall 0.010) |

10% most confident: error 12.89 mm (overall 19.10); body-only share 0.670 (overall 0.335); frames above global p90 error: 78 {'dataset0': 53, 'dataset10': 11, 'dataset9': 9, 'dataset26': 5}
Highest-error landmarks in the bin: RElbow 32.3 (43.2), LElbow 28.2 (37.5), RWrist 27.6 (40.2), LWrist 27.2 (38.9), RMElbow 27.0 (39.3), RMWrist 25.2 (37.5), LMElbow 24.4 (36.6), LMWrist 22.0 (36.9), LThigh1 21.2 (23.6), LPSIS 19.8 (23.6)
top_indexes_in_bin: [('9430', 73), ('9385', 67), ('9384', 66), ('9394', 63), ('9395', 57), ('9383', 51), ('157181', 49), ('157180', 49), ('181807', 49), ('157177', 48)]
Error by uncertainty decile (all / full / body-only, body-only share): D1 12.9/15.66/11.52 (0.67); D2 13.0/15.76/11.86 (0.71); D3 13.6/15.93/12.14 (0.62); D4 14.7/16.55/12.50 (0.46); D5 16.4/17.25/13.04 (0.20); D6 17.5/17.87/14.05 (0.10); D7 18.2/18.55/15.32 (0.09); D8 20.6/21.13/17.43 (0.14); D9 24.1/25.12/19.70 (0.19); D10 40.0/42.81/24.80 (0.16)

### deep_ensemble – per dataset (exact17_matched)

| dataset | body-only | n frames | MPJPE | mean unc | ρ | nAUSE | Risk@10 | share of 10% most confident |
|---|---|---|---|---|---|---|---|---|
| dataset0 | False | 30480 | 28.32 | 0.00015 | 0.105 | 0.382 | 21.56 | 0.000 (overall 0.025) |
| dataset1 | True | 82980 | 12.70 | 1.07e-05 | 0.202 | 0.776 | 12.85 | 0.016 (overall 0.068) |
| dataset10 | False | 457620 | 20.02 | 4.32e-05 | 0.605 | 0.318 | 13.94 | 0.036 (overall 0.375) |
| dataset11 | False | 59220 | 15.01 | 2.55e-05 | 0.451 | 0.530 | 13.79 | 0.000 (overall 0.049) |
| dataset23 | False | 9420 | 39.18 | 0.000192 | 0.832 | 0.138 | 25.77 | 0.000 (overall 0.008) |
| dataset24 | False | 24060 | 15.67 | 1.71e-05 | 0.447 | 0.560 | 13.61 | 0.002 (overall 0.020) |
| dataset25 | True | 302100 | 12.86 | 7.94e-06 | 0.188 | 0.658 | 11.72 | 0.939 (overall 0.248) |
| dataset26 | True | 6000 | 18.73 | 1.53e-05 | 0.563 | 0.412 | 14.33 | 0.001 (overall 0.005) |
| dataset27 | False | 112080 | 20.82 | 4.45e-05 | 0.783 | 0.199 | 11.32 | 0.005 (overall 0.092) |
| dataset5 | False | 115500 | 13.69 | 1.55e-05 | 0.003 | 0.923 | 14.35 | 0.000 (overall 0.095) |
| dataset7 | True | 4620 | 27.29 | 4.77e-05 | 0.580 | 0.332 | 22.36 | 0.000 (overall 0.004) |
| dataset8 | False | 3060 | 23.37 | 4.74e-05 | 0.644 | 0.244 | 14.42 | 0.000 (overall 0.003) |
| dataset9 | True | 12600 | 25.98 | 4.81e-05 | 0.335 | 0.704 | 25.42 | 0.000 (overall 0.010) |

10% most confident: error 12.24 mm (overall 17.34); body-only share 0.957 (overall 0.335); frames above global p90 error: 1 {'dataset27': 1}
Highest-error landmarks in the bin: RElbow 29.9 (40.2), RWrist 26.0 (37.1), LElbow 24.2 (35.0), RMElbow 24.1 (37.3), LThigh1 22.6 (22.1), LWrist 22.5 (36.1), LPSIS 21.7 (22.0), RPSIS 21.6 (21.9), LMElbow 21.3 (34.1), LThigh2 20.2 (20.7)
top_indexes_in_bin: [('119755', 55), ('119868', 55), ('119927', 55), ('120296', 53), ('119889', 53), ('120391', 52), ('120157', 51), ('120226', 51), ('119805', 51), ('120301', 51)]
Error by uncertainty decile (all / full / body-only, body-only share): D1 12.2/12.78/12.21 (0.96); D2 12.9/13.17/12.83 (0.83); D3 12.8/13.73/12.42 (0.73); D4 13.5/14.50/12.46 (0.47); D5 14.1/14.04/14.77 (0.12); D6 14.8/14.63/20.47 (0.03); D7 16.5/16.30/24.63 (0.03); D8 18.2/17.85/24.73 (0.05); D9 21.1/20.69/25.10 (0.08); D10 37.2/37.42/32.67 (0.04)

### deep_ensemble_canon – per dataset (exact17_matched)

| dataset | body-only | n frames | MPJPE | mean unc | ρ | nAUSE | Risk@10 | share of 10% most confident |
|---|---|---|---|---|---|---|---|---|
| dataset0 | False | 30480 | 27.22 | 0.000147 | 0.067 | 0.419 | 20.60 | 0.000 (overall 0.025) |
| dataset1 | True | 82980 | 12.43 | 8.69e-06 | 0.279 | 0.719 | 11.85 | 0.013 (overall 0.068) |
| dataset10 | False | 457620 | 18.98 | 4.04e-05 | 0.563 | 0.376 | 14.29 | 0.041 (overall 0.375) |
| dataset11 | False | 59220 | 14.85 | 1.85e-05 | 0.733 | 0.252 | 10.73 | 0.000 (overall 0.049) |
| dataset23 | False | 9420 | 35.56 | 0.000186 | 0.744 | 0.175 | 23.50 | 0.000 (overall 0.008) |
| dataset24 | False | 24060 | 14.62 | 1.44e-05 | 0.458 | 0.600 | 13.38 | 0.008 (overall 0.020) |
| dataset25 | True | 302100 | 12.06 | 6.82e-06 | 0.073 | 0.918 | 12.40 | 0.932 (overall 0.248) |
| dataset26 | True | 6000 | 17.01 | 1.19e-05 | 0.277 | 0.773 | 16.73 | 0.005 (overall 0.005) |
| dataset27 | False | 112080 | 19.90 | 4.2e-05 | 0.766 | 0.233 | 11.82 | 0.002 (overall 0.092) |
| dataset5 | False | 115500 | 12.40 | 1.39e-05 | -0.214 | 1.08 | 13.66 | 0.000 (overall 0.095) |
| dataset7 | True | 4620 | 24.21 | 3.69e-05 | 0.431 | 0.520 | 22.38 | 0.000 (overall 0.004) |
| dataset8 | False | 3060 | 21.18 | 3.57e-05 | 0.666 | 0.296 | 14.81 | 0.000 (overall 0.003) |
| dataset9 | True | 12600 | 22.28 | 3.37e-05 | 0.352 | 0.710 | 21.97 | 0.000 (overall 0.010) |

10% most confident: error 11.94 mm (overall 16.38); body-only share 0.950 (overall 0.335); frames above global p90 error: 15 {'dataset27': 8, 'dataset10': 5, 'dataset26': 2}
Highest-error landmarks in the bin: RElbow 27.8 (39.3), RWrist 24.0 (35.1), LPSIS 23.2 (21.8), RMElbow 22.8 (36.1), LElbow 22.4 (33.6), LWrist 21.7 (34.7), RPSIS 21.3 (21.3), LMElbow 19.9 (32.9), LThigh1 19.8 (20.9), RMWrist 19.8 (31.8)
top_indexes_in_bin: [('119901', 55), ('119977', 53), ('120154', 52), ('117465', 51), ('119707', 50), ('115720', 50), ('119664', 50), ('116198', 50), ('115547', 50), ('120433', 49)]
Error by uncertainty decile (all / full / body-only, body-only share): D1 11.9/13.60/11.85 (0.95); D2 11.9/14.08/11.63 (0.90); D3 12.3/14.00/11.76 (0.76); D4 13.1/13.55/12.63 (0.49); D5 13.4/13.14/18.25 (0.05); D6 13.6/13.44/21.63 (0.02); D7 15.5/15.28/22.14 (0.03); D8 17.6/17.33/21.91 (0.06); D9 20.0/19.82/22.31 (0.06); D10 34.5/34.52/32.74 (0.02)

### lstm_mc_canon_s42 – per dataset (exact17_matched)

| dataset | body-only | n frames | MPJPE | mean unc | ρ | nAUSE | Risk@10 | share of 10% most confident |
|---|---|---|---|---|---|---|---|---|
| dataset0 | False | 30480 | 28.10 | 0.000119 | 0.262 | 0.289 | 19.86 | 0.028 (overall 0.025) |
| dataset1 | True | 82980 | 15.16 | 3.87e-05 | 0.266 | 0.692 | 13.77 | 0.068 (overall 0.068) |
| dataset10 | False | 457620 | 20.52 | 7.73e-05 | 0.680 | 0.237 | 12.90 | 0.323 (overall 0.375) |
| dataset11 | False | 59220 | 16.07 | 8.43e-05 | 0.345 | 0.545 | 13.17 | 0.000 (overall 0.049) |
| dataset23 | False | 9420 | 41.53 | 0.000302 | 0.726 | 0.164 | 22.37 | 0.000 (overall 0.008) |
| dataset24 | False | 24060 | 16.07 | 4.96e-05 | 0.518 | 0.475 | 13.27 | 0.037 (overall 0.020) |
| dataset25 | True | 302100 | 14.81 | 3.65e-05 | 0.184 | 0.759 | 14.10 | 0.504 (overall 0.248) |
| dataset26 | True | 6000 | 18.06 | 4.36e-05 | 0.374 | 0.664 | 16.54 | 0.007 (overall 0.005) |
| dataset27 | False | 112080 | 21.55 | 0.000106 | 0.803 | 0.170 | 11.66 | 0.031 (overall 0.092) |
| dataset5 | False | 115500 | 14.10 | 5.03e-05 | 0.497 | 0.386 | 12.21 | 0.000 (overall 0.095) |
| dataset7 | True | 4620 | 29.39 | 9.58e-05 | 0.246 | 0.652 | 27.90 | 0.000 (overall 0.004) |
| dataset8 | False | 3060 | 23.12 | 9.45e-05 | 0.697 | 0.207 | 14.63 | 0.000 (overall 0.003) |
| dataset9 | True | 12600 | 23.94 | 7.8e-05 | 0.436 | 0.607 | 22.05 | 0.000 (overall 0.010) |

10% most confident: error 13.84 mm (overall 18.34); body-only share 0.580 (overall 0.335); frames above global p90 error: 126 {'dataset1': 105, 'dataset10': 9, 'dataset9': 6, 'dataset26': 6}
Highest-error landmarks in the bin: RElbow 30.0 (41.7), RMElbow 27.0 (38.7), RWrist 26.1 (38.2), RMWrist 24.3 (35.9), LElbow 24.1 (36.7), LWrist 23.7 (37.4), LMElbow 22.6 (34.9), LMWrist 21.3 (34.1), LPSIS 20.2 (23.0), RThigh1 20.2 (22.2)
top_indexes_in_bin: [('9430', 86), ('9395', 85), ('9385', 84), ('9394', 82), ('9384', 81), ('9383', 77), ('9386', 64), ('9393', 62), ('9429', 51), ('9428', 50)]
Error by uncertainty decile (all / full / body-only, body-only share): D1 13.8/13.24/14.27 (0.58); D2 14.2/13.66/14.51 (0.68); D3 14.5/14.32/14.67 (0.59); D4 14.7/14.62/14.72 (0.48); D5 15.1/15.29/14.74 (0.27); D6 15.9/16.08/14.89 (0.14); D7 17.0/17.22/15.47 (0.11); D8 19.0/19.35/17.28 (0.15); D9 22.3/23.15/18.91 (0.19); D10 36.7/39.13/23.33 (0.16)

### lstm_mc_canon_s43 – per dataset (exact17_matched)

| dataset | body-only | n frames | MPJPE | mean unc | ρ | nAUSE | Risk@10 | share of 10% most confident |
|---|---|---|---|---|---|---|---|---|
| dataset0 | False | 30480 | 30.72 | 0.000124 | 0.249 | 0.336 | 25.25 | 0.025 (overall 0.025) |
| dataset1 | True | 82980 | 12.93 | 3.85e-05 | 0.393 | 0.523 | 11.35 | 0.053 (overall 0.068) |
| dataset10 | False | 457620 | 20.96 | 7.88e-05 | 0.651 | 0.290 | 14.20 | 0.327 (overall 0.375) |
| dataset11 | False | 59220 | 16.12 | 8.6e-05 | 0.434 | 0.473 | 13.31 | 0.000 (overall 0.049) |
| dataset23 | False | 9420 | 40.29 | 0.000283 | 0.540 | 0.311 | 22.03 | 0.000 (overall 0.008) |
| dataset24 | False | 24060 | 15.57 | 4.9e-05 | 0.560 | 0.400 | 12.07 | 0.036 (overall 0.020) |
| dataset25 | True | 302100 | 12.25 | 3.59e-05 | 0.396 | 0.522 | 10.88 | 0.515 (overall 0.248) |
| dataset26 | True | 6000 | 18.17 | 4.22e-05 | 0.371 | 0.627 | 16.94 | 0.006 (overall 0.005) |
| dataset27 | False | 112080 | 21.97 | 0.000104 | 0.813 | 0.157 | 11.43 | 0.037 (overall 0.092) |
| dataset5 | False | 115500 | 13.35 | 5.22e-05 | 0.478 | 0.394 | 11.50 | 0.000 (overall 0.095) |
| dataset7 | True | 4620 | 24.44 | 9.61e-05 | 0.425 | 0.424 | 21.62 | 0.000 (overall 0.004) |
| dataset8 | False | 3060 | 22.62 | 9.7e-05 | 0.662 | 0.261 | 16.97 | 0.000 (overall 0.003) |
| dataset9 | True | 12600 | 24.48 | 7.81e-05 | 0.425 | 0.641 | 23.49 | 0.000 (overall 0.010) |

10% most confident: error 12.63 mm (overall 17.72); body-only share 0.575 (overall 0.335); frames above global p90 error: 680 {'dataset0': 608, 'dataset10': 62, 'dataset9': 10}
Highest-error landmarks in the bin: RMElbow 29.9 (39.7), RElbow 29.7 (41.3), LMElbow 25.3 (35.5), RWrist 25.0 (36.2), LElbow 24.4 (36.3), LWrist 24.0 (36.8), RMWrist 23.8 (33.9), LMWrist 21.8 (34.2), LThigh1 20.5 (22.0), LThigh2 19.2 (20.9)
top_indexes_in_bin: [('9385', 83), ('9384', 83), ('9395', 83), ('9430', 82), ('9394', 78), ('9383', 74), ('9429', 69), ('9393', 64), ('9386', 62), ('157178', 50)]
Error by uncertainty decile (all / full / body-only, body-only share): D1 12.6/14.50/11.25 (0.58); D2 12.3/13.88/11.60 (0.68); D3 13.1/14.81/11.95 (0.61); D4 13.5/14.84/12.14 (0.50); D5 14.3/15.01/12.36 (0.27); D6 15.3/15.70/12.89 (0.13); D7 16.7/17.01/14.11 (0.11); D8 18.7/19.17/16.00 (0.13); D9 22.7/23.75/18.37 (0.19); D10 37.9/40.24/24.28 (0.15)

### lstm_mc_canon_s44 – per dataset (exact17_matched)

| dataset | body-only | n frames | MPJPE | mean unc | ρ | nAUSE | Risk@10 | share of 10% most confident |
|---|---|---|---|---|---|---|---|---|
| dataset0 | False | 30480 | 28.23 | 0.000109 | 0.226 | 0.319 | 20.89 | 0.027 (overall 0.025) |
| dataset1 | True | 82980 | 14.83 | 3.89e-05 | 0.184 | 0.755 | 14.25 | 0.047 (overall 0.068) |
| dataset10 | False | 457620 | 20.82 | 7.59e-05 | 0.667 | 0.261 | 14.07 | 0.341 (overall 0.375) |
| dataset11 | False | 59220 | 15.84 | 8.68e-05 | 0.341 | 0.546 | 13.55 | 0.000 (overall 0.049) |
| dataset23 | False | 9420 | 42.08 | 0.000286 | 0.667 | 0.220 | 24.66 | 0.000 (overall 0.008) |
| dataset24 | False | 24060 | 15.98 | 4.78e-05 | 0.560 | 0.426 | 12.70 | 0.036 (overall 0.020) |
| dataset25 | True | 302100 | 12.77 | 3.58e-05 | 0.325 | 0.605 | 11.61 | 0.506 (overall 0.248) |
| dataset26 | True | 6000 | 17.63 | 4.36e-05 | 0.337 | 0.693 | 16.56 | 0.006 (overall 0.005) |
| dataset27 | False | 112080 | 21.33 | 0.000105 | 0.811 | 0.160 | 11.65 | 0.035 (overall 0.092) |
| dataset5 | False | 115500 | 13.81 | 5.08e-05 | 0.440 | 0.439 | 12.32 | 0.000 (overall 0.095) |
| dataset7 | True | 4620 | 25.63 | 9.95e-05 | 0.523 | 0.358 | 22.52 | 0.000 (overall 0.004) |
| dataset8 | False | 3060 | 22.65 | 9.6e-05 | 0.785 | 0.145 | 13.50 | 0.000 (overall 0.003) |
| dataset9 | True | 12600 | 23.88 | 7.84e-05 | 0.387 | 0.661 | 22.56 | 0.001 (overall 0.010) |

10% most confident: error 13.05 mm (overall 17.85); body-only share 0.560 (overall 0.335); frames above global p90 error: 201 {'dataset1': 102, 'dataset10': 85, 'dataset9': 12, 'dataset0': 2}
Highest-error landmarks in the bin: RElbow 33.8 (41.4), RMWrist 32.2 (37.5), RWrist 31.7 (37.8), RMElbow 30.9 (38.0), LWrist 27.1 (36.5), LElbow 26.9 (34.8), LMElbow 26.5 (34.4), LMWrist 23.4 (33.9), RThigh1 18.9 (22.1), LPSIS 18.3 (21.8)
top_indexes_in_bin: [('9395', 86), ('9430', 84), ('9385', 82), ('9394', 78), ('9429', 77), ('9384', 76), ('9383', 71), ('9386', 60), ('9393', 51), ('157176', 50)]
Error by uncertainty decile (all / full / body-only, body-only share): D1 13.0/14.20/12.14 (0.56); D2 13.2/14.21/12.65 (0.68); D3 13.7/14.76/12.90 (0.59); D4 14.1/14.88/13.20 (0.49); D5 14.9/15.44/13.46 (0.30); D6 15.6/15.97/13.57 (0.15); D7 16.7/17.00/14.24 (0.11); D8 18.5/18.98/15.83 (0.14); D9 22.1/23.15/17.73 (0.19); D10 36.8/39.20/23.19 (0.15)

### lstm_mc_canon_s45 – per dataset (exact17_matched)

| dataset | body-only | n frames | MPJPE | mean unc | ρ | nAUSE | Risk@10 | share of 10% most confident |
|---|---|---|---|---|---|---|---|---|
| dataset0 | False | 30480 | 30.95 | 0.000105 | 0.131 | 0.440 | 26.65 | 0.024 (overall 0.025) |
| dataset1 | True | 82980 | 11.61 | 3.75e-05 | 0.243 | 0.670 | 11.08 | 0.082 (overall 0.068) |
| dataset10 | False | 457620 | 20.74 | 7.56e-05 | 0.595 | 0.328 | 14.76 | 0.335 (overall 0.375) |
| dataset11 | False | 59220 | 16.55 | 8.19e-05 | 0.348 | 0.570 | 13.31 | 0.000 (overall 0.049) |
| dataset23 | False | 9420 | 42.20 | 0.000285 | 0.707 | 0.159 | 25.34 | 0.000 (overall 0.008) |
| dataset24 | False | 24060 | 15.27 | 4.84e-05 | 0.557 | 0.410 | 11.91 | 0.035 (overall 0.020) |
| dataset25 | True | 302100 | 11.84 | 3.53e-05 | 0.288 | 0.636 | 10.89 | 0.477 (overall 0.248) |
| dataset26 | True | 6000 | 18.08 | 4.21e-05 | 0.362 | 0.696 | 17.13 | 0.007 (overall 0.005) |
| dataset27 | False | 112080 | 21.22 | 0.000104 | 0.805 | 0.164 | 11.70 | 0.038 (overall 0.092) |
| dataset5 | False | 115500 | 13.90 | 4.86e-05 | 0.410 | 0.520 | 11.96 | 0.000 (overall 0.095) |
| dataset7 | True | 4620 | 26.32 | 9.96e-05 | 0.211 | 0.670 | 24.78 | 0.000 (overall 0.004) |
| dataset8 | False | 3060 | 22.23 | 9.55e-05 | 0.670 | 0.252 | 15.98 | 0.001 (overall 0.003) |
| dataset9 | True | 12600 | 21.80 | 8.04e-05 | 0.515 | 0.500 | 18.59 | 0.000 (overall 0.010) |

10% most confident: error 12.80 mm (overall 17.44); body-only share 0.566 (overall 0.335); frames above global p90 error: 1421 {'dataset0': 1324, 'dataset10': 95, 'dataset26': 2}
Highest-error landmarks in the bin: RWrist 30.8 (39.4), RElbow 29.7 (40.2), RMWrist 28.7 (36.2), RMElbow 27.8 (37.8), LMElbow 25.4 (34.1), LWrist 25.4 (37.4), LMWrist 22.9 (33.6), LElbow 22.9 (34.6), LPSIS 19.5 (22.1), RThigh1 19.1 (22.4)
top_indexes_in_bin: [('9394', 83), ('9384', 80), ('9395', 79), ('9430', 78), ('9385', 77), ('9383', 74), ('9429', 59), ('9386', 56), ('9393', 52), ('9428', 51)]
Error by uncertainty decile (all / full / body-only, body-only share): D1 12.8/14.96/11.15 (0.57); D2 12.3/14.40/11.29 (0.67); D3 12.9/14.95/11.47 (0.58); D4 13.3/15.06/11.45 (0.49); D5 14.3/15.52/11.39 (0.30); D6 15.2/15.68/11.85 (0.14); D7 16.6/17.03/12.75 (0.11); D8 18.8/19.54/14.60 (0.15); D9 22.1/23.45/16.85 (0.20); D10 36.1/38.70/21.90 (0.15)

### lstm_mc_canon_s46 – per dataset (exact17_matched)

| dataset | body-only | n frames | MPJPE | mean unc | ρ | nAUSE | Risk@10 | share of 10% most confident |
|---|---|---|---|---|---|---|---|---|
| dataset0 | False | 30480 | 31.11 | 0.000111 | 0.134 | 0.374 | 24.17 | 0.027 (overall 0.025) |
| dataset1 | True | 82980 | 13.54 | 3.94e-05 | 0.386 | 0.523 | 11.95 | 0.042 (overall 0.068) |
| dataset10 | False | 457620 | 20.74 | 7.73e-05 | 0.675 | 0.246 | 13.47 | 0.327 (overall 0.375) |
| dataset11 | False | 59220 | 16.43 | 8.16e-05 | 0.437 | 0.471 | 13.33 | 0.000 (overall 0.049) |
| dataset23 | False | 9420 | 41.57 | 0.000301 | 0.559 | 0.293 | 23.94 | 0.000 (overall 0.008) |
| dataset24 | False | 24060 | 15.83 | 5.05e-05 | 0.511 | 0.476 | 12.88 | 0.037 (overall 0.020) |
| dataset25 | True | 302100 | 13.66 | 3.6e-05 | 0.213 | 0.731 | 12.95 | 0.523 (overall 0.248) |
| dataset26 | True | 6000 | 17.37 | 4.3e-05 | 0.383 | 0.640 | 16.09 | 0.007 (overall 0.005) |
| dataset27 | False | 112080 | 21.94 | 0.000105 | 0.798 | 0.168 | 12.21 | 0.036 (overall 0.092) |
| dataset5 | False | 115500 | 13.99 | 5.12e-05 | 0.350 | 0.477 | 12.43 | 0.000 (overall 0.095) |
| dataset7 | True | 4620 | 26.80 | 9.57e-05 | 0.531 | 0.359 | 22.19 | 0.000 (overall 0.004) |
| dataset8 | False | 3060 | 23.04 | 9.74e-05 | 0.654 | 0.245 | 15.74 | 0.000 (overall 0.003) |
| dataset9 | True | 12600 | 23.45 | 7.95e-05 | 0.422 | 0.602 | 21.09 | 0.001 (overall 0.010) |

10% most confident: error 13.46 mm (overall 18.12); body-only share 0.572 (overall 0.335); frames above global p90 error: 138 {'dataset0': 112, 'dataset10': 18, 'dataset9': 7, 'dataset27': 1}
Highest-error landmarks in the bin: RWrist 31.7 (39.8), RElbow 29.6 (41.1), LWrist 28.8 (38.1), RMWrist 27.4 (36.1), RMElbow 27.0 (38.3), LElbow 25.7 (37.1), LMWrist 24.8 (36.2), LMElbow 24.4 (37.1), LPSIS 21.7 (23.5), RPSIS 21.2 (22.7)
top_indexes_in_bin: [('9395', 83), ('9430', 83), ('9383', 81), ('9385', 80), ('9394', 79), ('9384', 78), ('9429', 69), ('9386', 61), ('9393', 59), ('138794', 49)]
Error by uncertainty decile (all / full / body-only, body-only share): D1 13.5/13.94/13.11 (0.57); D2 13.4/14.05/13.09 (0.69); D3 13.7/14.59/13.08 (0.59); D4 14.2/14.94/13.38 (0.48); D5 14.8/15.34/13.51 (0.28); D6 15.4/15.63/13.53 (0.13); D7 16.8/17.07/14.17 (0.10); D8 19.1/19.68/15.97 (0.16); D9 22.6/23.71/18.18 (0.20); D10 37.8/40.24/23.86 (0.15)

### lstm_mc_canon_s47 – per dataset (exact17_matched)

| dataset | body-only | n frames | MPJPE | mean unc | ρ | nAUSE | Risk@10 | share of 10% most confident |
|---|---|---|---|---|---|---|---|---|
| dataset0 | False | 30480 | 30.90 | 0.000116 | 0.392 | 0.222 | 21.21 | 0.028 (overall 0.025) |
| dataset1 | True | 82980 | 13.88 | 4.17e-05 | 0.327 | 0.660 | 13.03 | 0.070 (overall 0.068) |
| dataset10 | False | 457620 | 22.18 | 8.14e-05 | 0.652 | 0.266 | 14.88 | 0.331 (overall 0.375) |
| dataset11 | False | 59220 | 17.33 | 8.47e-05 | 0.437 | 0.475 | 14.75 | 0.000 (overall 0.049) |
| dataset23 | False | 9420 | 43.89 | 0.000294 | 0.627 | 0.224 | 23.43 | 0.000 (overall 0.008) |
| dataset24 | False | 24060 | 16.69 | 5.17e-05 | 0.577 | 0.420 | 12.86 | 0.038 (overall 0.020) |
| dataset25 | True | 302100 | 13.48 | 3.9e-05 | 0.355 | 0.557 | 12.07 | 0.503 (overall 0.248) |
| dataset26 | True | 6000 | 18.13 | 4.54e-05 | 0.322 | 0.733 | 17.68 | 0.006 (overall 0.005) |
| dataset27 | False | 112080 | 23.64 | 0.000108 | 0.809 | 0.170 | 13.40 | 0.023 (overall 0.092) |
| dataset5 | False | 115500 | 13.52 | 5.33e-05 | 0.639 | 0.226 | 10.81 | 0.000 (overall 0.095) |
| dataset7 | True | 4620 | 28.36 | 9.73e-05 | 0.424 | 0.474 | 23.89 | 0.000 (overall 0.004) |
| dataset8 | False | 3060 | 26.13 | 9.61e-05 | 0.741 | 0.175 | 14.79 | 0.000 (overall 0.003) |
| dataset9 | True | 12600 | 27.37 | 7.84e-05 | 0.297 | 0.744 | 27.26 | 0.000 (overall 0.010) |

10% most confident: error 13.59 mm (overall 18.88); body-only share 0.580 (overall 0.335); frames above global p90 error: 36 {'dataset10': 21, 'dataset9': 12, 'dataset1': 3}
Highest-error landmarks in the bin: RElbow 37.8 (46.2), RMElbow 32.9 (42.9), RWrist 31.0 (40.9), LMElbow 29.7 (39.5), RMWrist 27.8 (37.6), LElbow 27.2 (38.2), LWrist 25.7 (40.3), LMWrist 24.2 (36.0), LPSIS 21.5 (24.4), LThigh3 20.7 (23.1)
top_indexes_in_bin: [('9385', 87), ('9430', 85), ('9395', 80), ('9394', 77), ('9384', 75), ('9429', 75), ('9386', 66), ('9383', 64), ('9382', 52), ('157178', 50)]
Error by uncertainty decile (all / full / body-only, body-only share): D1 13.6/15.04/12.55 (0.58); D2 13.6/15.07/12.93 (0.69); D3 14.1/15.49/13.18 (0.60); D4 14.5/15.43/13.39 (0.48); D5 15.1/15.71/13.50 (0.26); D6 16.1/16.44/13.94 (0.13); D7 17.5/17.85/15.03 (0.11); D8 20.1/20.60/17.57 (0.15); D9 24.1/25.22/19.14 (0.19); D10 40.1/42.97/24.43 (0.16)

## Uncertainty = exact25_matched

| model | ρ global | ρ full | ρ body-only | nAUSE global / full / body-only | ρ within-dataset (pooled pct) | ρ within-dataset (w. mean) | ρ within-clip (mean) | ρ between-clip | ρ between-dataset | Risk@10/25/50/75/100 |
|---|---|---|---|---|---|---|---|---|---|---|
| lstm_mc | 0.783 | 0.634 | 0.513 | 0.166 / 0.288 / 0.389 | 0.592 | 0.592 | 0.417 | 0.868 | 0.879 | 12.19 / 12.88 / 15.65 / 17.88 / 22.68 |
| deep_ensemble | 0.827 | 0.717 | 0.217 | 0.143 / 0.245 / 0.550 | 0.485 | 0.485 | 0.212 | 0.900 | 0.890 | 12.23 / 12.53 / 14.33 / 16.42 / 20.86 |
| deep_ensemble_canon | 0.805 | 0.684 | 0.201 | 0.169 / 0.290 / 0.693 | 0.410 | 0.410 | 0.128 | 0.902 | 0.956 | 11.84 / 11.75 / 13.88 / 15.65 / 19.80 |
| lstm_mc_canon_s42 | 0.717 | 0.647 | 0.268 | 0.204 / 0.262 / 0.632 | 0.498 | 0.498 | 0.303 | 0.854 | 0.901 | 14.38 / 14.91 / 16.34 / 17.94 / 22.04 |
| lstm_mc_canon_s43 | 0.782 | 0.651 | 0.452 | 0.173 / 0.279 / 0.437 | 0.570 | 0.570 | 0.389 | 0.881 | 0.912 | 11.98 / 12.61 / 14.74 / 16.72 / 21.26 |
| lstm_mc_canon_s44 | 0.740 | 0.617 | 0.390 | 0.206 / 0.313 / 0.500 | 0.525 | 0.525 | 0.320 | 0.861 | 0.907 | 13.01 / 13.70 / 15.50 / 17.26 / 21.45 |
| lstm_mc_canon_s45 | 0.757 | 0.629 | 0.330 | 0.200 / 0.311 / 0.549 | 0.510 | 0.510 | 0.296 | 0.880 | 0.896 | 11.92 / 12.48 / 14.60 / 16.69 / 20.99 |
| lstm_mc_canon_s46 | 0.752 | 0.652 | 0.294 | 0.195 / 0.279 / 0.599 | 0.502 | 0.502 | 0.313 | 0.884 | 0.918 | 13.51 / 13.92 / 15.73 / 17.60 / 21.92 |
| lstm_mc_canon_s47 | 0.762 | 0.654 | 0.398 | 0.185 / 0.290 / 0.490 | 0.565 | 0.565 | 0.381 | 0.876 | 0.918 | 13.27 / 13.89 / 15.97 / 18.08 / 22.92 |

### lstm_mc – per dataset (exact25_matched)

| dataset | body-only | n frames | MPJPE | mean unc | ρ | nAUSE | Risk@10 | share of 10% most confident |
|---|---|---|---|---|---|---|---|---|
| dataset0 | False | 30480 | 35.35 | 0.000166 | 0.329 | 0.273 | 27.50 | 0.000 (overall 0.025) |
| dataset1 | True | 82980 | 12.21 | 4.18e-05 | 0.524 | 0.396 | 10.35 | 0.106 (overall 0.068) |
| dataset10 | False | 457620 | 29.76 | 0.000131 | 0.732 | 0.197 | 19.42 | 0.094 (overall 0.375) |
| dataset11 | False | 59220 | 20.13 | 0.000126 | 0.426 | 0.451 | 17.33 | 0.000 (overall 0.049) |
| dataset23 | False | 9420 | 47.76 | 0.000395 | 0.608 | 0.263 | 31.75 | 0.000 (overall 0.008) |
| dataset24 | False | 24060 | 19.58 | 7.88e-05 | 0.619 | 0.321 | 15.85 | 0.005 (overall 0.020) |
| dataset25 | True | 302100 | 12.78 | 3.88e-05 | 0.493 | 0.443 | 11.27 | 0.785 (overall 0.248) |
| dataset26 | True | 6000 | 21.06 | 4.68e-05 | 0.360 | 0.710 | 20.04 | 0.009 (overall 0.005) |
| dataset27 | False | 112080 | 28.05 | 0.000156 | 0.801 | 0.178 | 16.92 | 0.001 (overall 0.092) |
| dataset5 | False | 115500 | 18.31 | 8.52e-05 | 0.337 | 0.554 | 16.69 | 0.000 (overall 0.095) |
| dataset7 | True | 4620 | 30.55 | 9.8e-05 | 0.397 | 0.497 | 27.10 | 0.000 (overall 0.004) |
| dataset8 | False | 3060 | 32.63 | 0.000153 | 0.743 | 0.149 | 21.31 | 0.000 (overall 0.003) |
| dataset9 | True | 12600 | 27.79 | 8.54e-05 | 0.325 | 0.704 | 27.28 | 0.000 (overall 0.010) |

10% most confident: error 12.19 mm (overall 22.68); body-only share 0.900 (overall 0.335); frames above global p90 error: 3 {'dataset9': 3}
Highest-error landmarks in the bin: RElbow 28.8 (43.2), LElbow 27.5 (37.5), LWrist 24.5 (38.9), RWrist 24.5 (40.2), RMElbow 23.2 (39.3), RMWrist 21.7 (37.5), LMElbow 21.2 (36.6), LThigh1 20.5 (23.6), LPSIS 19.5 (23.6), RPSIS 19.2 (23.7)
top_indexes_in_bin: [('115462', 46), ('117142', 46), ('119658', 46), ('115463', 46), ('117144', 46), ('117141', 45), ('119659', 45), ('157181', 45), ('118820', 45), ('116303', 45)]
Error by uncertainty decile (all / full / body-only, body-only share): D1 12.2/17.73/11.58 (0.90); D2 13.0/19.49/11.99 (0.86); D3 14.6/20.11/12.41 (0.72); D4 18.4/20.33/13.41 (0.28); D5 20.1/20.57/15.28 (0.10); D6 20.6/20.97/16.83 (0.08); D7 22.5/22.89/18.51 (0.09); D8 26.4/27.20/19.84 (0.11); D9 31.2/32.41/20.16 (0.10); D10 47.8/50.40/26.60 (0.11)

### deep_ensemble – per dataset (exact25_matched)

| dataset | body-only | n frames | MPJPE | mean unc | ρ | nAUSE | Risk@10 | share of 10% most confident |
|---|---|---|---|---|---|---|---|---|
| dataset0 | False | 30480 | 31.92 | 0.000226 | 0.214 | 0.314 | 23.66 | 0.000 (overall 0.025) |
| dataset1 | True | 82980 | 12.70 | 1.07e-05 | 0.202 | 0.776 | 12.85 | 0.018 (overall 0.068) |
| dataset10 | False | 457620 | 26.94 | 6.77e-05 | 0.752 | 0.199 | 17.73 | 0.000 (overall 0.375) |
| dataset11 | False | 59220 | 18.12 | 3.37e-05 | 0.415 | 0.431 | 16.02 | 0.000 (overall 0.049) |
| dataset23 | False | 9420 | 40.26 | 0.000261 | 0.798 | 0.159 | 30.20 | 0.000 (overall 0.008) |
| dataset24 | False | 24060 | 17.65 | 2.33e-05 | 0.465 | 0.502 | 15.18 | 0.000 (overall 0.020) |
| dataset25 | True | 302100 | 12.86 | 7.94e-06 | 0.188 | 0.658 | 11.72 | 0.980 (overall 0.248) |
| dataset26 | True | 6000 | 18.73 | 1.53e-05 | 0.563 | 0.412 | 14.33 | 0.001 (overall 0.005) |
| dataset27 | False | 112080 | 25.06 | 6.31e-05 | 0.766 | 0.214 | 15.27 | 0.000 (overall 0.092) |
| dataset5 | False | 115500 | 16.14 | 2.08e-05 | 0.223 | 0.691 | 15.87 | 0.000 (overall 0.095) |
| dataset7 | True | 4620 | 27.29 | 4.77e-05 | 0.580 | 0.332 | 22.36 | 0.000 (overall 0.004) |
| dataset8 | False | 3060 | 28.01 | 6.19e-05 | 0.691 | 0.193 | 19.61 | 0.000 (overall 0.003) |
| dataset9 | True | 12600 | 25.98 | 4.81e-05 | 0.335 | 0.704 | 25.42 | 0.000 (overall 0.010) |

10% most confident: error 12.23 mm (overall 20.86); body-only share 1.000 (overall 0.335); frames above global p90 error: 0 {}
Highest-error landmarks in the bin: LThigh1 22.8 (22.1), LPSIS 22.1 (22.0), RPSIS 22.0 (21.9), LThigh2 20.3 (20.7), LThigh3 19.0 (21.5), R5meta 18.1 (19.6), LKnee 16.5 (17.8), LMKnee 16.2 (19.0), RToe 15.3 (20.3), RThigh1 15.2 (21.0)
top_indexes_in_bin: [('119889', 56), ('119755', 55), ('119868', 55), ('119805', 55), ('119927', 55), ('120157', 54), ('120301', 54), ('120296', 53), ('120391', 52), ('120226', 51)]
Error by uncertainty decile (all / full / body-only, body-only share): D1 12.2/–/12.23 (1.00); D2 12.8/16.43/12.80 (0.99); D3 12.8/16.21/12.30 (0.87); D4 16.5/17.35/14.14 (0.27); D5 17.3/17.16/22.66 (0.02); D6 19.1/18.92/25.50 (0.03); D7 21.4/21.19/24.46 (0.06); D8 23.0/22.89/25.11 (0.05); D9 28.4/28.38/28.05 (0.05); D10 45.0/45.04/44.20 (0.01)

### deep_ensemble_canon – per dataset (exact25_matched)

| dataset | body-only | n frames | MPJPE | mean unc | ρ | nAUSE | Risk@10 | share of 10% most confident |
|---|---|---|---|---|---|---|---|---|
| dataset0 | False | 30480 | 30.84 | 0.000188 | 0.108 | 0.402 | 24.23 | 0.000 (overall 0.025) |
| dataset1 | True | 82980 | 12.43 | 8.69e-06 | 0.279 | 0.719 | 11.85 | 0.014 (overall 0.068) |
| dataset10 | False | 457620 | 25.66 | 6.43e-05 | 0.714 | 0.236 | 17.42 | 0.000 (overall 0.375) |
| dataset11 | False | 59220 | 18.01 | 2.76e-05 | 0.517 | 0.400 | 15.65 | 0.000 (overall 0.049) |
| dataset23 | False | 9420 | 37.83 | 0.000266 | 0.704 | 0.215 | 28.64 | 0.000 (overall 0.008) |
| dataset24 | False | 24060 | 16.57 | 2.27e-05 | 0.413 | 0.603 | 15.31 | 0.000 (overall 0.020) |
| dataset25 | True | 302100 | 12.06 | 6.82e-06 | 0.073 | 0.918 | 12.40 | 0.981 (overall 0.248) |
| dataset26 | True | 6000 | 17.01 | 1.19e-05 | 0.277 | 0.773 | 16.73 | 0.005 (overall 0.005) |
| dataset27 | False | 112080 | 23.94 | 6.23e-05 | 0.713 | 0.285 | 16.12 | 0.000 (overall 0.092) |
| dataset5 | False | 115500 | 14.81 | 2.26e-05 | -0.104 | 0.995 | 15.77 | 0.000 (overall 0.095) |
| dataset7 | True | 4620 | 24.21 | 3.69e-05 | 0.431 | 0.520 | 22.38 | 0.000 (overall 0.004) |
| dataset8 | False | 3060 | 25.94 | 5.96e-05 | 0.722 | 0.256 | 19.97 | 0.000 (overall 0.003) |
| dataset9 | True | 12600 | 22.28 | 3.37e-05 | 0.352 | 0.710 | 21.97 | 0.000 (overall 0.010) |

10% most confident: error 11.84 mm (overall 19.80); body-only share 1.000 (overall 0.335); frames above global p90 error: 0 {}
Highest-error landmarks in the bin: LPSIS 23.7 (21.8), RPSIS 21.8 (21.3), LThigh1 19.9 (20.9), LThigh3 19.5 (21.0), LThigh2 19.1 (19.6), RThigh1 18.5 (20.8), RThigh2 16.8 (19.8), R5meta 16.4 (18.5), RThigh3 16.1 (20.0), LMKnee 14.3 (17.8)
top_indexes_in_bin: [('119901', 57), ('119977', 56), ('120154', 53), ('117465', 53), ('119664', 52), ('115720', 51), ('120393', 51), ('116227', 51), ('116198', 51), ('120398', 51)]
Error by uncertainty decile (all / full / body-only, body-only share): D1 11.8/–/11.84 (1.00); D2 11.6/16.12/11.63 (1.00); D3 12.1/16.04/12.00 (0.98); D4 16.8/16.95/16.34 (0.20); D5 17.0/16.84/22.22 (0.03); D6 17.5/17.41/21.77 (0.03); D7 19.5/19.40/21.59 (0.03); D8 22.9/22.91/22.66 (0.04); D9 26.9/26.90/28.90 (0.02); D10 41.7/41.72/43.01 (0.00)

### lstm_mc_canon_s42 – per dataset (exact25_matched)

| dataset | body-only | n frames | MPJPE | mean unc | ρ | nAUSE | Risk@10 | share of 10% most confident |
|---|---|---|---|---|---|---|---|---|
| dataset0 | False | 30480 | 33.36 | 0.000161 | 0.452 | 0.192 | 22.96 | 0.000 (overall 0.025) |
| dataset1 | True | 82980 | 15.16 | 3.87e-05 | 0.266 | 0.692 | 13.77 | 0.114 (overall 0.068) |
| dataset10 | False | 457620 | 27.46 | 0.00012 | 0.745 | 0.183 | 17.00 | 0.110 (overall 0.375) |
| dataset11 | False | 59220 | 19.82 | 0.000119 | 0.397 | 0.458 | 17.33 | 0.000 (overall 0.049) |
| dataset23 | False | 9420 | 46.11 | 0.000384 | 0.687 | 0.171 | 29.73 | 0.000 (overall 0.008) |
| dataset24 | False | 24060 | 18.43 | 7.18e-05 | 0.575 | 0.404 | 15.35 | 0.007 (overall 0.020) |
| dataset25 | True | 302100 | 14.81 | 3.65e-05 | 0.184 | 0.759 | 14.10 | 0.757 (overall 0.248) |
| dataset26 | True | 6000 | 18.06 | 4.36e-05 | 0.374 | 0.664 | 16.54 | 0.010 (overall 0.005) |
| dataset27 | False | 112080 | 26.06 | 0.000152 | 0.781 | 0.189 | 16.12 | 0.001 (overall 0.092) |
| dataset5 | False | 115500 | 16.97 | 7.79e-05 | 0.278 | 0.547 | 15.60 | 0.000 (overall 0.095) |
| dataset7 | True | 4620 | 29.39 | 9.58e-05 | 0.246 | 0.652 | 27.90 | 0.000 (overall 0.004) |
| dataset8 | False | 3060 | 28.04 | 0.000143 | 0.725 | 0.182 | 20.54 | 0.000 (overall 0.003) |
| dataset9 | True | 12600 | 23.94 | 7.8e-05 | 0.436 | 0.607 | 22.05 | 0.001 (overall 0.010) |

10% most confident: error 14.38 mm (overall 22.04); body-only share 0.882 (overall 0.335); frames above global p90 error: 3 {'dataset9': 3}
Highest-error landmarks in the bin: RElbow 26.0 (41.7), RWrist 24.4 (38.2), LPSIS 21.0 (23.0), RThigh1 20.7 (22.2), RThigh2 20.3 (21.8), LWrist 20.1 (37.4), RThigh3 19.6 (22.1), RPSIS 19.3 (22.3), R5meta 19.3 (21.0), RMElbow 19.1 (38.7)
top_indexes_in_bin: [('115463', 48), ('116301', 47), ('115462', 47), ('119658', 47), ('118820', 47), ('119659', 47), ('118819', 46), ('117980', 46), ('157177', 46), ('117141', 46)]
Error by uncertainty decile (all / full / body-only, body-only share): D1 14.4/14.61/14.35 (0.88); D2 15.1/17.75/14.59 (0.84); D3 15.8/18.45/14.72 (0.71); D4 17.5/18.75/14.82 (0.31); D5 18.9/19.29/15.48 (0.11); D6 19.6/19.85/16.71 (0.08); D7 21.3/21.63/18.12 (0.09); D8 24.8/25.53/19.08 (0.11); D9 28.6/29.68/19.44 (0.11); D10 44.4/46.68/24.84 (0.10)

### lstm_mc_canon_s43 – per dataset (exact25_matched)

| dataset | body-only | n frames | MPJPE | mean unc | ρ | nAUSE | Risk@10 | share of 10% most confident |
|---|---|---|---|---|---|---|---|---|
| dataset0 | False | 30480 | 33.98 | 0.000162 | 0.401 | 0.275 | 27.02 | 0.000 (overall 0.025) |
| dataset1 | True | 82980 | 12.93 | 3.85e-05 | 0.393 | 0.523 | 11.35 | 0.096 (overall 0.068) |
| dataset10 | False | 457620 | 27.63 | 0.000124 | 0.751 | 0.189 | 17.74 | 0.112 (overall 0.375) |
| dataset11 | False | 59220 | 19.66 | 0.000119 | 0.435 | 0.406 | 17.56 | 0.000 (overall 0.049) |
| dataset23 | False | 9420 | 44.76 | 0.000362 | 0.571 | 0.304 | 28.40 | 0.000 (overall 0.008) |
| dataset24 | False | 24060 | 17.90 | 7.27e-05 | 0.604 | 0.356 | 14.27 | 0.005 (overall 0.020) |
| dataset25 | True | 302100 | 12.25 | 3.59e-05 | 0.396 | 0.522 | 10.88 | 0.775 (overall 0.248) |
| dataset26 | True | 6000 | 18.17 | 4.22e-05 | 0.371 | 0.627 | 16.94 | 0.010 (overall 0.005) |
| dataset27 | False | 112080 | 26.58 | 0.000151 | 0.781 | 0.193 | 16.40 | 0.001 (overall 0.092) |
| dataset5 | False | 115500 | 16.17 | 7.83e-05 | 0.371 | 0.472 | 14.64 | 0.000 (overall 0.095) |
| dataset7 | True | 4620 | 24.44 | 9.61e-05 | 0.425 | 0.424 | 21.62 | 0.000 (overall 0.004) |
| dataset8 | False | 3060 | 28.61 | 0.000145 | 0.733 | 0.189 | 21.85 | 0.000 (overall 0.003) |
| dataset9 | True | 12600 | 24.48 | 7.81e-05 | 0.425 | 0.641 | 23.49 | 0.001 (overall 0.010) |

10% most confident: error 11.98 mm (overall 21.26); body-only share 0.882 (overall 0.335); frames above global p90 error: 0 {}
Highest-error landmarks in the bin: RMElbow 26.0 (39.7), RElbow 25.4 (41.3), RWrist 21.8 (36.2), LMElbow 21.3 (35.5), LThigh1 20.2 (22.0), LWrist 19.9 (36.8), RMWrist 19.7 (33.9), LThigh2 19.2 (20.9), LMWrist 18.8 (34.2), RPSIS 18.6 (21.8)
top_indexes_in_bin: [('117980', 48), ('119658', 48), ('117142', 48), ('119659', 48), ('116301', 47), ('115462', 47), ('118823', 47), ('116302', 47), ('118820', 47), ('115463', 47)]
Error by uncertainty decile (all / full / body-only, body-only share): D1 12.0/16.61/11.35 (0.88); D2 12.7/18.13/11.81 (0.85); D3 13.9/18.62/12.13 (0.72); D4 16.8/18.75/12.60 (0.32); D5 18.3/18.73/14.09 (0.10); D6 19.0/19.34/15.48 (0.08); D7 20.9/21.25/16.95 (0.09); D8 24.6/25.29/18.33 (0.11); D9 29.3/30.32/19.82 (0.10); D10 45.2/47.31/26.02 (0.10)

### lstm_mc_canon_s44 – per dataset (exact25_matched)

| dataset | body-only | n frames | MPJPE | mean unc | ρ | nAUSE | Risk@10 | share of 10% most confident |
|---|---|---|---|---|---|---|---|---|
| dataset0 | False | 30480 | 32.60 | 0.00015 | 0.255 | 0.340 | 26.71 | 0.000 (overall 0.025) |
| dataset1 | True | 82980 | 14.83 | 3.89e-05 | 0.184 | 0.755 | 14.25 | 0.094 (overall 0.068) |
| dataset10 | False | 457620 | 27.73 | 0.000121 | 0.726 | 0.213 | 18.86 | 0.120 (overall 0.375) |
| dataset11 | False | 59220 | 19.09 | 0.00012 | 0.392 | 0.471 | 16.94 | 0.000 (overall 0.049) |
| dataset23 | False | 9420 | 45.97 | 0.000363 | 0.633 | 0.231 | 29.18 | 0.000 (overall 0.008) |
| dataset24 | False | 24060 | 18.01 | 7.03e-05 | 0.632 | 0.344 | 14.58 | 0.009 (overall 0.020) |
| dataset25 | True | 302100 | 12.77 | 3.58e-05 | 0.325 | 0.605 | 11.61 | 0.766 (overall 0.248) |
| dataset26 | True | 6000 | 17.63 | 4.36e-05 | 0.337 | 0.693 | 16.56 | 0.009 (overall 0.005) |
| dataset27 | False | 112080 | 25.56 | 0.000151 | 0.785 | 0.187 | 15.85 | 0.001 (overall 0.092) |
| dataset5 | False | 115500 | 16.58 | 7.48e-05 | 0.367 | 0.481 | 15.05 | 0.000 (overall 0.095) |
| dataset7 | True | 4620 | 25.63 | 9.95e-05 | 0.523 | 0.358 | 22.52 | 0.000 (overall 0.004) |
| dataset8 | False | 3060 | 28.05 | 0.000139 | 0.781 | 0.155 | 20.31 | 0.000 (overall 0.003) |
| dataset9 | True | 12600 | 23.88 | 7.84e-05 | 0.387 | 0.661 | 22.56 | 0.001 (overall 0.010) |

10% most confident: error 13.01 mm (overall 21.45); body-only share 0.870 (overall 0.335); frames above global p90 error: 4 {'dataset9': 4}
Highest-error landmarks in the bin: RElbow 33.3 (41.4), RWrist 30.7 (37.8), RMWrist 29.0 (37.5), RMElbow 25.8 (38.0), LWrist 24.8 (36.5), LElbow 24.7 (34.8), LMElbow 22.9 (34.4), LMWrist 20.1 (33.9), RThigh1 18.4 (22.1), LPSIS 17.8 (21.8)
top_indexes_in_bin: [('117141', 48), ('118820', 48), ('119659', 48), ('115462', 47), ('117980', 47), ('118819', 47), ('119658', 47), ('117142', 47), ('116301', 46), ('157177', 46)]
Error by uncertainty decile (all / full / body-only, body-only share): D1 13.0/17.69/12.30 (0.87); D2 14.0/19.44/12.80 (0.82); D3 14.9/19.17/13.19 (0.72); D4 17.1/18.96/13.51 (0.34); D5 18.5/19.05/14.20 (0.11); D6 19.2/19.62/15.22 (0.09); D7 21.0/21.43/16.71 (0.09); D8 24.3/25.13/17.78 (0.11); D9 28.7/29.78/19.06 (0.10); D10 43.7/45.80/24.90 (0.10)

### lstm_mc_canon_s45 – per dataset (exact25_matched)

| dataset | body-only | n frames | MPJPE | mean unc | ρ | nAUSE | Risk@10 | share of 10% most confident |
|---|---|---|---|---|---|---|---|---|
| dataset0 | False | 30480 | 35.26 | 0.000146 | 0.284 | 0.331 | 29.33 | 0.000 (overall 0.025) |
| dataset1 | True | 82980 | 11.61 | 3.75e-05 | 0.243 | 0.670 | 11.08 | 0.123 (overall 0.068) |
| dataset10 | False | 457620 | 27.61 | 0.000123 | 0.708 | 0.219 | 18.33 | 0.113 (overall 0.375) |
| dataset11 | False | 59220 | 19.75 | 0.000114 | 0.382 | 0.469 | 17.11 | 0.000 (overall 0.049) |
| dataset23 | False | 9420 | 45.33 | 0.000359 | 0.702 | 0.143 | 30.62 | 0.000 (overall 0.008) |
| dataset24 | False | 24060 | 17.70 | 7.27e-05 | 0.601 | 0.371 | 14.28 | 0.008 (overall 0.020) |
| dataset25 | True | 302100 | 11.84 | 3.53e-05 | 0.288 | 0.636 | 10.89 | 0.743 (overall 0.248) |
| dataset26 | True | 6000 | 18.08 | 4.21e-05 | 0.362 | 0.696 | 17.13 | 0.010 (overall 0.005) |
| dataset27 | False | 112080 | 25.76 | 0.00015 | 0.773 | 0.193 | 16.25 | 0.002 (overall 0.092) |
| dataset5 | False | 115500 | 16.09 | 7.26e-05 | 0.348 | 0.511 | 14.41 | 0.000 (overall 0.095) |
| dataset7 | True | 4620 | 26.32 | 9.96e-05 | 0.211 | 0.670 | 24.78 | 0.000 (overall 0.004) |
| dataset8 | False | 3060 | 27.36 | 0.000137 | 0.708 | 0.203 | 20.37 | 0.000 (overall 0.003) |
| dataset9 | True | 12600 | 21.80 | 8.04e-05 | 0.515 | 0.500 | 18.59 | 0.001 (overall 0.010) |

10% most confident: error 11.92 mm (overall 20.99); body-only share 0.877 (overall 0.335); frames above global p90 error: 0 {}
Highest-error landmarks in the bin: RWrist 29.4 (39.4), RElbow 26.1 (40.2), RMWrist 24.7 (36.2), RMElbow 21.6 (37.8), LMElbow 21.1 (34.1), LPSIS 20.3 (22.1), LMWrist 20.0 (33.6), LWrist 19.9 (37.4), RPSIS 19.4 (21.8), RThigh1 18.3 (22.4)
top_indexes_in_bin: [('119658', 48), ('117144', 48), ('117981', 48), ('118820', 48), ('115462', 47), ('117980', 47), ('116301', 47), ('119659', 47), ('118819', 46), ('118823', 46)]
Error by uncertainty decile (all / full / body-only, body-only share): D1 11.9/17.00/11.21 (0.88); D2 12.6/19.10/11.37 (0.84); D3 13.7/19.13/11.45 (0.71); D4 16.5/18.80/11.61 (0.32); D5 18.3/18.95/12.79 (0.11); D6 19.1/19.51/13.80 (0.08); D7 21.3/21.89/15.96 (0.10); D8 24.6/25.60/16.83 (0.11); D9 28.8/30.08/17.86 (0.10); D10 43.2/45.29/23.73 (0.10)

### lstm_mc_canon_s46 – per dataset (exact25_matched)

| dataset | body-only | n frames | MPJPE | mean unc | ρ | nAUSE | Risk@10 | share of 10% most confident |
|---|---|---|---|---|---|---|---|---|
| dataset0 | False | 30480 | 34.99 | 0.000155 | 0.192 | 0.344 | 28.04 | 0.000 (overall 0.025) |
| dataset1 | True | 82980 | 13.54 | 3.94e-05 | 0.386 | 0.523 | 11.95 | 0.084 (overall 0.068) |
| dataset10 | False | 457620 | 27.95 | 0.000122 | 0.735 | 0.194 | 17.84 | 0.112 (overall 0.375) |
| dataset11 | False | 59220 | 20.74 | 0.000115 | 0.427 | 0.473 | 17.92 | 0.000 (overall 0.049) |
| dataset23 | False | 9420 | 45.00 | 0.000369 | 0.573 | 0.282 | 29.62 | 0.000 (overall 0.008) |
| dataset24 | False | 24060 | 18.11 | 7.37e-05 | 0.534 | 0.420 | 15.38 | 0.008 (overall 0.020) |
| dataset25 | True | 302100 | 13.66 | 3.6e-05 | 0.213 | 0.731 | 12.95 | 0.782 (overall 0.248) |
| dataset26 | True | 6000 | 17.37 | 4.3e-05 | 0.383 | 0.640 | 16.09 | 0.010 (overall 0.005) |
| dataset27 | False | 112080 | 26.44 | 0.000151 | 0.784 | 0.188 | 16.39 | 0.002 (overall 0.092) |
| dataset5 | False | 115500 | 17.07 | 7.5e-05 | 0.256 | 0.612 | 16.19 | 0.000 (overall 0.095) |
| dataset7 | True | 4620 | 26.80 | 9.57e-05 | 0.531 | 0.359 | 22.19 | 0.000 (overall 0.004) |
| dataset8 | False | 3060 | 27.67 | 0.000141 | 0.720 | 0.180 | 20.23 | 0.000 (overall 0.003) |
| dataset9 | True | 12600 | 23.45 | 7.95e-05 | 0.422 | 0.602 | 21.09 | 0.001 (overall 0.010) |

10% most confident: error 13.51 mm (overall 21.92); body-only share 0.877 (overall 0.335); frames above global p90 error: 0 {}
Highest-error landmarks in the bin: RWrist 28.8 (39.8), LWrist 26.9 (38.1), RElbow 26.1 (41.1), LPSIS 24.7 (23.5), RPSIS 23.9 (22.7), LElbow 23.2 (37.1), RMWrist 22.3 (36.1), RThigh1 21.9 (22.6), LMWrist 20.8 (36.2), RMElbow 20.6 (38.3)
top_indexes_in_bin: [('118820', 47), ('117981', 47), ('115463', 47), ('3239', 47), ('119659', 47), ('117980', 46), ('115462', 46), ('118819', 46), ('116301', 46), ('119658', 46)]
Error by uncertainty decile (all / full / body-only, body-only share): D1 13.5/16.20/13.13 (0.88); D2 14.0/19.14/13.04 (0.84); D3 14.9/18.82/13.37 (0.72); D4 17.4/19.21/13.51 (0.31); D5 18.7/19.28/14.23 (0.11); D6 19.5/19.91/15.49 (0.08); D7 21.8/22.32/16.96 (0.10); D8 25.0/25.84/18.17 (0.11); D9 29.4/30.56/19.41 (0.10); D10 44.8/47.01/25.63 (0.10)

### lstm_mc_canon_s47 – per dataset (exact25_matched)

| dataset | body-only | n frames | MPJPE | mean unc | ρ | nAUSE | Risk@10 | share of 10% most confident |
|---|---|---|---|---|---|---|---|---|
| dataset0 | False | 30480 | 36.74 | 0.000161 | 0.412 | 0.213 | 26.98 | 0.000 (overall 0.025) |
| dataset1 | True | 82980 | 13.88 | 4.17e-05 | 0.327 | 0.660 | 13.03 | 0.113 (overall 0.068) |
| dataset10 | False | 457620 | 29.84 | 0.00013 | 0.736 | 0.202 | 19.38 | 0.106 (overall 0.375) |
| dataset11 | False | 59220 | 20.73 | 0.000122 | 0.480 | 0.370 | 18.36 | 0.000 (overall 0.049) |
| dataset23 | False | 9420 | 48.56 | 0.000392 | 0.670 | 0.229 | 29.09 | 0.000 (overall 0.008) |
| dataset24 | False | 24060 | 19.00 | 7.85e-05 | 0.651 | 0.334 | 14.94 | 0.007 (overall 0.020) |
| dataset25 | True | 302100 | 13.48 | 3.9e-05 | 0.355 | 0.557 | 12.07 | 0.762 (overall 0.248) |
| dataset26 | True | 6000 | 18.13 | 4.54e-05 | 0.322 | 0.733 | 17.68 | 0.009 (overall 0.005) |
| dataset27 | False | 112080 | 28.68 | 0.000156 | 0.795 | 0.180 | 17.90 | 0.002 (overall 0.092) |
| dataset5 | False | 115500 | 16.66 | 8e-05 | 0.481 | 0.332 | 13.88 | 0.000 (overall 0.095) |
| dataset7 | True | 4620 | 28.36 | 9.73e-05 | 0.424 | 0.474 | 23.89 | 0.000 (overall 0.004) |
| dataset8 | False | 3060 | 31.52 | 0.000146 | 0.820 | 0.107 | 20.40 | 0.000 (overall 0.003) |
| dataset9 | True | 12600 | 27.37 | 7.84e-05 | 0.297 | 0.744 | 27.26 | 0.001 (overall 0.010) |

10% most confident: error 13.27 mm (overall 22.92); body-only share 0.885 (overall 0.335); frames above global p90 error: 5 {'dataset9': 5}
Highest-error landmarks in the bin: RElbow 34.5 (46.2), RWrist 28.5 (40.9), RMElbow 27.8 (42.9), LMElbow 26.4 (39.5), LPSIS 24.5 (24.4), RMWrist 23.6 (37.6), LElbow 23.4 (38.2), RPSIS 22.8 (23.6), LWrist 21.9 (40.3), LThigh3 20.8 (23.1)
top_indexes_in_bin: [('115462', 48), ('117981', 48), ('119658', 47), ('117980', 47), ('117141', 47), ('117145', 47), ('118820', 47), ('118819', 46), ('38894', 46), ('116301', 45)]
Error by uncertainty decile (all / full / body-only, body-only share): D1 13.3/17.90/12.67 (0.89); D2 14.0/19.58/13.06 (0.86); D3 15.3/20.07/13.38 (0.71); D4 18.0/19.90/13.75 (0.30); D5 19.2/19.67/15.22 (0.10); D6 20.3/20.63/17.19 (0.09); D7 22.6/22.99/18.55 (0.09); D8 26.6/27.53/19.04 (0.10); D9 31.4/32.68/20.15 (0.10); D10 48.4/51.05/26.12 (0.11)
