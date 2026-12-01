# Knowing which frames to trust: uncertainty-aware quality control for markerless motion analysis

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24724266.svg)](https://doi.org/10.5281/zenodo.24724266)

Code, trained models and result files for the paper

> C. D. Pace, A. M. De Nunzio, C. De Stefano, F. Fontanella, M. Molinara.
> *Knowing which frames to trust: uncertainty-aware quality control for markerless motion analysis.*
> Submitted to Expert Systems with Applications.

The system maps the 20 video keypoints of a markerless pipeline (OpenCap) to 43 anatomical
landmarks with an LSTM, estimates a per-frame uncertainty with MC dropout or a deep ensemble, and
uses it to flag the frames whose landmarks (and joint angles) should not be trusted. It is trained
on the public marker-enhancer data of Falisse et al. (2025) and evaluated on real videos of the
OpenCap LabValidation dataset against motion capture, together with the existing checks of the
pipeline (IK marker residual, temporal checks) and with joint angles from OpenSim inverse kinematics.

## Contents

| Path | What it contains |
|---|---|
| `lib/` | Model (`model/pose_baseline.py`), losses, data module, MC-dropout inference, reliability metrics |
| `train_al.py` | Training entry point |
| `configs/` | Configurations of the six trained LSTMs (`*_canonical_s42.yaml` ... `s47`) and `paper_models.json` (model specs for the training-domain evaluation) |
| `checkpoints/` | The six trained LSTMs, `lstm_s42.ckpt` ... `lstm_s47.ckpt` (weights and hyper-parameters, 4 MB each) |
| `training_domain/` | Evaluation on the test split of the training data (metrics, subject-cluster bootstrap, composition analysis) |
| `opencap_eval/` | Evaluation on OpenCap LabValidation videos: inference, error protocols, QC comparators, OpenSim IK, hybrid mode, joint angles, calibration, cost, tables and figures |
| `examples/predict_trc.py` | Landmarks, per-frame uncertainty and keep/flag decisions for one OpenCap TRC file |
| `reproduce/` | Four scripts that run the whole pipeline in order |
| `outputs/` | Result files (JSON) behind every number of the paper, so that tables can be regenerated without data |

Models: MC dropout uses the LSTM trained with seed 42 (50 stochastic passes); the deep ensemble
uses the five LSTMs trained with seeds 43–47. All six share the same recipe and differ only in the
seed; the six seeds together are used for the seed analysis of MC dropout.

## Quick start: flag frames of a new trial

```bash
python examples/predict_trc.py path/to/<trial>_videoAndMocap.trc --estimator ensemble --coverage 0.75 --out-dir out/
```

The input is a TRC file with the 20 OpenCap video keypoints. The script writes the 43 predicted
landmarks with their variance (`out/<trial>_landmarks.npz`) and, for every frame, the uncertainty
score u_t, its percentile within the trial and a keep/flag decision at the chosen coverage
(`out/<trial>_frames.csv`). It needs only the main environment and the checkpoints in this
repository (CPU, a few seconds per trial).

## Installation

Two Python environments are needed: one for the model and the analyses, one with OpenSim for
inverse kinematics (only for `opencap_eval/ik_run.py` and `opencap_eval/ik_timing.py`).

```bash
# main environment (Python 3.10-3.11)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# OpenSim environment
conda env create -f environment_opensim.yml   # creates the env "uam-opensim"
```

The code was run with Python 3.11, PyTorch 2.x and PyTorch Lightning 2.x on macOS (Apple
silicon, CPU) for all video analyses, and on Linux with NVIDIA GPUs for training.

## Data

Neither dataset is redistributed here. Place them under `data/` (or point the environment
variables in `lib/paths.py` to them):

```
data/
├── training_data_curated_60_openpose/      # marker-enhancer training data
│   ├── h5_dataset0_60_openpose/
│   └── ...
├── subjectSplit_curated.npy                # subject split of the marker enhancer
└── LabValidation_withoutVideos/            # OpenCap LabValidation
    ├── subject2/
    └── ...
```

* **Training data** (13 public datasets): download the datasets linked in the README of the
  [marker-enhancer repository](https://github.com/stanfordnmbl/marker-enhancer) (Falisse et al.,
  2025) into `data/training_data_curated_60_openpose/`, and take `Data/subjectSplit_curated.npy`
  from the same repository. Only needed to retrain or to rerun `reproduce/2_training_domain.sh`.
* **OpenCap LabValidation**: download the LabValidation data without videos from the
  [OpenCap project on SimTK](https://simtk.org/projects/opencap) (Uhlrich et al., 2023) into
  `data/LabValidation_withoutVideos/`. The analyses use the released video keypoints, marker
  trajectories, scaled OpenSim models, IK setups and motion-capture IK in that folder.

Environment variables (all optional): `ENHANCER_DATA_DIR`, `ENHANCER_SPLIT_FILE`,
`LABVALIDATION_DIR`, `UAM_CKPT_DIR`, `UAM_PAPER_DIR` (where tables and figures are written).

## Reproducing the paper

Run from the repository root.

```bash
# 1. (optional) retrain the six LSTMs; the released checkpoints are already in checkpoints/
GPU=0 bash reproduce/1_train.sh

# 2. training-domain evaluation (Table 2; Sections S2, S6); GPU recommended
GPU=0 bash reproduce/2_training_domain.sh

# 3. video evaluation on OpenCap LabValidation (Tables 3-6; Figures 2-3; Sections S3-S5, S8)
PY=python OSIM_PY=$(conda run -n uam-opensim which python) WORKERS=8 bash reproduce/3_video.sh

# 4. tables and figures
bash reproduce/4_tables_figures.sh
```

Step 4 alone regenerates the tables from the result files in `outputs/`; the figures also need the
frame-wise predictions written by step 3 (`outputs/opencap_seeds/*.npz`, about 0.6 GB for the
primary configuration). Step 3 takes a few hours on a laptop CPU, most of it OpenSim IK (17.8 ms
per frame and fit; 30 IK batches of 160 trials).

### Where each result comes from

| Paper | Script | Result file |
|---|---|---|
| Table 2 (training domain) | `training_domain/recompute_amass.py`, `aggregate_seeds.py`, `analyze_composition.py` | `outputs/revision2_final/`, `outputs/revision2_composition_final/` |
| Table 3, Fig. 2 (own-error ranking on video) | `opencap_eval/run_seeds_opencap.py`, `headline_numbers.py`, `paper_figures.py` | `outputs/opencap_seeds/`, `outputs/headline_numbers/` |
| Table 4 (self-check against the IK residual) | `opencap_eval/ik_model_analysis.py`, `hybrid_selfcheck.py`, `ensemble_loo_opencap.py` | `outputs/opencap_ik_model/`, `outputs/opencap_hybrid/`, `outputs/opencap_loo/` |
| Table 5, Fig. 3 (augmenter QC) | `opencap_eval/qc_baselines.py`, `qc_baselines_table.py` | `outputs/opencap_qc_baselines/` |
| Section 5.5 (hybrid vs monitor mode) | `opencap_eval/hybrid.py` | `outputs/opencap_hybrid/hybrid.json` |
| Table 6 (joint angles) | `opencap_eval/joint_angles.py`, `joint_angles_members.py`, `ik_timing.py` | `outputs/opencap_joint_angles/` |
| Section 5.7, S4 (calibration) | `opencap_eval/calibration.py` | `outputs/opencap_calibration/` |
| Section 5.7, S8 (cost) | `opencap_eval/benchmark_cost.py` | `outputs/benchmark_cost/` |
| Supplementary S1 (legacy models, results only) | – | `outputs/revision2_amass_recomputed/summary.json` |

Common definitions: the frame set F (42,043 frames, 160 trials, 10 participants; HRNet, two
cameras) is written by `headline_numbers.py` to `outputs/headline_numbers/frame_set_F.npy`;
error and uncertainty are computed on the 17 lower-body and trunk landmarks; bootstrap intervals
resample participants (1,000 resamples, seed 20260727).

## Naming notes

* Some file and folder names contain `amass` (for example `lib/data/amass/`, `configs/amass_*`).
  This is a historical name: the training data are the marker-enhancer datasets of Falisse et al.
  (2025), not AMASS.
* Output folders named `revision2_*` hold the training-domain results of the final models.
* Checkpoints are loaded with `opencap_eval/run_inference.load_model`; the model input is 60-frame
  windows at 60 Hz of the 20 keypoints in metres, y-up, centred on the mid-hip; the output
  landmarks are centred on the mid-point of the two ASIS (see `examples/predict_trc.py`).

## License and third-party material

The code is released under the Apache License 2.0 (see `LICENSE` and `NOTICE`). The trained
models were trained on the public marker-enhancer data; users of the models and of the data
should cite the marker-enhancer paper and the publications of the original datasets listed in the
[marker-enhancer repository](https://github.com/stanfordnmbl/marker-enhancer). The OpenCap
LabValidation data are subject to the terms of their SimTK release.

## Citation

If you use this code or the trained models, please cite the paper and this archive (Zenodo,
doi:10.5281/zenodo.24724266; see `CITATION.cff`), and

* A. Falisse, S. D. Uhlrich, A. S. Chaudhari, J. L. Hicks, S. L. Delp. Marker data enhancement for
  markerless motion capture. *IEEE Transactions on Biomedical Engineering*, 2025.
  doi:10.1109/TBME.2025.3530848
* S. D. Uhlrich, A. Falisse, Ł. Kidziński, et al. OpenCap: Human movement dynamics from smartphone
  videos. *PLOS Computational Biology*, 2023. doi:10.1371/journal.pcbi.1011462
