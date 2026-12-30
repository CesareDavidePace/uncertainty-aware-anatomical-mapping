# Evaluating frame-wise uncertainty in markerless motion analysis

Code, trained networks and result files for a study of how the predictive uncertainty of a
keypoint-to-landmark network is evaluated: how frames are selected, how the recurrent network is run
on windows, and how much of its error the members of an ensemble share.

> C. D. Pace, A. M. De Nunzio, C. De Stefano, F. Fontanella, M. Molinara.
> *Evaluating Frame-Wise Uncertainty in Markerless Motion Analysis: Selection, Window Inference and
> Shared Error.* Manuscript in preparation.

An LSTM maps the 20 video keypoints of a markerless pipeline (OpenCap) to 43 anatomical landmarks.
Its per-frame uncertainty comes from a deep ensemble or from MC dropout. The networks are trained on
the public marker-enhancer data of Falisse et al. (2025) and evaluated on the smartphone videos of
OpenCap LabValidation (ten adults) against motion capture.

> **Releases v1.0.0–v1.0.2 are superseded.** Their networks (seeds 42–47) were trained with an
> incorrect left–right mirroring in the data augmentation. The augmentation has been corrected
> (`lib/data/pose_augmentation.py`) and all networks have been trained again. `lstm_s43.ckpt` to
> `lstm_s47.ckpt` have the same names as before but are different networks. Results of the two
> versions must not be mixed.

## Contents

| Path | What it contains |
|---|---|
| `checkpoints/` | Fifteen LSTMs, `lstm_s43.ckpt` to `lstm_s57.ckpt` (weights and hyper-parameters) |
| `configs/` | Training configuration of each network (only the seed and the run name differ) |
| `train_al.py`, `lib/` | Training, model, losses, data module, MC-dropout inference, reliability metrics |
| `training_domain/` | Uncertainty and error against the position in the window (choice of the warm-up) |
| `opencap_eval/` | Inference on the videos, error definitions, calibration, OpenSim inverse kinematics, joint angles |
| `opencap_eval/uncertainty_eval/` | The analyses of the paper |
| `opencap_eval/oracle_keypoints/` | Reference body poses and noise-free keypoints computed from motion capture |
| `examples/predict_trc.py` | Landmarks and frame-wise uncertainty for one OpenCap TRC file |
| `outputs/`, `results/` | Result files (JSON, CSV) behind the numbers of the paper |
| `paper/pitfalls/` | Scripts that read the result files and write the numbers and the figures of the paper |
| `reproduce/` | The commands of the whole pipeline, in order |

The networks form three independent series of five seeds: **A** (43–47, primary), **B** (48–52) and
**C** (53–57). An ensemble is the five networks of a series; MC dropout uses the same networks one at
a time, with 50 stochastic passes.

## Quick start

```bash
python examples/predict_trc.py path/to/<trial>_videoAndMocap.trc --estimator ensemble --coverage 0.5 --out-dir out/
```

The input is a TRC file with the 20 OpenCap video keypoints. The script writes the 43 landmarks and
their variance (`out/<trial>_landmarks.npz`) and, for every frame, the uncertainty score, its
percentile within the trial and a keep/flag decision (`out/<trial>_frames.csv`). The first 19 frames
have no score, because the network has not yet seen enough context. The score ranks the frames of a
trial. It is not an error bar.

## Installation

Two Python environments are needed: one for the networks and the analyses, one with OpenSim (only
for `opencap_eval/ik_run.py` and the `body_poses*.py` scripts).

```bash
python -m venv .venv && source .venv/bin/activate      # Python 3.10-3.11
pip install -r requirements.txt

conda env create -f environment_opensim.yml            # creates the env "uam-opensim"
```

## Data

Nothing here redistributes the datasets or the OpenCap networks. Expected layout (or set the
environment variables listed in `lib/paths.py`):

```
data/
├── training_data_curated_60_openpose/      # marker-enhancer training data
│   ├── h5_dataset0_60_openpose/ ...
├── subjectSplit_curated.npy                # subject split of the marker enhancer
└── LabValidation_withoutVideos/            # OpenCap LabValidation
    ├── subject2/ ...
```

* **Training data** (13 public datasets): follow the README of the
  [marker-enhancer repository](https://github.com/stanfordnmbl/marker-enhancer), which also holds
  `Data/subjectSplit_curated.npy`.
* **OpenCap LabValidation**: data without videos, from the
  [OpenCap project on SimTK](https://simtk.org/projects/opencap).
* **OpenCap v0.3 marker enhancer** (used for comparison): copy the `v0.3_lower` folder of the LSTM
  marker augmenter of [opencap-core](https://github.com/stanfordnmbl/opencap-core) to both
  `outputs/uncertainty_eval/v0.3_lower/` and `outputs/oracle_keypoints/cache/opencap_lstm/v0.3_lower/`
  (files `model.json`, `weights.h5`, `mean.npy`, `std.npy`).

## Reproducing the results

```bash
bash reproduce/4_numbers_figures.sh         # numbers and figures from the result files, no data needed

GPU=0 bash reproduce/1_train.sh             # optional: train the fifteen networks again
bash reproduce/2_training_domain.sh         # training corpus
PY=python OSIM_PY=<python of the OpenSim environment> W=8 bash reproduce/3_video.sh
```

Steps 1 to 3 overwrite the result files. The released files were computed on Linux with OpenSim
4.5.1. The analyses were run one at a time; the scripts of steps 1 to 3 collect their commands in
order and have not been run from start to end in this form. MC dropout is random and the inverse
kinematics depends slightly on the platform, so small differences are expected.

| Result | Script | Result file |
|---|---|---|
| Warm-up length | `training_domain/position_in_clip.py` | `results/revision/position_new_{A,B,C}/` |
| Error on test, validation and training subjects | `uncertainty_eval/split_error.py` | `split_error.json` |
| Size of the corpus | `uncertainty_eval/corpus_counts.py` | `corpus_counts.json` |
| Selection over all frames or within the trial; estimators with and without warm-up | `uncertainty_eval/claims.py` (through `ik_server.py claims`) | `claims_server.json` |
| The same in nine detector and camera configurations | `uncertainty_eval/claims9.py`, `ause9.py` | `claims_configs.json`, `ause_configs.json` |
| Sampling seed of MC dropout | `uncertainty_eval/mc_seeds.py` | `mc_seeds.json` |
| Shared error of the ensemble | `uncertainty_eval/shared.py`, `shared9.py` | `configs9/shared_*.json` |
| Calibration | `uncertainty_eval/calibration_server.py` | `calibration_server.json` |
| Does the shared error explain the ranking? | `uncertainty_eval/mechanism.py` | `mechanism.json` |
| Keypoint speed and inverse-kinematics residual | `uncertainty_eval/ik_tables.py` | `simple_signals.json` |
| OpenCap v0.3 on the same frames | `uncertainty_eval/v03_video.py` | `v03_video_error.json` |

Result files without a folder are in `outputs/uncertainty_eval/`. `claims.json`, `qc_v03.json` and
`checks/` hold the same analyses run on a second machine (macOS); the scripts read them only for
comparison.

## Naming notes

* In the result files, `W` is inference with warm-up (at least 19 previous frames), `S` inference on
  separate 60-frame windows, `S19` the latter on the frames of `W`. `RR` is the root-relative error,
  `Uhl` the error after the time-lag and offset alignment of Uhlrich et al. (2023).
* "Part I–V" and `PROTOCOL.md` in the docstrings refer to an internal analysis protocol.
* Some names contain `amass` for historical reasons. The training data are the marker-enhancer
  datasets of Falisse et al. (2025), not AMASS.
* The input of a network is a window of 60 frames at 60 Hz of the 20 keypoints, in metres, y up,
  centred on the mid-hip. The landmarks are centred on the mid-point of the two ASIS.

## License and third-party material

The code is released under the Apache License 2.0 (see `LICENSE` and `NOTICE`). Users of the networks
and of the data should cite the marker-enhancer paper and the publications of the original datasets,
listed in the [marker-enhancer repository](https://github.com/stanfordnmbl/marker-enhancer). The
LabValidation data are subject to the terms of their SimTK release.

## Citation

See `CITATION.cff`. The archive of all versions is
[doi:10.5281/zenodo.24724265](https://doi.org/10.5281/zenodo.24724265). Please also cite

* A. Falisse, S. D. Uhlrich, A. S. Chaudhari, J. L. Hicks, S. L. Delp. Marker data enhancement for
  markerless motion capture. *IEEE Transactions on Biomedical Engineering*, 2025.
  doi:10.1109/TBME.2025.3530848
* S. D. Uhlrich, A. Falisse, Ł. Kidziński, et al. OpenCap: Human movement dynamics from smartphone
  videos. *PLOS Computational Biology*, 2023. doi:10.1371/journal.pcbi.1011462
