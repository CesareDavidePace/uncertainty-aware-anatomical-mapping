#!/usr/bin/env bash
# Analyses on the OpenCap LabValidation videos (CPU). Needs LABVALIDATION_DIR (see README, Data),
# the OpenCap v0.3 weights (README) and, for mechanism.py, step 2.
# PY = main environment, OSIM_PY = OpenSim environment, W = number of processes.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
OSIM_PY=${OSIM_PY:?set OSIM_PY to the python of the OpenSim environment}
export W=${W:-8} UAM_CKPT_DIR=${UAM_CKPT_DIR:-$PWD/checkpoints}
export LABVALIDATION_DIR=${LABVALIDATION_DIR:-$PWD/data/LabValidation_withoutVideos}
U=opencap_eval/uncertainty_eval
C=outputs/uncertainty_eval/cache
mkdir -p "$C" outputs/oracle_keypoints/cache
CONFIGS=$(for d in HRNet OpenPose_default OpenPose_highAccuracy; do for c in 2 3 5; do echo "${d}__$c-cameras"; done; done)

# 1. time grids, reference body poses (OpenSim) and predictions of the nine configurations
"$PY" $U/configs9.py grid
"$OSIM_PY" opencap_eval/oracle_keypoints/body_poses.py
for g in outputs/oracle_keypoints/cache/video_grid*.json; do
  tag=$(basename "$g" .json); tag=${tag#video_grid}
  "$OSIM_PY" opencap_eval/oracle_keypoints/body_poses60.py ${tag:+"$tag"}
done
"$PY" $U/configs9.py pred

# 2. shared error, claims, nAUSE, sampling seeds, calibration, mechanism
for c in $CONFIGS; do "$PY" $U/shared9.py "$c"; done
"$PY" $U/claims9.py
"$PY" $U/ause9.py
"$PY" $U/mc_seeds.py
"$PY" $U/calibration_server.py
"$PY" $U/mechanism.py predict
"$PY" $U/mechanism.py

# 3. inverse kinematics (primary configuration): predictions, TRC files, IK, frame tables, claims
seeds() { case $1 in A) echo 43 44 45 46 47;; B) echo 48 49 50 51 52;; C) echo 53 54 55 56 57;; esac; }
for s in A B C; do
  "$PY" results/revision/scripts/video_inference.py --scheme standard --k 0 --mc-seeds $(seeds $s) --ens-seeds $(seeds $s) --out-dir "results/revision/new_$s/pred"
  "$PY" results/revision/scripts/video_inference.py --scheme overlap --k 19 --mc-seeds $(seeds $s) --ens-seeds $(seeds $s) --out-dir "results/revision/new_$s/pred_without"
done
"$PY" $U/ik_server.py trc
for d in "$C"/ik/*_*/trc/*; do
  "$OSIM_PY" opencap_eval/ik_run.py --trc-dir "$d" --out-dir "${d/\/trc\///ik/}" --workers "$W"
done
for s in A B C; do for m in W S; do "$PY" $U/ik_server.py base $s $m; done; done
"$PY" $U/ik_server.py claims
"$PY" $U/ik_tables.py signals

# 4. OpenCap v0.3 on the same frames
"$PY" $U/v03_video.py
