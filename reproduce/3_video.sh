#!/usr/bin/env bash
# Video evaluation on OpenCap LabValidation (Sections 5.1-5.7 and S3-S5, S8).
# Needs the LabValidation data in data/ (see README), the checkpoints in checkpoints/,
# PY = python of the main environment, OSIM_PY = python of the OpenSim environment.
# Runtime on a laptop CPU: inference ~1 h for the nine configurations; each IK batch
# (160 trials) ~10 min with 12 workers; joint_angles.py ~15 min.
# Usage: PY=python OSIM_PY=/path/to/opensim/env/bin/python WORKERS=12 bash reproduce/3_video.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
OSIM_PY=${OSIM_PY:-python}
WORKERS=${WORKERS:-8}
C=checkpoints
O=outputs/opencap_ik_model
CFG=HRNet__2-cameras
ik() {  # IK for each marker source in $@ (TRC files must exist in $O/trc/<source>)
  for src in "$@"; do
    $OSIM_PY opencap_eval/ik_run.py --trc-dir $O/trc/$src --out-dir $O/ik/$src --workers $WORKERS
  done
}

# 1) inference, metrics and Uhlrich-protocol errors: six MC seeds and the deep ensemble,
#    nine detector/camera configurations -> outputs/opencap_seeds/
$PY opencap_eval/run_seeds_opencap.py --configs all --py $PY \
    --ens "deep_ensemble_canon=$C/lstm_s43.ckpt,$C/lstm_s44.ckpt,$C/lstm_s45.ckpt,$C/lstm_s46.ckpt,$C/lstm_s47.ckpt" \
    $(for s in 42 43 44 45 46 47; do printf 's%s=%s/lstm_s%s.ckpt ' $s $C $s; done)

# 2) OpenSim IK on the model outputs (root-relative sources en/mc/aug60, hybrid sources hyb_en/hyb_mc)
$PY opencap_eval/ik_export_trc.py outputs/opencap_seeds/s42__$CFG.npz $O/trc --sources en mc aug60 hyb_en hyb_mc
ik en mc aug60 hyb_en hyb_mc

# 3) common frame set F and headline numbers; QC comparators; IK-residual analysis; calibration
$PY opencap_eval/headline_numbers.py
for d in HRNet OpenPose_highAccuracy OpenPose_default; do
  for c in 2-cameras 3-cameras 5-cameras; do $PY opencap_eval/qc_baselines.py --det $d --cams $c; done
done
$PY opencap_eval/qc_baselines_table.py
$PY opencap_eval/ik_model_analysis.py
$PY opencap_eval/calibration.py --configs all

# 4) hybrid configuration (model landmarks at the augmenter mid-ASIS) and its self-check
$PY opencap_eval/hybrid.py
$PY opencap_eval/hybrid_selfcheck.py

# 5) leave-one-member-out ensembles on video (IK on each four-member ensemble)
$PY opencap_eval/ensemble_loo_opencap.py --stage predict
$PY opencap_eval/ik_export_trc.py outputs/opencap_loo/loo__$CFG.npz $O/trc --sources loo43 loo44 loo45 loo46 loo47
ik loo43 loo44 loo45 loo46 loo47
$PY opencap_eval/ensemble_loo_opencap.py --stage analyze

# 6) joint angles: IK on each ensemble member, angle errors, propagated uncertainty, IK timing
$PY opencap_eval/ensemble_loo_opencap.py --stage members
$PY opencap_eval/ik_export_trc.py outputs/opencap_loo/members__$CFG.npz $O/trc --sources hyb_m43 hyb_m44 hyb_m45 hyb_m46 hyb_m47
ik hyb_m43 hyb_m44 hyb_m45 hyb_m46 hyb_m47
$PY opencap_eval/joint_angles.py
$PY opencap_eval/joint_angles_members.py
OMP_NUM_THREADS=1 $OSIM_PY opencap_eval/ik_timing.py outputs/opencap_joint_angles

# 7) computational cost (CPU)
$PY opencap_eval/benchmark_cost.py
echo "done"
