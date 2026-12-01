#!/usr/bin/env bash
# Training-domain evaluation (test split of the marker-enhancer data): Table 2, Sections S2, S6.
#   * MC dropout, seeds 42-47 (M = 50 passes);
#   * deep ensemble (seeds 43-47) and its five leave-one-member-out ensembles;
#   * subject-cluster bootstrap; mean +- SD over seeds; composition analysis.
# Needs the marker-enhancer data in data/ (see README) and a GPU (DEVICE=cpu works, slowly).
# Usage: GPU=0 bash reproduce/2_training_domain.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
DEVICE=${DEVICE:-cuda}
export CUDA_VISIBLE_DEVICES=${GPU:-0}
OUT=outputs/revision2_final
MODELS=configs/paper_models.json
MAIN="deep_ensemble_canon $(printf 'lstm_mc_canon_s%s ' 42 43 44 45 46 47)"
LOO="$(printf 'deep_ensemble_canon_loo_s%s ' 43 44 45 46 47)"
mkdir -p $OUT

# 1) metrics of all models (writes framewise_<name>.npz and summary.json)
$PY training_domain/recompute_amass.py --device $DEVICE --output-dir $OUT --extra-models-json $MODELS \
    --only $MAIN $LOO --skip-bootstrap
# 2) subject-cluster bootstrap on the main models (reuses the frame-wise arrays)
mkdir -p ${OUT}_boot
for n in $MAIN; do ln -sf "$(realpath $OUT/framewise_$n.npz)" "${OUT}_boot/framewise_$n.npz"; done
$PY training_domain/recompute_amass.py --device $DEVICE --output-dir ${OUT}_boot --extra-models-json $MODELS \
    --only $MAIN --workers 8
cp ${OUT}_boot/bootstrap.json $OUT/bootstrap.json
# 3) mean +- SD over the MC seeds and over the leave-one-member-out ensembles
$PY training_domain/aggregate_seeds.py $OUT 'lstm_mc_canon_s\d+' mc6seeds
$PY training_domain/aggregate_seeds.py $OUT 'deep_ensemble_canon_loo_s\d+' ensemble_loo
# 4) composition analysis (global, within-dataset and within-clip rank correlations)
$PY training_domain/analyze_composition.py --out outputs/revision2_composition_final \
    $(for n in $MAIN; do printf '%s=%s ' "$n" "$OUT/framewise_$n.npz"; done)
$PY training_domain/analyze_composition.py --out outputs/revision2_composition_loo \
    $(for n in $LOO; do printf '%s=%s ' "$n" "$OUT/framewise_$n.npz"; done)
echo "done -> $OUT, outputs/revision2_composition_final, outputs/revision2_composition_loo"
