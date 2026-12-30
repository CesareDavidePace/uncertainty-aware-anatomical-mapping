#!/usr/bin/env bash
# Train the fifteen LSTMs (seeds 43-57; same recipe, only the seed differs).
# Series A = 43-47, series B = 48-52, series C = 53-57. The trained networks are in checkpoints/:
# this step is only needed to retrain.
# Usage: GPU=0 SEEDS="43 44" bash reproduce/1_train.sh
# Set use_wandb: false in the configurations to train without a Weights & Biases account.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
for s in ${SEEDS:-$(seq 43 57)}; do
  CUDA_VISIBLE_DEVICES=${GPU:-0} "$PY" train_al.py --config "configs/lstm_s$s.yaml"
done
echo "Copy the best checkpoint of each run (lowest val_loss) to checkpoints/lstm_s<seed>.ckpt."
