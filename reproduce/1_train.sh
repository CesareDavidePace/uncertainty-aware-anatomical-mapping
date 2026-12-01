#!/usr/bin/env bash
# Train the six LSTMs of the paper (seeds 42-47; identical recipe, only the seed differs).
# Seed 42 is the MC-dropout model; seeds 43-47 are the members of the deep ensemble.
# The released checkpoints are in checkpoints/; this step is only needed to retrain.
# Usage: GPU=0 SEEDS="42 43 44 45 46 47" bash reproduce/1_train.sh
# Set use_wandb: false in the configs to train without a Weights & Biases account.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
GPU=${GPU:-0}
for s in ${SEEDS:-42 43 44 45 46 47}; do
  CUDA_VISIBLE_DEVICES=$GPU $PY train_al.py --config configs/amass_lstm_mc_dropout_canonical_s$s.yaml
done
echo "Copy the best checkpoint of each run (lowest val_loss) to checkpoints/lstm_s<seed>.ckpt."
