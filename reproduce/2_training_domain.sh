#!/usr/bin/env bash
# Analyses on the training corpus (CPU). Needs ENHANCER_DATA_DIR (see README, Data).
# Optional: the weights of OpenCap v0.3 in outputs/uncertainty_eval/v0.3_lower (see README).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
DATA=${ENHANCER_DATA_DIR:-data/training_data_curated_60_openpose}
U=opencap_eval/uncertainty_eval
O=outputs/uncertainty_eval
mkdir -p "$O/cache"

# warm-up length: uncertainty and error against the position in the window (validation subjects)
series() { # name, seeds
  local n=$1; shift
  "$PY" training_domain/position_in_clip.py --data-dir "$DATA" --ckpt-dir checkpoints \
    --mc-seeds "$@" --ens-seeds "$@" --out "results/revision/position_new_$n"
}
series A 43 44 45 46 47
series B 48 49 50 51 52
series C 53 54 55 56 57

# error on test, validation and training subjects
V03=()
[ -d "$O/v0.3_lower" ] && V03=(--v03 "$O/v0.3_lower")
"$PY" $U/split_error.py --data-dir "$DATA" --series A B C ${V03[@]+"${V03[@]}"} --out "$O/split_error.json"

# shared error on the test subjects (read by mechanism.py) and size of the corpus
"$PY" $U/train_shared.py "$DATA"
"$PY" $U/corpus_counts.py --data-dir "$DATA" || echo "corpus_counts: see the controls in the JSON (the training logs are not distributed)"
