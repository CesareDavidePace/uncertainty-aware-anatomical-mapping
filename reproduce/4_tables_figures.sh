#!/usr/bin/env bash
# Tables and figures of the paper, written to $UAM_PAPER_DIR/{tables,supp_tables,figures}
# (default paper/manuscript_eswa/).
# Tables need only the result files in outputs/ (included in the repository);
# the figures also need the video predictions of step 3 (outputs/opencap_seeds/*.npz).
# Usage: bash reproduce/4_tables_figures.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
$PY opencap_eval/paper_tables.py
$PY opencap_eval/supp_tables.py
$PY opencap_eval/paper_figures.py
