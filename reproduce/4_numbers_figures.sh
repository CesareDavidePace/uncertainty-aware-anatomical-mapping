#!/usr/bin/env bash
# Every number of the paper (paper/pitfalls/numbers.tex, LaTeX macros) and the figures, from the
# result files in outputs/ and results/. No data needed.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
"$PY" paper/pitfalls/make_numbers.py
"$PY" paper/pitfalls/make_figures.py
