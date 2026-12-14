#!/usr/bin/env bash
# The data analysis of the paper: download, analysis pool, censoring diagnostic, the 500 splits
# (Table 1), and the root of the estimating equation in place of the one-step estimator (Section S7).
#   WORKERS=8 ./run_nhanes.sh
set -euo pipefail
cd "$(dirname "$0")"
PYTHON=${PYTHON:-python3}
WORKERS=${WORKERS:-4}
"$PYTHON" nhanes/download.py
"$PYTHON" nhanes/cohort.py
"$PYTHON" nhanes/censoring.py
"$PYTHON" nhanes/run.py --workers "$WORKERS"
"$PYTHON" nhanes/run.py --workers "$WORKERS" --solver root
"$PYTHON" nhanes/summarize.py
