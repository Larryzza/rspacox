#!/usr/bin/env bash
# The data analysis of the paper: download, analysis pool, splits, Table 2.
#   WORKERS=8 ./run_nhanes.sh
set -euo pipefail
cd "$(dirname "$0")"
PYTHON=${PYTHON:-python3}
WORKERS=${WORKERS:-4}
"$PYTHON" nhanes/download.py
"$PYTHON" nhanes/cohort.py
for analysis in A B; do
  "$PYTHON" nhanes/run.py --analysis "$analysis" --workers "$WORKERS"
done
"$PYTHON" nhanes/summarize.py
