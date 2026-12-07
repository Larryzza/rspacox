#!/usr/bin/env bash
# The data analysis of the paper: download, analysis pool, censoring diagnostic, splits with
# Cox-model censoring weights (Table 2), with Kaplan-Meier weights, and with the root of the
# estimating equation in place of the one-step estimator (Section S8).
#   WORKERS=8 ./run_nhanes.sh
set -euo pipefail
cd "$(dirname "$0")"
PYTHON=${PYTHON:-python3}
WORKERS=${WORKERS:-4}
"$PYTHON" nhanes/download.py
"$PYTHON" nhanes/cohort.py
"$PYTHON" nhanes/censoring.py
for analysis in A B; do
  "$PYTHON" nhanes/run.py --analysis "$analysis" --workers "$WORKERS"
  "$PYTHON" nhanes/run.py --analysis "$analysis" --workers "$WORKERS" --censoring km
  "$PYTHON" nhanes/run.py --analysis "$analysis" --workers "$WORKERS" --solver root
done
"$PYTHON" nhanes/summarize.py
