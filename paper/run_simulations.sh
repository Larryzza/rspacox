#!/usr/bin/env bash
# Every simulation of the paper, then its tables and figures.
#   WORKERS=8 REPLICATES=2000 ./run_simulations.sh
set -euo pipefail
cd "$(dirname "$0")"
PYTHON=${PYTHON:-python3}
WORKERS=${WORKERS:-4}
REPLICATES=${REPLICATES:-2000}
for setting in s1 s2 s3 s4 s5; do
  for n in 200 500; do
    "$PYTHON" simulation/run.py --setting "$setting" --n "$n" --replicates "$REPLICATES" \
      --workers "$WORKERS"
  done
done
"$PYTHON" simulation/summarize.py
"$PYTHON" simulation/figures.py
