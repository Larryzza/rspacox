#!/usr/bin/env bash
# Every simulation of the paper, then its tables and figures.
#   WORKERS=8 REPLICATES=2000 ./run_simulations.sh
# The reference values (tau, beta_tau^*, censoring hazards and partial-likelihood limits) are
# recomputed for each setting and compared with the stored ones. Set RECOMPUTE_REFERENCES=0 to
# reuse the stored values.
set -euo pipefail
cd "$(dirname "$0")"
PYTHON=${PYTHON:-python3}
WORKERS=${WORKERS:-4}
REPLICATES=${REPLICATES:-2000}
RECOMPUTE_REFERENCES=${RECOMPUTE_REFERENCES:-1}
for setting in s1 s2 s3 s4; do
  recompute=()
  if [ "$RECOMPUTE_REFERENCES" = 1 ]; then recompute=(--recompute-references); fi
  for n in 200 500; do
    "$PYTHON" simulation/run.py --setting "$setting" --n "$n" --replicates "$REPLICATES" \
      --workers "$WORKERS" --censoring cox ${recompute[@]+"${recompute[@]}"}
    recompute=()
  done
done
"$PYTHON" simulation/summarize.py
"$PYTHON" simulation/figures.py
