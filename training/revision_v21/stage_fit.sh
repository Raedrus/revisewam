#!/bin/bash
# Run once after successful training-only readback. No fallthrough to validation.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD"
python_path="$HOME/miniconda3/envs/lab/bin/python"
logs=outputs/revision-v21-20261214/logs
test -s reports/revision-v21-20261214/instrument.json
echo 800 > /proc/self/oom_score_adj
"$python_path" -m pytest -q -p no:cacheprovider training/revision_v21/tests > "$logs"/prefit-tests.log 2>&1
"$python_path" -u -m training.revision_v21.corrections > "$logs"/queries.log 2>&1
for ((i=0; i<120; i++)); do
  test ! -s reports/revision-v21-20261214/actor_rollin_fit-native.json || break
  sleep 2
done
test -s reports/revision-v21-20261214/actor_rollin_fit-native.json
"$python_path" -u -m training.revision_v21.fit_actor > "$logs"/fit.log 2>&1
