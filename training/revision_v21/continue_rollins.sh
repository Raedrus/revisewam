#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD"
python_path="$HOME/miniconda3/envs/lab/bin/python"
run_root=outputs/revision-v21-20261214
while ! test -f "$run_root"/logs/actor_rollin_fit-IO-1797220131898000086.json; do
  sleep 4
done
"$python_path" -u -m training.revision_v21.recovery resume
"$python_path" -u -m training.revision_v21.instrument > "$run_root"/logs/instrument.log 2>&1
