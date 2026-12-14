#!/bin/bash
# A bounded foreground process for each stage, with explicit durable log files.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$PWD"
python_path="$HOME/miniconda3/envs/lab/bin/python"
out=outputs/revision-v21-20261214
report=reports/revision-v21-20261214
umask 022
set -o noclobber
case "$1" in
fit)
  "$python_path" -u -m training.revision_v21.fit_actor > "$out"/logs/fit-replayed.log 2>&1
  "$python_path" -u -m training.revision_v21.check_actor > "$out"/logs/actor-offline.log 2>&1
  ;;
validation)
  test -s "$report"/actor-offline.json
  "$python_path" -u -m training.revision_v21.workstation validation > "$out"/logs/host-validation.log 2>&1
  "$python_path" -u -m training.revision_v21.screen > "$out"/logs/screen.log 2>&1
  "$python_path" -u -m training.revision_v21.audit > "$out"/logs/external.log 2>&1
  ;;
*) exit 2;;
esac
