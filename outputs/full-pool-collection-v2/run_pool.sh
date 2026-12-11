#!/usr/bin/env bash
set -euo pipefail

out="$1"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
lab=/home/rae/miniconda3/envs/lab/bin/python
code="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
status="$out/logs/run-status.tsv"

exec 9>"$out/logs/collector.lock"
flock -n 9
printf 'START\t%s\t%s\n' "$(date -Is)" "$$" >> "$status"
mapfile -t sessions < <(jq -er '.session_order[]' "$out/manifest.json")
for id in "${sessions[@]}"; do
    printf 'SESSION_START\t%s\t%s\n' "$(date -Is)" "$id" >> "$status"
    result=0
    "$lab" -u "$code/collect.py" "$out" "$id" >> "$out/logs/$id.log" 2>&1 || result=$?
    printf 'SESSION_END\t%s\t%s\t%d\n' "$(date -Is)" "$id" "$result" >> "$status"
    if (( result != 0 )); then
        exit "$result"
    fi
done
printf 'DONE\t%s\n' "$(date -Is)" >> "$status"
