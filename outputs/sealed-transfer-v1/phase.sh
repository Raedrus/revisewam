#!/bin/bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=/media/rae/Fuwei/TheOneWAM PYTHONDONTWRITEBYTECODE=1
cd "$PYTHONPATH/outputs/sealed-transfer-v1"
fx=$1; phase=$2; lane=$3
n=$(jq '.scenes|length' "$fx/manifest.json")
for ((i=lane;i<n;i+=2)); do
 /home/rae/miniconda3/envs/lab/bin/python -u run_scene.py "$fx" "$i" "$phase" > "$fx/logs/$phase-$i.log" 2>&1
done
