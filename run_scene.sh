#!/usr/bin/env bash
set -euo pipefail
root_dir="$(cd -- "$(dirname -- "$0")" && pwd -P)"
isaac_python="${ISAAC_PYTHON:-/home/rae/miniconda3/envs/lab/bin/python}"
cd "$root_dir"
exec "$isaac_python" -u -m sim.run_scene "$@"
