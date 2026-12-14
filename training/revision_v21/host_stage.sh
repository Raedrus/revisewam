#!/usr/bin/env bash
# Serial launches for the disjoint development studies. A completed or
# failed assignment never gets a second start from this launcher.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$PWD"
py="$HOME/miniconda3/envs/lab/bin/python"
r=reports/revision-v21-20261214
o=outputs/revision-v21-20261214
test -s "$r/place-screen.json"
test -s "$r/place-external.json"
case "$1" in
   review)
       "$py" -u -B -m training.revision_v21.review_acquisition
       "$py" -u -B -m training.revision_v21.review_labels judge_fit
       ;;
   handoff)
       "$py" -u -B -m training.revision_v21.handoff_collect
       "$py" -u -B -m training.revision_v21.handoff_fit panels handoff_fit
       ;;
   actor_qualify|controls|live_review_qualify)
       "$py" -u -B -m training.revision_v21.qualification_collect "$1"
       if [[ "$1" != "live_review_qualify" ]]; then
           "$py" -u -B -m training.revision_v21.external "$1"
       fi
       ;;
   *) exit 2;;
esac
