# Recheck the sliding experiment

Use the lab Python environment from the repository root with the local DINOv2 cache and the preserved outputs. No command below needs to rerun Isaac Sim or replace the evidence. The historical weight verifier reads archival manifests for integrity. The inference audit blocks common file readers during the network call.

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 XFORMERS_DISABLED=1
py="$HOME/miniconda3/envs/lab/bin/python"
set -e
for phase in qualify train development
do
    SLIDING_PHASE="$phase" "$py" -m training.revision_sliding.study audit
    "$py" -m training.revision_sliding.audit "$phase"
done
"$py" -m training.revision_sliding.dino_audit
"$py" -m training.revision_sliding.check_fit
"$py" -m training.revision_sliding.evaluate
"$py" -m training.revision_sliding.report
"$py" -m training.revision_sliding.conditional
"$py" -m training.revision_sliding.substitution
"$py" -m pytest -q -p no:cacheprovider training/revision_{sliding,placement,grip,encoders,internals,routing,discovery,alignment,arrival,clearance,qualification,stage2,study}/tests training/fixture_seat_evaluation/test_terminal.py
sha256sum --quiet -c reports/revision-sliding-20261212/parent-v1.12.sha256
sha256sum --quiet -c reports/revision-sliding-20261212/before-labels.sha256
sha256sum --quiet -c reports/revision-sliding-20261212/SHA256SUMS
~~~

## Order of acquisition

The [frozen plan](../../plans/revision-sliding.md) fixes the counts, training rules and decisions. The common panel framework calls each new simulation cohort a development bank. The outer folders and separate manifests distinguish qualification, the new practice subset and held-out development. No historical confirmation partition is used.

1. [Qualification](../../outputs/revision-sliding-20261212-v1/qualify/closed.json) ran plan, capture, lock, issue, replay, execute, evaluate, close and audit. The gate controlled whether the experiment could proceed. No qualification example entered training.
2. The training bank stopped after execute. [Review](../../training/revision_sliding/review.py) copied settled RGB to an isolated review tree. [Visual labels](../../outputs/revision-sliding-20261212-v1/visual/scoring/blind-review/labels.txt) were committed against the shuffled key. All examples remained in the study.
3. [Fit](../../training/revision_sliding/fit.py) froze the heads on these labels before training physical grading. [Model hashes](../../outputs/revision-sliding-20261212-v1/fit.json) fix the three fold fits and full endpoint for each seed. The [separate verification](../../training/revision_sliding/check_fit.py) replays all parameters and full training logs.
4. Held-out development captured six starts after fitting. [Start-only decisions](../../outputs/revision-sliding-20261212-v1/development/sensor-decisions.json) were sealed and replayed before motion. All commands executed once each. The [measured-hand predictions](../../outputs/revision-sliding-20261212-v1/scores-lock.json) were sealed and replayed after arrival recordings were available, before opening the development verdicts. The simulator writes terminal evidence during acquisition. The analysis joins that evidence only after the relevant locks.
5. [Report](../../training/revision_sliding/report.py) joins scores with post-withdrawal grades. [Within-command comparisons](../../training/revision_sliding/conditional.py) are descriptive and were added after the training-label review. They do not select weights.
