# Reproduce the archive and first-choice checks

From the project root, use the lab environment and the preserved local DINOv2 models and simulator recordings. These commands replay decisions, model fitting and grades without new motion.

~~~bash
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 XFORMERS_DISABLED=1
py="$HOME/miniconda3/envs/lab/bin/python"
"$py" -m training.revision_forecast.replay
"$py" -m training.revision_forecast.study audit
"$py" -m training.revision_forecast.archive
"$py" -m training.revision_forecast.report prior
"$py" -m training.revision_forecast.report
"$py" -m training.revision_forecast.audit
"$py" -m pytest -q -p no:cacheprovider training/revision_{forecast,sliding,placement,grip,encoders,internals,routing,discovery,alignment,arrival,clearance,qualification,stage2,study}/tests training/fixture_seat_evaluation/test_terminal.py
sha256sum --quiet -c reports/revision-forecast-20261212/parent-v1.13.sha256
sha256sum --quiet -c reports/revision-forecast-20261212/SHA256SUMS
~~~

The sealed fit script's optional check mode passes a provenance string to a tensor comparator, which raises a type error. Use the [isolated replay](../../training/revision_forecast/replay.py) above. It rebuilds every endpoint in a temporary directory, compares identity strings separately and requires exact numerical equality of all tensors, support records and loss traces. This replay passed before issuance. No training example, weight, endpoint or decision changed during the recovery.

## Boundaries

The original 144 rack-free training records supply the workspace grids, public commands, destinations and targets re-read from wrist RGB and finger encoders. A training record never inherits the actual outcome of a different placement. The frozen scorer supplies soft targets only on training crosses passing the neighborhood check. The support mask, closest example, radius, code targets and optimization histories are in [seed 0](../../outputs/revision-forecast-20261212-v1/seed-0.json), [seed 1](../../outputs/revision-forecast-20261212-v1/seed-1.json) and [seed 2](../../outputs/revision-forecast-20261212-v1/seed-2.json). Distances are diagnostics and fitting eligibility criteria only.

For fresh starts, the [decision function](../../training/revision_forecast/predict.py) receives loaded weights and a start packet rebuilt from two RGB frames and measured joints. The station comes from the visible rack matched to a two-station calibration. The networks have no job metadata, future images or simulator state as input. Common file access functions are blocked while the models run. The harness uses scene IDs for joins, configuration for scene setup and simulator state for audit and terminal evaluation. It still relies on known camera mounts, kinematics, stations and tab dimensions as described in the [prior audit](../revision-sliding-20261212/inference.md).

All three commands were forced once per start. The initial ranking was sealed and independently replayed before execution. The motor check rebuilds the rack estimate and post-lift correction from RGB and joints and replays every logged PLACE target. Full GRASP and CARRY command histories are unavailable. Passive simulator readings are never passed back to the policy. Only the fresh physical outcomes count toward the choice comparison. Earlier starts, measured-hand substitutions and archive code errors are reported separately.

[Manifest](../../outputs/revision-forecast-20261212-v1/manifest.json) · [Fit inputs](../../outputs/revision-forecast-20261212-v1/fit-plan.json) · [Fit hashes](../../outputs/revision-forecast-20261212-v1/fit.json) · [Model decisions](../../outputs/revision-forecast-20261212-v1/issued.json) · [Pre-motion replay](../../outputs/revision-forecast-20261212-v1/replayed.json) · [Physical audit](../../outputs/revision-forecast-20261212-v1/closed.json)
