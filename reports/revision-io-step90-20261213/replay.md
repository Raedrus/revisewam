# What entered each decision?

[Precommitted protocol](../../plans/revision-io-step90.md) · [Manifest](../../outputs/revision-io-step90-20261213-v1/manifest.json) · [Source lock](../../outputs/revision-io-step90-20261213-v1/precommit.json) · [Decision lock](../../outputs/revision-io-step90-20261213-v1/decisions.sha256.json)

## Before motion

The schedule fixes 24 broad resets at the right IO rack on Fixture B, each with the same 32 mm lip, guides 24 and 35 mm from center and 0.8 mm pickup stop. The randomization seed is 477401. Translation and yaw ranges match the earlier broad study. All three commands run once per reset in scheduled order, regardless of score. The simulator uses the job to construct and reset the scene. The geometry comparison checks collision and visual bounds against that prescription. Optional logging of the payload trajectory during pickup and carry is disabled.

The [sensor path](../../training/revision_sliding/sensors.py) uses calibrated workspace and wrist RGB and nine measured joints to recover the goal station, crop and fingertip position. It assumes the known station menu and task calibration. The legacy replay also receives the public goal. Its panel had to match the sensor path before execution. The [independent check](../../training/revision_io_step90/isolated.py) reversed the order of anonymous folders containing only those two images and nine joints. With the models loaded in memory and common Python file readers disabled during inference, it reproduced the [original scores](../../outputs/revision-io-step90-20261213-v1/issued.json) across all three seeds. See the [isolation receipt](isolated.json). This tests input sufficiency within this software stack. It does not establish real-camera robustness.

## During motion

The [observer](../../training/revision_io_step90/study.py) passes each target straight to the unchanged [PLACE routine’s step function](../../training/rack_skills.py). Once step 90 has completed, it copies the measured joints and uses the same estimated target the routine received. Its only output is a write-once record. Neither the controller nor the ranker reads it. Reset camera calibration, known tab dimensions, a color-based rack estimate and a wrist-based estimate of grip offset at lift are existing assumptions. There is no tab pose sensor in this calculation.

The [simulator](../../sim/scene.py) advances four 1/120 s physics steps per control tick. The [reconstruction](../../training/revision_io_step90/measure.py) checks each trial's recorded tick sequence from arrival. It rebuilds the target from reset RGB, lift wrist RGB and joint readings, replays every PLACE command from measured joint history, and independently computes the step-90 error with a numerical agreement tolerance of 1e-10 mm. This tolerance checks arithmetic reproducibility only. It says nothing about sensor precision. The code verifies the online warning, the interval between the arrival and settled observations, and the number of descent commands before the decision. Full tick histories were available for PLACE only. GRASP and CARRY are covered by frozen sources and boundary records.

## Grading and analysis

The existing simulator [grader](../../training/fixture_seat_evaluation/terminal.py) records the terminal verdict per branch after withdrawal and 45 settling ticks. Its privileged object state stays on the evaluation side. The batch analysis verifies the [sealed observations](../../outputs/revision-io-step90-20261213-v1/measurement-lock.json) before it can evaluate and join grades. The future command history is used to check replay and timing eligibility only. No outcome, eventual release flag or future measurement contributes to the online warning.

The [endpoint code](../../training/revision_io_step90/endpoints.py) was frozen before capture. It counts average-rank sums over all assignments of the observed number of misses among eligible +32 resets. Only the prespecified upper tail counts. Each seat–miss pair contributes one for a higher error on the miss and half for a tie. The number of independent samples is the number of resets, regardless of the number of comparisons, alternatives and model seeds.

## Read-only reproduction

Run in the project root with the prior archives, lab environment and local model cache. These checks reuse the saved runs. No simulation or training is launched.

~~~bash
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 XFORMERS_DISABLED=1
py="$HOME/miniconda3/envs/lab/bin/python"
g=reports/revision-io-step90-20261213
sha256sum --quiet -c "$g/parent-v1.16.sha256"
sha256sum --quiet -c "$g/before-grading.sha256"
sha256sum --quiet -c "$g/sensor-seal.sha256"
"$py" -m training.revision_io_step90.isolated
"$py" -m training.revision_io_step90.measure
"$py" -m training.revision_io_step90.study audit
"$py" -m training.revision_io_step90.report
"$py" -m training.revision_io_step90.figure
"$py" -m pytest -q -p no:cacheprovider training/revision_{io_step90,io_timing,io_repeat,forecast,sliding,placement,grip,encoders,internals,routing,discovery,alignment,arrival,clearance,qualification,stage2,study}/tests training/fixture_seat_evaluation/test_terminal.py
sha256sum --quiet -c "$g/SHA256SUMS"
~~~

On the original host, `python -m training.revision_io_step90.check` also checks the local order of publication, reconstructs the confusion counts and enumerates assignments independently of the primary rank code. A restored archive may have lost the original filesystem timestamps.
