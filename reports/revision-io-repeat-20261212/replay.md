# Evidence and replay

[Replication plan](../../plans/revision-io-repeat.md) · [Schedule](../../outputs/revision-io-repeat-20261212-v1/manifest.json) · [Frozen source index](../../outputs/revision-io-repeat-20261212-v1/precommit.json) · [Physical closure](../../outputs/revision-io-repeat-20261212-v1/closed.json)

## Which observations entered each decision?

| Stage | Available inputs | Evidence |
|---|---|---|
| Simulator setup | Fixed IO guides at 24 and 35 mm, right station, 32 mm lip, 0.8 mm stop, prescribed start perturbations | [Scene verification](../../training/revision_io_repeat/study.py) checks the same rack configuration as the original incident. Optional pickup and arrival payload-pose logging is disabled. |
| First choice | Two starting RGB images, nine measured joint values, fixed calibrations and candidate commands | [Before-motion predictions](../../outputs/revision-io-repeat-20261212-v1/issued.json) and [exact replay](../../outputs/revision-io-repeat-20261212-v1/replayed.json). The sensor path estimates the station from visible rack RGB, rebuilds the goal crop and computes the fingertip position from joints. |
| Independent check | Anonymous temporary folders containing only those two images and nine joint values, with order reversed | [Isolation receipt](isolated.json) and [implementation](../../training/revision_io_repeat/isolated.py). No job field, precomputed tip, stored crop, arrival or terminal data can be obtained from these folders. |
| Motor execution | Existing GRASP, CARRY and PLACE routines with camera calibration, known tab dimensions, RGB estimates and encoder feedback | [Replay check](../../training/revision_io_repeat/report.py) reconstructs each PLACE input and command from the recorded sensor streams. Complete tick-level GRASP and CARRY logs are unavailable. |
| Hindsight check | Actual wrist image and four pairs of finger samples at arrival for each alternative, same starting nest image and original transport weighting | [Reader and scorer replay](arrival.json). These post-pickup readings cannot be used to rank alternatives in advance. |
| Evaluation | Scene and collider bounds, object pose and velocities after withdrawal and settlement | [Terminal scoring code](../../training/fixture_seat_evaluation/terminal.py). The scene verification uses the authored dimensions solely to rule out setup errors. The terminal checks determine full seating and diagnose misses. |

All models were loaded from existing artifacts. No fit or selection step ran. The decision path operates on preloaded models with common file readers disabled during scoring. This check does not turn the simulation harness into a sandbox. The harness still needs the setup instructions, public goal, integrity metadata and evaluation data. The sensor-only replay tests whether those extra fields are needed to produce the scores.

## Recheck the records

Run from the repository root with the lab Python environment, previous sealed outputs and local DINOv2 cache. These checks require no new simulator motion.

~~~bash
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 XFORMERS_DISABLED=1
py="$HOME/miniconda3/envs/lab/bin/python"
"$py" -m training.revision_io_repeat.study audit
"$py" -m training.revision_io_repeat.isolated
"$py" -m training.revision_io_repeat.report
"$py" -m training.revision_io_repeat.arrival
"$py" -m pytest -q -p no:cacheprovider training/revision_{io_repeat,forecast,sliding,placement,grip,encoders,internals,routing,discovery,alignment,arrival,clearance,qualification,stage2,study}/tests training/fixture_seat_evaluation/test_terminal.py
sha256sum --quiet -c reports/revision-io-repeat-20261212/parent-v1.14.sha256
sha256sum --quiet -c reports/revision-io-repeat-20261212/before-grading.sha256
sha256sum --quiet -c reports/revision-io-repeat-20261212/SHA256SUMS
~~~
