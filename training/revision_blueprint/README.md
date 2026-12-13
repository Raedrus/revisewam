# ReviseWAM v1.0 development implementation

[Results](../../reports/revision-blueprint-20261213/README.md) · [Repeat plan](../../plans/revision-blueprint.md) · [Training plan](../../plans/revision-blueprint-fit.md) · [Model manifests](../../outputs/revision-blueprint-20261213-v1/shadow/fit.json)

This package runs independently of the incumbent. Outputs live in `outputs/revision-blueprint-20261213-v1`. The source data, checkpoints and cached DINOv2 repository are required to reproduce the study. They are local artifacts outside the code package.

| File | Responsibility |
|---|---|
| [repeat.py](repeat.py) | Reuse the eleven registered reset prescriptions with unique runs, seal scores, verify complete menus and compare winners. |
| [branches.py](branches.py) | I1 mixture arithmetic, I2 region pooling, I3 set risk, I4 substitution and I5 losses. |
| [discovery.py](discovery.py) | Compare placement corrections and extra hand features in grouped folds. |
| [archive.py](archive.py) | Forecast added coordinates within public command/station groups and train the matched I5 comparison. |
| [fit.py](fit.py) | Validate parent artifacts and source hashes, write the protocol before optimization, then fit separate models and seal the selection. |
| [replay.py](replay.py) | Compute all shadow choices using only camera images and joint readings, check the original frozen paths and seal the scores. |
| [report.py](report.py) and [check.py](check.py) | Join grades after replay, independently count seats, check splits, source hashes, identities and uniform forecast parity. |

## Recheck without motion or training

From the project root, with the original lab environment and local archives, run the following. The sealed outputs are compared byte for byte or by their original hashes.

~~~bash
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 XFORMERS_DISABLED=1
py="$HOME/miniconda3/envs/lab/bin/python"
"$py" -m training.revision_blueprint.repeat audit
for phase in replay report check figure; do
    "$py" -m training.revision_blueprint."$phase"
done
"$py" -m pytest -q -p no:cacheprovider training/revision_{blueprint,io_prepick,io_step90,io_timing,io_repeat,forecast,sliding,placement,grip,encoders,internals,routing,discovery,alignment,arrival,clearance,qualification,stage2,study}/tests training/fixture_seat_evaluation/test_terminal.py
sha256sum --quiet -c reports/revision-blueprint-20261213/parent-v1.18.sha256
sha256sum --quiet -c reports/revision-blueprint-20261213/SHA256SUMS
~~~

## Recorded execution order

The write-once campaign ran `python -m training.revision_blueprint.repeat` with one stage per invocation in the order `plan capture lock issue replay execute evaluate close audit`. The interrupted execute stage resumed only after excluding all completed work and verifying that no partial attempts existed. The experiment then ran `python -m training.revision_blueprint.fit`, followed by the readback sequence above. The study directory and fit directory are exclusive to this run. The repeat plans, selection criteria and archived labels are development evidence. A new study needs its own output identity and explicit cohort membership.

The frozen DINOv2 checkpoint hash, source files, exact split lists, fold IDs and teacher hashes are in the [fit protocol](../../outputs/revision-blueprint-20261213-v1/shadow/protocol.json). Each seed contains fit logs, per-fold states, a sealed reader, forecast mappings, risk weights and matched objective checkpoints. The [selection record](../../outputs/revision-blueprint-20261213-v1/shadow/screen.json) records failed and passed tests. The activation of an experimental model requires a new independent decision under the master architecture.
