# ReviseWAM · Single confirmation and standalone inference

The [registered plan](../../plans/revision-confirmation.md) defines the sample and the only eligible candidate. See the [decision and audit](../../reports/revision-confirmation-20261213/README.md) and [paper draft](../../reports/revision-confirmation-20261213/paper.md). v1.30 remains intact.

## Use the endpoint

The [extracted inference archive](../../outputs/revision-confirmation-20261213-v1/sensor-policy.zip) is independent of historical datasets. Verify its SHA-256 against [portable.json](../../reports/revision-confirmation-20261213/portable.json), extract it, and follow its README. It contains the frozen models, DINOv2 source subset and checkpoint, Python imports, memory and a single ungraded example. The tested environment was the local lab Python with CUDA. Python libraries, drivers and Isaac Sim are external. Explicit modes permit inspection of either arm regardless of promotion. Only the simulator demonstration's default mode consults the scoped release.

From this checkout, use the original environment and pinned local DINOv2 cache.

```bash
cd /media/rae/Fuwei/TheOneWAM
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 XFORMERS_DISABLED=1
py=/home/rae/miniconda3/envs/lab/bin/python
module=training.revision_confirmation
sample=outputs/revisewam-demo-20261213-v2/start
"$py" -m "$module.policy" "$sample" --seed 0
"$py" -m "$module.policy" "$sample" --seed 0 --rollback
"$py" -c 'from training.revision_confirmation.release import default_mode; print(default_mode())'
```

For Python applications, construct `Policy(seed)` once. Call `predict(workspace, wrist, joints, rollback=False)` with uint8 RGB arrays from the two calibrated cameras and the measured float32 vector of nine joints. Inspect command, route, support, scores and identity. The candidate explicitly includes v3 as fallback. The rollback uses v3's prediction everywhere and still checks the shared encoder. This research endpoint supports only the calibrated right station. The command is an offset in mm. It has no access to a simulator handle, draw ID, object pose, gap, guide order, archived result or future observation. Calibration, known station locations, camera conventions, kinematics and the three commands are fixed priors.

The checkout also contains [demo.py](demo.py), which launches an unscored single-choice Isaac demonstration with the same skills. It requires the historical scene template, fixed local skill scripts and Isaac Lab. It takes a new output path via `--out`, an optional setup via `--scene` and `--mode default|candidate|v3`. The setup is for the simulator only. The completed [example video](../../reports/revision-confirmation-20261213/live-demo.mp4) includes a third camera for display. No demonstration is part of the study.

## Evidence map

| Step | Source | Check |
|---|---|---|
| Export | [export.py](export.py), [policy.py](policy.py) | Rebuild radius from 12 fixed RGB pairs, compare all memory arrays and 72 candidate or rollback score vectors |
| Register | [protocol.py](protocol.py) | Preserve hashes, regenerate all draws, check overlap and rotation |
| Observe and rank | [collect.py](collect.py), [rank.py](rank.py) | Seal 216 observations and 14,256 seed-by-arm choices, verify on stripped inputs in reverse |
| Execute | [setup.py](setup.py), [record.py](record.py) | Same scene, skills and observation protocol as 3C, only two concurrent workers |
| Replay | [sensors.py](sensors.py), [boundary.py](boundary.py) | Verify live joint feedback and skill commands, seal measured-hand diagnostics before terminal readback |
| Grade | [evaluate.py](evaluate.py), [terminal checker](../fixture_seat_evaluation/terminal.py) | Replay all starts, verify reset, support, settlement and each individual verdict |
| Decide | [results.py](results.py), [gates.py](gates.py), [audit.py](audit.py) | Count all menus and independently reconstruct the decision from issued actions and raw checks |
| Verify | [exact_integrity.py](exact_integrity.py), [close.py](close.py), [release.py](release.py) | Check split, clocks, exact raw predictions, neighbor selection, hashes and scoped default |

Registration pinned the protocol, policy, collection, grading and analysis code. Supplemental custody, packaging, display and reporting tools are separate and have no route into inference. Some modules are symlinks to the exact selective study implementations with package-relative imports. Preserve symlinks on checkout. The original run and every raw receipt are under [the confirmation root](../../outputs/revision-confirmation-20261213-v1). The recovery script and service launcher there are historical records.

## Recheck without simulating or fitting

Use the variables above on the original workstation. The full check requires the local ignored artifacts including raw captures and the unchanged parents. The final digest index binds the nested manifests. Rechecking computed tables uses byte-equal writes only.

```bash
sha256sum --check --quiet reports/revision-confirmation-20261213/SHA256SUMS
"$py" -m "$module.export" --check
"$py" -m "$module.demo_audit"
"$py" -m "$module.precision_audit"
"$py" -m "$module.custody"
"$py" -m "$module.crosscheck"
"$py" -m "$module.exact_integrity"
"$py" -m "$module.close"
```

The [registered preflight](../../reports/revision-confirmation-20261213/preflight.txt) and [additional tests](../../reports/revision-confirmation-20261213/custody-tests.txt) have separate receipts. Avoid launching protocol, collection or ranking against the sealed study. The precomputed data let a reviewer independently compare every action without another simulation campaign.
