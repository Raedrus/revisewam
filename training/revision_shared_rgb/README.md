# Frozen RGB comparison · Phase 1

[Registered design](../../plans/revision-shared-rgb.md) · [Results and decision](../../reports/revision-shared-rgb-20261213/README.md)

The only intervention is in [collect.py](collect.py). Both arms render and save the live reset. The shared arm sends the original decision views into initial localization. Both arms pass the same live joint vector, and every later observation comes from the current run. Neither the scheduled command nor camera source is chosen from an outcome. The harness executes the complete menu in preassigned order. Its score for v3 comes from the branch the sealed ranker picked.

## Evidence chain

1. [protocol.py](protocol.py) binds the plan, scenario templates, frozen dependencies, collector and ranker to the manifest before capture. Starting jitter is for scene setup only. Positions, layout, stop settings and session identifiers never enter the model.
2. [rank.py](rank.py) reloads the pinned v3 panel. The decision packet is built from workspace and wrist images plus nine joints. Station selection is visual. A calibrated station and its rectified destination crop are derived inside the sensor path. The learned scorer and motor routines do not receive the known setup pose. The saved setup-derived nest crop is ignored. Reverse-order replay is required before motion.
3. [collect.py](collect.py) uses the existing fixture builder with privileged grasp-trajectory logging disabled. Each condition has one capture process and one execution process with a full scene reset for each of 18 branches. The runner records a terminal physical receipt after withdrawal and 45 settling ticks. Each branch has an independent trace and live-image receipt. The raw trial tree stays under `outputs/revision-shared-rgb-20261213-v1/`.
4. [sensors.py](sensors.py) checks which camera pair reached the controller, equal starting joints and exact PLACE targets. It recomputes the lift correction from wrist RGB plus lift joints. It rereads all live reset packets with the frozen policy for diagnosis only. The observation at command 90 uses that joint sample and the sensor-derived target. The program reads no terminal verdicts, and seals the measurements before independent grading.
5. [diagnostics.py](diagnostics.py) additionally reconstructs the commanded pickup XY from the estimated tab center, orientation and public offset, following the existing breakaway routine. This measures a change in setpoint, not tracking or true object displacement.
6. [evaluate.py](evaluate.py) checks membership, chronology, geometry and joint alignment, reproduces the sealed rankings, checks each motion trace and independently rescores the settled state. [results.py](results.py) computes the paired tables and RQ3 screen. [figure.py](figure.py) displays branch counts using the sealed choices. The analysis modules are separately archived. The pre-motion registration covers the decision rules, collection and ranking code.

## Reproduce from preserved receipts

Run at the repository root on the original lab environment. These verification commands do not launch Isaac Sim or refit a model. They require the local evidence, including the original pilot and camera and joint files. Existing output tables must match on re-execution.

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py="$HOME/miniconda3/envs/lab/bin/python"
g=reports/revision-shared-rgb-20261213
sha256sum --quiet -c "$g/parent-v1.20.sha256"
sha256sum --quiet -c "$g/SHA256SUMS"
"$py" -m pytest -q -p no:cacheprovider training/revision_shared_rgb/tests
for stage in sensors diagnostics evaluate results audit figure; do
  "$py" -m "training.revision_shared_rgb.$stage" || exit 1
done
```

The acquisition sequence was `protocol`, `collect capture 3`, `rank`, then `collect execute 3` in this package. Three simulator processes handled distinct scheduled conditions concurrently. The sensor audit followed completed traces while the remaining conditions ran. Do not reuse the output root or attempt IDs for a new study. No fitting or independent confirmation procedure is included.
