# Replaying the frozen Pool A2 pilot

[Results](../../reports/revision-pool-a2-20261213/README.md) · [Pre-motion protocol](../../plans/revision-pool-a2.md) · [Earlier archive audit](../revision_pool_a_audit/README.md)

## Verification from saved observations

Use the original lab environment and output tree at the repository root. The CUDA replay uses the pinned local DINOv2 weights. No training or simulator process is launched by these commands. The analysis checks for byte equality when a recorded result already exists.

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 XFORMERS_DISABLED=1
py="$HOME/miniconda3/envs/lab/bin/python"
g=reports/revision-pool-a2-20261213
sha256sum --quiet -c "$g/parent-v1.22.sha256"
sha256sum --quiet -c "$g/SHA256SUMS"
"$py" -m pytest -q -p no:cacheprovider training/revision_pool_a2/tests
for stage in integrity forecast measure results audit sensitivity figure; do
  "$py" -m "training.revision_pool_a2.$stage" || exit 1
done
```

The saved episode tree is `outputs/revision-pool-a2-20261213-v1/`. Keep the source archive, original collection scripts, camera and motion definitions, v3 pilot panel, DINOv2 cache and previous master edition. The ledger at the report root indexes the source, reports and acquisition receipts. The measurement ledger binds all the per-attempt sensor receipts. The raw inputs are held in the local outputs tree.

## How the experiment ran

1. [protocol.py](protocol.py) verifies the earlier archive and locks the design, seed, 32 starts, 96 trial IDs, schedule and frozen source hashes. [collect.py](collect.py) runs one headless Isaac process per block per phase, with at most two concurrent sessions. It builds the original tab, cameras and arm on a rack-free table and adds matched kinematic elements. Positions use the tab-aligned coordinate frame at setup. Static transform logs flow to [integrity.py](integrity.py) alone for checking. All tab pose writes are setup commands.
2. The acquisition sequence was `protocol`, `collect capture 2`, `forecast --issue`, `integrity` and `collect execute 2`. The preflight checked all starts before execution. The motion phases must not be reissued under this root. A new study needs new IDs, allocation and locks.
3. [forecast.py](forecast.py) constructs sensor packets from RGB and measured joints. With fixed +12 and the public right goal, frozen v3 predicts the arrival grip. The workspace and wrist streams also yield the prior RGB grids and frozen 4 × 4 DINOv2 grids. No nest or outcome is provided. The reverse disk read is restored to original batch order to check repeatability. The features and forecast arrays are sealed before execution. The binary placement scorer is inapplicable without a destination rack.
4. [motor.py](motor.py) imports the source-verified Pool A localization, GRASP, wrist correction and CARRY routines unchanged. The commanded offset is a scheduled public intervention. The model cannot change it. Each repeat renders its own live reset for comparison and uses the originally sealed RGB pair for table localization with equal live joints. Measured lift wrist RGB determines the carry correction. The servo sees measured joints, with no extra contact-stage camera reads. The only other observations are live at lift and arrival. The pilot evaluates lift and carry flags using the original encoder criteria.
5. [measure.py](measure.py) independently reconstructs the motion using the recorded sensor history and original software. It checks every joint target, capture boundary, seal, source, start and attempt receipt, and uses the frozen v3 reader on the wrist crop and four finger ticks. The earlier [silhouette inversion](../revision_pool_a_audit/geometry.py) provides geometric diagnostics. No pose is supplied to a policy or trained target. Block numbers in reports begin at one. Repeats and within-block motion order begin at zero and one respectively.
6. [results.py](results.py) checks three-repeat contrasts against the predeclared signs, separation, minimum effect, longitudinal movement, segmentation and color controls. For a fixed gap, 16 starts supply queries. Each query uses 12 other-block references. For v3 residuals, each donor uses eight remaining starts outside both held blocks. Equal-distance ties share weight. The initial and observed-code neighbors are selected independently. Per-seed measured grip codes are componentwise medians over the repeats. The comparison is a descriptive retrieval test. The unit of evidence is the independent layout draw.
7. [audit.py](audit.py) recomputes the complete-cohort gates and errors by direct indexing. It also compares the sensor-derived pickup targets. [sensitivity.py](sensitivity.py) checks same-finish recapture variation against changed finish. This latter diagnostic followed grading and did not change the original gates. [figure.py](figure.py) displays every matched comparison.

The registration binds acquisition and motor sources and the decision rules. The post-run ledger separately binds the analysis implementation and verification results. The seven package tests are included in the 270-test regression run.
