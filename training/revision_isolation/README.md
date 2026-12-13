# Replaying Phase 2C

[Report](../../reports/revision-isolation-20261213/README.md) · [Pre-motion design](../../plans/revision-isolation.md) · [Phase 2B](../revision_pool_a2/README.md)

These commands read saved sensor records in the original lab environment. They require the frozen model panel, local DINOv2 cache and output archives. The report writers check existing bytes on replay. Run at the repository root.

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 XFORMERS_DISABLED=1
py="$HOME/miniconda3/envs/lab/bin/python"
g=reports/revision-isolation-20261213
sha256sum --quiet -c "$g/parent-v1.23.sha256"
sha256sum --quiet -c "$g/SHA256SUMS"
"$py" -m pytest -q -p no:cacheprovider training/revision_isolation/tests
for stage in integrity forecast measure boundary results audit blind pairing figure close; do
  "$py" -m "training.revision_isolation.$stage" || exit 1
done
```

## Acquisition and access

The one-time sequence was `protocol`, `collect capture 2`, `forecast --issue`, `integrity`, `collect execute 2`. Each stage ran as a Python module in this package. Every block used a separate Isaac Lab session for its captures and another for its motions. No more than two ran concurrently. Keep this output root closed. A fresh experiment needs a new allocation and directory.

- [protocol.py](protocol.py) verifies the parent archive and seals the schedule, plan, acquisition, measurement, skills, model definitions and camera sources in `outputs/revision-isolation-20261213-v1/`. Each trial has a physical scene and a predetermined source for the motor's initial images. Their opaque keys are bookkeeping. Crossed assignments occur only on the two visually different bare stops at identical nominal geometry.
- [collect.py](collect.py) constructs the stop and pads. Their static visual and physical transforms go to separate integrity records. There is no tab-state readback. [integrity.py](integrity.py) checks setup and stereo localization before motion. The only setup-derived intervention at the motor boundary is which sealed images are replayed. This is an experiment with controlled inputs, outside any deployment policy.
- [forecast.py](forecast.py) obtains two initial image crops and measured joints. The public destination, +12 mm command and forward kinematics complete the input. The lift latent is predicted. DINOv2 uses both crops for a separate retrieval diagnostic. Frozen v3 runs on its original inputs. A reverse reread and a reverse forward pass check order. The issue receipt binds the start receipts and full feature bank before execution.
- [motor.py](motor.py) invokes original Pool A routines. RGB localization uses calibrated cameras and known tab appearance. GRASP uses a fixed slide and measured joints. The lift wrist correction assumes nominal tab dimensions. CARRY moves to the public hover destination. [measure.py](measure.py) replays individual targets and verifies sources, chronological receipts and measured histories. It computes diagnostic silhouette fits and observed v3 codes after collection.
- [boundary.py](boundary.py) reconstructs the forecast inputs independently from raw pixels and joint ticks in reverse order. The reader receives the 128-square wrist crop and four ticks of finger positions and sums. Placement head hooks reject calls during this replay. Common Python file reads are blocked during forward calls and motor replay. This checks the exercised paths. It cannot certify every historical training example or future integration.

## Evaluation

[results.py](results.py) aggregates three repeats within each physical scene and capture source. The 64 rows in `cells.csv` include crossovers. Only the 48 own-frame rows in `starts.csv` enter the model comparisons. A gap is a reporting stratum. For primary condition matching, the bank holds six other-block donors per query. For continuous retrieval there are 18 other-block donors per query and 12 inner donors after also excluding a donor's block. Tied nearest neighbors share credit. The reader comparison uses componentwise medians of the four observed code values. The pre-pickup v3 comparison uses the sealed forecast. Both compare representations, with no fitted decoder.

[audit.py](audit.py) independently reconstructs localization and decision checks from individual records, including direct distance calculations. [blind.py](blind.py) removes gap stratification in a supplementary sensitivity check with 12 primary or 36 full-bank donors. [pairing.py](pairing.py) compares changes in forecast and measured codes and swaps only the targets at scoring time. [figure.py](figure.py) plots the fixed primary contrast and controls. The analysis programs are included in the final ledger. The pre-motion lock separately binds the decision rules and data acquisition. Preserve the output tree, especially the measured and issued ledgers linking individual trial and start receipts.
