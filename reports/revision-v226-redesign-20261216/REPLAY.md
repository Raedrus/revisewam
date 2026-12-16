# Reproduce the grip forecast comparison

Run the following from the ReviseWAM root. The portable verifier needs Python 3.11 or later and the project's cryptography dependency. It reads the signed predecessor reports and source files. It never starts Isaac Sim, trains a model or reads a seating grade.

```bash
python -B handoff/check_v226_redesign.py
```

It checks the acquisition roster, chronology, signed source history, pairing, membership of both training sets, target hashes, training counts and every forecast packet. It reconstructs errors from the binary forecasts, checks the matched and cross-rack results, verifies the offline ranking counts, and reconciles the signed command census. A portable check attests to the records. Independent re-execution of the recorded commands needs the local motor packets and weights.

For a full numerical replay on the lab host, use the original Python and PyTorch environment, cached frozen DINOv2 and actor weights, and all original local sensor archives. Set the same thread counts as the initial run. This mode re-extracts sensor features, refits the two sets of coefficients, checks the exact predictions, recomputes the shadow rankings, and replays actor proposals and drive writes against the recordings. It does not collect replacement trials or authorize a new comparison.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD"
"$HOME/miniconda3/envs/lab/bin/python" -B handoff/check_v226_redesign.py --full
```

## Evidence map

| Question | Records and code |
|---|---|
| What was fixed before collection? | [Design](../../plans/revision-v226-redesign.json), [ordered assignments](assignments.json), [allocation](v226-redesign-allocation.json) |
| Which starts belong to which role? | [Signed sensor sources](v226-redesign-sources.json), [parent history](lineage.json), [role checks](../../training/revision_v226_redesign/lineage.py) |
| What reached each optimizer? | [Readout contract](../../plans/revision-v226-redesign-readout.json), [implementation seal](fit-scope.json), [source rosters and digests](optimizer-inputs.json), [fit traces](trained.json) |
| How does the model see a pickup? | [Camera worker](../../training/revision_v226_redesign/camera.py), [image compression and inputs](../../training/revision_v226_redesign/visual.py), [learning](../../training/revision_v226_redesign/learn.py), [isolated learner](../../training/revision_v226_redesign/worker.py) |
| What was locked before arrival grips were decoded for scoring? | [Pre-motion inputs](test-starts.json), [prediction hashes](predictions.json), [frozen release rankings](shadow.json), [arrival observations](test-hands.json) |
| What happened on each comparison? | [Scores and masks](results.json), [cross-rack check](repeatability.json), [midpoint and change](attribution.json), [motor audit](motors.json) |
| How can I inspect the interaction? | [Offline view](inspect.html), [view source](../../training/revision_v226_redesign/inspection.py), [independent reconstruction](../../handoff/check_v226_redesign.py) |

The acquisition host knows the assigned setup, condition, rack and goal. It uses them to run the experiment, enforce disjoint roles, build matched training pairs, and score the results. The forecaster receives a single pre-motion sensor observation and hypothetical commands. The optimizer receives anonymous pairing and grouping for training only. It cannot query the test bank, recover a task label from a filename, or take a gradient from the downstream release scorer. The stored evaluation trajectories already existed when the offline forecasts were computed. The sealed order concerns access to hand evidence for scoring. There was no live forecast-driven grasp choice.

## Numerical files

The three binary arrays contain row-major little-endian 64-bit floats. Only usable pre-motion packets occupy a row. Use `entries[i].position` from [predictions.json](predictions.json) to find it. Each proposal list is in the registered order. Each row of [test-hands.json](test-hands.json) provides a factual command index, gate status and observed code when available.

| File | Dimensions after the row index |
|---|---|
| [grips.f64](grips.f64) | 2 training mixtures × 7 commands × 4 readers × 3 seeds × 13 methods × 4 coordinates |
| [probabilities.f64](probabilities.f64) | 2 mixtures × 7 commands × 4 readers × 3 seeds × 8 neural arms × 4 prior cells |
| [frozen.f64](frozen.f64) | 7 commands × 4 readers × 3 seeds × 4 historical methods × 4 coordinates |

The empirical per-command mean is reconstructed from [practice hands](practice-hands.json) using the exact training roster for each condition. Average the three seeds inside each reader, subtract its own observed grip and square before averaging over coordinates and readers. Give each independent test setup equal weight. Numbers in four-dimensional reader space have no direct conversion to physical millimetres.

The raw recordings and the two fitted coefficient banks reside under `outputs/revision-v226-redesign-20261216/`. They are local artifacts outside the portable report. Source and model digests bind them to this experiment. Keep the earlier I-08 and all I-09 evaluation records retired. Running the acquisition or registration entry points again would not constitute a replication.
