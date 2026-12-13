# ReviseWAM matched-student development pilot

12 December 2026 · Architecture v1.0 §§12–14, 17–18 · Development only

**The auxiliary direct student is a necessary comparator.** The structured forecast tracked the teacher more closely than the plain direct predictor on average. Giving a direct predictor additional grip supervision produced the lowest mean error. Seed 2 accounts for much of this reversal. Keep all three endpoints. None of these results establishes a higher seating rate.

## What ran

The [build goal](../../plans/revision-study-build.md) and [fit entry point](../../training/revision_study/fit.py) define the comparison. Each seed used a frozen v3 base, grip reader and seating head. The same recorded pickup, command and compatible nest were supplied to every arm. The forecaster consumed no nest, and its fixed scorer received the nest. The direct students saw the nest when computing the logit. All arms used the same transport probabilities. Lift and arrival supervision were separate from the public forward call. GRASP, CARRY and PLACE stayed fixed.

- **Structured** trained a fresh G on the reader's arrival and lift codes using the three terms in §3.4. Its forecast passed through frozen V/Q.
- **Direct** learned the same teacher's final score by soft binary cross-entropy. This implementation uses a compact trainable nest CNN to match the number of trainable parameters.
- **Direct + auxiliary** added the same grip objective with unit weight to soft binary cross-entropy. The code heads are absent from its inference path. Its hidden width was reduced to keep the parameter budget close.

The three arms have 495,604, 495,633 and 495,933 trainable parameters respectively. Counting the full student and the frozen modules it needs for inference gives 1,277,019, 1,053,687 and 1,053,987 parameters. Structured has access to a pretrained scoring head. Equal trainable counts do not eliminate that difference. Fixed 2×2 max pooling on the 8×8 student feature maps preserves the original bins while allowing deterministic CUDA backward. The original model files are unchanged.

## What the measurements mean

Each seed used one seeded compatible nest draw per eligible development pickup. The 27 pickups come from two sessions. They are the same pickups across seeds, with different nest draws and teachers. The targets are computed from the recorded arrival hand and a separately recorded nest. No crossed outcome was executed. Lower error means closer agreement with the teacher.

| Arm | Probability MSE seed 0 | Seed 1 | Seed 2 | Mean MSE | Mean soft BCE | Mean transport-weighted MSE |
|---|---:|---:|---:|---:|---:|---:|
| Structured | 0.03391 | 0.00002 | 0.19025 | 0.07473 | 0.38614 | 0.05892 |
| Direct | 0.21174 | 0.16596 | 0.21150 | 0.19640 | 0.62361 | 0.15452 |
| Direct + auxiliary | 0.12926 | 0.00022 | 0.04720 | 0.05890 | 0.26194 | 0.04662 |

| Arm | Left MSE, 11 pickups | Right MSE, 16 pickups | Weighted choices matching structured, seeds 0 / 1 / 2 |
|---|---:|---:|---|
| Structured | 0.04566 | 0.09472 | Reference |
| Direct | 0.18268 | 0.20583 | 11 / 16 / 21 of 27 |
| Direct + auxiliary | 0.02796 | 0.08016 | 15 / 27 / 21 of 27 |

The plain direct predictor chose −12 mm on all 27 sampled development inputs for each seed. A **post hoc** sensitivity check varied only the compatible nest image, keeping each pickup fixed. It used 11 × 24 left and 16 × 72 right combinations per seed. Direct chose −12 mm on 1,416, 1,383 and 1,416 of 1,416 queries. On the remaining 33 queries it chose +12 mm. The structured and auxiliary students each changed their preferred command for all 27 pickups under some nest substitution in every seed. The test establishes sensitivity, with no measure of which change was correct. [Full branch scores](coverage.json) and [endpoint readback](readback.json) preserve the separate analyses.

## Eligibility, budget and checks

The historical 144/36 pickups and 224/96 preparations are intact. A same-side, exact-goal join gives 16,128 possible training pairs. All 128 additional training preparations are right-side. The provisional screen compares downsampled hand RGB and four finger ticks against preparations in other training sessions. Per side, each RMS distance is divided by the median nonzero nearest training distance for that modality. Take the RMS of the two scaled distances and apply the training leave-session-out 95th percentile. No radius was relaxed. Finger scales are small (1.09 and 0.82 micrometres in encoder units). Treat the filter as a proxy for support. It does not prove equivalent physical handoffs.

| Side | Train retained at −12 / +12 / +32 mm | Development retained at −12 / +12 / +32 mm |
|---|---|---|
| Left | 15 / 16 / 13 of 24 each | 4 / 5 / 2 of 6 each |
| Right | 18 / 21 / 20 of 24 each | 5 / 6 / 5 of 6 each |

The rule retained 103 training and 27 development pickups. Prepared hold coverage was 213/224 and 87/96 as a separate diagnostic. The screen gates the pickup hand. All same-stratum nest images remain available. See [support](../../outputs/revision-study-pilot-20261212-v1/support.json) and [inventory](../../outputs/revision-study-pilot-20261212-v1/inventory.json).

The one-batch gate used 16 records per seed and one update per student. Six independent scorer checks differed by at most 9.54 × 10⁻⁷. The pilot restarted learners from scratch for 45 epochs of seven batches (six of 16, one of seven), or 315 updates and 4,635 draws per student and seed. Canonical transforms, AdamW, the §17.3 learning rate, weight decay and gradient limit were fixed. No checkpoint selection took place. All 138 frozen tensors per seed matched after training. A fresh process reloaded every endpoint, verified the recorded training group order, recomputed the scores and checked identical targets and transport across arms.

| Cost | Structured | Direct | Direct + auxiliary |
|---|---:|---:|---:|
| Optimizer loop seconds, three seeds combined | 9.26 | 7.56 | 9.23 |
| Peak allocated GPU MiB, maximum across seeds | 191.7 | 193.6 | 193.6 |

The shared CPU teacher computed 3,667 / 3,662 / 3,681 distinct training crosses and 27 development crosses per seed. Each seed also had 103 training and 27 development base rollouts and lift reads, plus two separate parity checks. The pilot took 102.8 seconds including preparation. The one-batch gate and later audits are separate. The study added zero simulator attempts and zero new recordings.

## Decision and next evidence

Keep the incumbent unchanged. The eligible development archive contains no complete, independently judged three-command panels for these crossed starts. Under §§9–10, the set-failure check and executed observed-hand substitution remain unresolved. Do not count unavailable alternatives as misses. The next development protocol needs fresh disjoint reset blocks, a verified handoff, the three shared executions per start, sealed choices and independent post-withdrawal scoring. Compare both direct controls. Review the nearly constant plain direct ranking before assigning a mechanism. Keep B/C closed. No new target, adaptation or confirmation is authorized by these metrics.

## Reproduction

Use the restored host and the [v1.0 baseline](../../outputs/revision-study-baseline-20261212/). The archived training and output paths are required along with the new package. The 38 package tests cover the gate contracts. The scripts below reproduce the diagnostics without fitting. The second script is pinned to the recorded pilot.

~~~bash
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
py="$HOME/miniconda3/envs/lab/bin/python"
"$py" -m pytest -q -p no:cacheprovider training/revision_study/tests
"$py" -m tools.revision_study_audit pilot-20261212-v1 | cmp - reports/revision-study-pilot-20261212/readback.json
"$py" -m tools.revision_study_coverage | cmp - reports/revision-study-pilot-20261212/coverage.json
~~~

For an independent refit use unused run IDs. The pilot checks the earlier gate and its source index. Runs refuse an existing directory. Partial runs should be retained and replaced with a new ID.

~~~bash
"$py" -m training.revision_study.fit my-gate --device cuda
"$py" -m training.revision_study.fit my-pilot --device cuda --pilot-after my-gate
~~~

[Gate seal](../../outputs/revision-study-gate-20261212-v1/complete.json) · [Pilot protocol](../../outputs/revision-study-pilot-20261212-v1/protocol.json) · [Fit source hashes](../../outputs/revision-study-pilot-20261212-v1/sources.json) · [Pilot file hashes](../../outputs/revision-study-pilot-20261212-v1/complete.json) · [Audit code](../../tools/revision_study_audit.py) · [Sensitivity code](../../tools/revision_study_coverage.py)
