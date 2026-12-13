# ReviseWAM Stage 2 · Which failures could a better grasp choice prevent?

12 December 2026 · Isaac Sim 5.1 · Fresh Fixture B development starts · Three reset blocks

**Keep the incumbent.** Only 11 of 18 starts had a successful command in the tested bank. The incumbent, the direct student with grip supervision and the RGB gap rule each selected all 11. In fact, all three agreed on the command at every start across seeds. The experiment gives no evidence here that deploying an explicit grip forecast improves selection over those alternatives.

## First-choice seating

Each entry counts the settled outcomes of the 18 commands selected before pickup. All branches were executed once. Both seat-only and transport-weighted rankings gave the same success counts. The table reports the primary transport-weighted results.

| Policy | Seed 0 | Seed 1 | Seed 2 | Avoidable misses by seed |
|---|---:|---:|---:|---|
| Structured grip forecast | 11 | 11 | 7 | 0 / 0 / 4 |
| Direct utility | 4 | 4 | 4 | 7 / 7 / 7 |
| Direct with auxiliary grip loss | 11 | 11 | 11 | 0 / 0 / 0 |
| Prior v3 incumbent | 11 | 11 | 11 | 0 / 0 / 0 |

The analytic RGB gap rule achieved 11/18 and the rigid RGB rule achieved 7/18. Fixed −12, +12 and +32 mm achieved 4, 5 and 2 seats respectively. The plain direct model always chose −12 mm. Its performance equals that fixed choice. The auxiliary arm also differs in width and training objective, so the comparison alone cannot identify the effect of auxiliary labels.

| Structured minus comparator | Block 0 | Block 1 | Block 2 | Equal-block mean |
|---|---:|---:|---:|---:|
| Direct | +16.7 pp | +38.9 pp | +38.9 pp | +31.5 pp |
| Direct with auxiliary grip loss | 0.0 pp | −11.1 pp | −11.1 pp | −7.4 pp |

Each block averages paired differences over seeds and six conditions. Structured won/lost/tied against direct on 7/0/11, 7/0/11 and 3/0/15 starts by seed. Against direct with auxiliary supervision the corresponding counts were 0/0/18, 0/0/18 and 0/4/14. Three reset blocks support a descriptive comparison only.

## I3 · Coverage and confidence

All 54 simulated grasps lifted and arrived. Eleven branches seated, 43 failed and none was a partial seat. Each successful start had exactly one seated branch.

| Start condition | Starts with a seat / 3 | Successful offset when available |
|---|---:|---:|
| Left, near lip, free | 1 | −12 mm |
| Left, far lip, free | 0 | None |
| Right, near lip, free | 3 | −12 mm |
| Right, far lip, free | 3 | +12 mm |
| Right, near lip, close stop | 2 | +12 mm |
| Right, far lip, close stop | 2 | +32 mm |

Five of the seven all-failed starts were on the left. On the 21 branches of all-failed starts, all 21 failed the flushness check and 17 had a terminal jaw opening below 45 mm despite sufficient withdrawal height. Four ended with open jaws. These flags overlap. They cannot reconstruct the full contact sequence or distinguish the controller's release conditions. The structured model's maximum weighted scores were 0.811–0.889 on those seven starts across seeds. Their corresponding warning scores (one minus the maximum) were small despite universal failure. These are descriptive warning diagnostics. No detector was trained or calibrated.

## I4 · Replace only the forecast grip

For each of the three executed commands at each start, read the measured arrival wrist image and four finger ticks. Retain the same frozen scorer, requested nest and predicted transport. This substitution uses future evidence and is available only for retrospective diagnosis.

| Forecast replaced | Seed | Seated before → after | Rescues | Harms | Persistent avoidable misses |
|---|---:|---:|---:|---:|---:|
| Structured | 0 | 11 → 10 | 0 | 1 | 0 |
| Structured | 1 | 11 → 11 | 0 | 0 | 0 |
| Structured | 2 | 7 → 10 | 4 | 1 | 0 |
| Incumbent | 0 | 11 → 10 | 0 | 1 | 0 |
| Incumbent | 1 | 11 → 11 | 0 | 0 | 0 |
| Incumbent | 2 | 11 → 10 | 0 | 1 | 0 |

All four structured seed-2 rescues were right-side close-stop starts in blocks 1 and 2. For example, in [block 1, far lip](../../outputs/revision-study-stage2-dev-20261212-v1/starts/63748ba36aff6fa5bf83/start-workspace.png) the forecast chose [+12 mm, failed](../../outputs/revision-study-stage2-dev-20261212-v1/scoring/7305f71bd0d3b488a18e/settled-outcome.png). Substitution chose [+32 mm, seated](../../outputs/revision-study-stage2-dev-20261212-v1/scoring/638ca5225719dd77ae04/settled-outcome.png). The harmful switch for seeds 0 and 2 occurred on the same block-2 left/near/free start, from −12 to +12 mm. This is a seed-dependent forecasting issue. The observed hand is itself imperfect as a selection signal.

## Decision

The first bottleneck is command coverage, most visibly on the left. Before revising the model, repeat matched left/right free pickups on a new development schedule and log the existing PLACE routine's minimum tip height, lateral deviation, finger gap, release and stall flags. Preserve the original three commands and the terminal criterion. The existing runner did not save those internal PLACE diagnostics. A ranking-only change cannot recover these seven recorded failures. The next controlled guide and nuisance comparison should use starts with demonstrated seating opportunity. Retain both direct controls and the incumbent. There is no current basis for enabling I1, training an I3 detector on these same rows, or claiming discovery of a missing hand target.

## What was measured

The unit of comparison is a reset block. Each of three fresh jitter draws was shared across six conditions. Both sides used free pickups with near and far lips. The right side also used the 0.8 mm stop with both lip positions. Left pickup remained free under the existing controller contract. This compact study omitted the far-stop condition. The [protocol](../../plans/revision-stage2.md) fixed the schedule before capture. The new identities and reset offsets were checked against 35 historical files, including reserved C identities. The older B/C outcomes were excluded from this study.

All models used the same GRASP, CARRY and PLACE routines, camera conventions and command bank. The nine pilot endpoints and three v3 incumbents were frozen. A separate CPU process reproduced the full scores and choices for all 18 starts before execution. Each start had three shared simulator branches in randomized order, for 54 executions total. The 216 rows in [choices.csv](choices.csv) reuse those outcomes. The [execution table](executions.csv) has one row per attempted command. Ties favor the lower offset. The primary score multiplies predicted lift, arrival and seating probabilities. Seat-only results are retained separately.

The simulator supplied no object pose or terminal signal to the learned rankers. The fixed motor library used visual localization and calibration. The evaluator checked the seated footprint, keyed orientation, flushness, stability and withdrawal clearance using USD geometry and terminal PhysX state after 45 settling ticks. Only a fully seated tab counted. The readback verified the starting encoder arrays, exact-zero reset joint discrepancy reported by the runner, saved tip positions, branch identity, chronology, file hashes and terminal recomputation. The measured start joint difference was zero for every branch. RGB-derived tab position differed from the captured reference by a median of 0.322 mm and a maximum of 1.043 mm. The localization difference alone cannot establish physical displacement. The runner did not retain a second independent reset trace or raw camera timestamps.

## Evidence and reproduction

- [Acquisition and scoring sources](../../training/revision_stage2/) and [independent count audit](../../tools/revision_stage2_audit.py)
- [Frozen schedule](../../outputs/revision-study-stage2-dev-20261212-v1/manifest.json), [lock](../../outputs/revision-study-stage2-dev-20261212-v1/lock.json), [issued decisions](../../outputs/revision-study-stage2-dev-20261212-v1/decisions.json) and [independent readback](../../outputs/revision-study-stage2-dev-20261212-v1/independent-readback.json)
- [Per-branch scores, observations and outcomes](../../outputs/revision-study-stage2-dev-20261212-v1/results/rows.json), [paired and per-seed metrics](../../outputs/revision-study-stage2-dev-20261212-v1/results/diagnosis.json) and [closure receipt](../../outputs/revision-study-stage2-dev-20261212-v1/closed.json)
- [Pre-study master editions](../../outputs/revision-study-stage2-dev-20261212-v1/parent-edition/). The two root document hashes in the previous pilot inventory describe these v1.1 copies. The active master records Stage 2 as v1.2.

On the restored research host, run the following from the checkout root. The audit verifies the sealed outputs, recomputes each terminal verdict and checks the counts and tables. All 90 tests passed across the two study packages and the independent terminal evaluator.

~~~bash
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py="$HOME/miniconda3/envs/lab/bin/python"
"$py" -m pytest -q -p no:cacheprovider training/revision_study/tests training/revision_stage2/tests training/fixture_seat_evaluation/test_terminal.py
"$py" -m tools.revision_stage2_audit
sha256sum -c reports/revision-study-stage2-20261212/parent-v1.1.sha256
sha256sum -c reports/revision-study-stage2-20261212/SHA256SUMS
~~~

The local simulation directory and its parent checkpoints are required. The records are write-once. Do not issue or execute this closed panel again. A future capture requires its own run ID, fresh resets, protocol and lock.
