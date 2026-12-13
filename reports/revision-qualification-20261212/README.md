# ReviseWAM development study · How the destination changes pickup

12 December 2026 · Isaac Sim 5.1 · Fixture B · [Interactive comparison](comparison.html) · [Master §§21.7–21.8](../../REVISEWAM_ARCHITECTURE_MASTER.md#s21-7)

**Keep the incumbent. Test pickup clearance next.** The receiving rack can lie in the path of the tab during GRASP. Moving the rack edge changed the delivered grip before PLACE started. The frozen reader could distinguish the arrivals. The pre-pickup predictor gave them almost the same code. On the right, the same incumbent already switched correctly as the working guides moved. Even the original v2 system solved that comparison.

These are development results from three separate simulator studies. They establish a mechanism worth testing and a limitation of the training archive. They do not establish a policy improvement, autonomous target discovery or hardware performance.

## Three decisions in order

Each study used **three new reset blocks** with a reserved third repeat. A start is one scene within a block. All three commands ran in randomized order from that start. Policies and seeds share the same executions. The 42 starts are clustered within nine blocks, and the three studies answer different questions.

| Protocol and evidence | Starts × 3 | Starts with a seated command | Result |
|---|---:|---:|---|
| [Coverage](../../plans/revision-coverage.md) · [executions](coverage-executions.csv) · [choices](coverage-choices.csv) | 12 × 3 | 9/12 | Right passed both lip checks. Three empty sets on the left. |
| [Guide and base](../../plans/revision-guide-qualification.md) · [executions](guide-executions.csv) · [choices](guide-choices.csv) | 12 × 3 | 3/6 left, 6/6 right | Base changed pickup on the left. Both guide settings had a unique, opposite winner on the right. |
| [Finish and rim](../../plans/revision-nuisance-qualification.md) · [executions](nuisance-executions.csv) · [choices](nuisance-choices.csv) | 18 × 3 | 18/18 | All 12 finish or rim comparisons retained identical seating outcomes for all three commands. |

All **126/126** commands lifted and arrived. The evaluator recorded 36 seated branches, 90 failures and zero partial seats. Of the failures, 89 withheld release and one released without seating. No start had two successful commands. All attempts are included. The 84 simulator launches comprised 42 captures and 42 execution jobs, with zero launch errors. Elapsed launch windows were about 214, 218 and 317 seconds respectively, including time between capture and execution. There were no optimizer steps.

## 1 · Which errors can a different command prevent?

The [earlier study](../revision-study-stage2-20261212/README.md) had seven starts with no successful command. The new coverage study used free pickups without an added stop. All 27 failed branches withheld release above the 24 mm decision height. Four also missed the lateral tolerance. None failed the jaw gap test. Descent stopped on 24 vertical stalls and three lateral deviations. Stop type, release conditions and terminal verdict are distinct observations.

| Successful command in mm | Block 0 | Block 1 | Block 2 · repeat |
|---|---:|---:|---:|
| Left near | −12 | None | None |
| Left far | None | +32 | +32 |
| Right near | −12 | −12 | −12 |
| Right far | +12 | +12 | +12 |

The two left far-lip misses are actionable. On both, the incumbent, structured student, direct student with auxiliary grip loss and gap-aware RGB rule chose +12. The plain direct student chose −12. Only +32 seated. Replacing predicted grips with the measured arrivals for all alternatives recovered both misses in all seeds for the incumbent. This substitution lost the left near-lip seat in seeds 0 and 2. The totals changed from 7/12 to 8, 9 and 8 out of 12. These retrospective choices need future observations and cannot run at first grasp.

## 2 · A destination can also be a pickup obstacle

The tab initially ends near x = 423 mm. A 142 mm body centered at x = 340 ends at 411 mm, about 12 mm away in the direction of the commanded 28 mm slide. A 104 mm body moves that edge back 19 mm. The visible body and collision geometry changed together. The seat, far lip, guides, stops, common fastener arrangement and controller stayed fixed within this comparison. The two lengths used new blocks, separate from the coverage study.

| Matched +12 mm command | Tab travel, standard → short | Wrist arrival offset, standard → short | Winner on standard → short |
|---|---:|---:|---|
| Block 0 | 13.22 → 27.11 mm | +1.68 → +12.47 mm | None → +12 |
| Block 1 | 8.18 → 27.15 mm | −4.43 → +12.53 mm | None → +12 |
| Block 2 · repeat | 11.67 → 27.12 mm | +0.44 → +12.80 mm | None → +12 |

For +12, measured fingertip travel was 24.78–25.05 mm on the standard body and 27.13–27.14 mm on the short one. The release decision height changed from about 44 mm to 20 mm. The largest paired RGB-derived nest-center shift across all nine command pairs was 0.16 mm or less. One standard-body +32 branch released but failed to seat. No force was measured. The evidence supports interference during sliding. The shortening experiment changed the task and supplied **no successful alternative on any standard-body start**. It cannot demonstrate better selection under the same conditions.

### What the frozen model could see

The [post hoc probe](clearance-probe.csv) compared the same +12 command in the three matched blocks. For each seed the pre-pickup model assigned about 0.987–0.988 seat probability on both bodies. The paired Euclidean distance in its four-dimensional predicted grip was 0.0012–0.0239. The measured grip codes from the same reader differed by 1.63–2.58.

Holding the measured code fixed and swapping only the destination crop moved the seating score by at most 0.0193. At the standard-body crop, replacing the measured standard grip with the short-body grip increased it by 0.123–0.977, with eight of nine seed–block values above 0.93. These are frozen scoring queries. Their nine values describe three physical pairs.

A calibrated color mask on the public 128-pixel workspace input estimated gaps of 8.3–13.5 mm on the standard body and 27.5–32.3 mm on the short body. It used approximate surface heights and a left-lane region chosen for inspection. It demonstrates a visible cue in these images. It has no verified generalization to other colors, obstacles or views and was never passed to the executed policies.

## 3 · Can the scorer already react to the working guides?

With the lip fixed at +32 mm on the right, IO set the guide ends to −24 and +35 mm. OI set them to −35 and +24 mm. These positions have precedents on A. The test used the B body. Only +12 seated on IO and only −12 on OI. The +32 rival failed throughout. All three blocks passed the predeclared test of opposite unique winners, complete arrivals and comparable ±12 grips within 3 mm. The gap-aware rule always chose −12.

On new blocks we included an extra guide outside the seat. We separately lightened the working guides at fixed collision poses and moved the rim guide by 11 mm. Each of the three variants passed in three of three blocks, including its repeat. All nine guide pairs reversed. The six finish pairs and six rim pairs all qualified. Every policy kept its choice in all 12 comparisons. The scene bounds verified the intended changes independently of the brightness-based landmark detector, which was sensitive to the rim shadow. These are limited appearance checks. Lighting transfer and a new guide family remain untested.

### First-choice seats before pickup

Counts use transport-weighted choices. One count denotes the same result for seeds 0, 1 and 2, or a deterministic rule. Triples follow seed order. The two historical controls share v2 R and G. Their V/Q components differ. The auxiliary student also differs from the plain direct student in width, so their gap alone cannot isolate the effect of grip supervision.

| Method | Coverage /12 | Left base /6 | Right guides /6 | Right finish and rim /18 |
|---|---:|---:|---:|---:|
| v3 incumbent | 7 | 3 | 6 | 18 |
| Structured student | 7 | 3 | 6 | 18 |
| Direct utility | 4 | 0 | 3 | 9 |
| Direct with auxiliary grip loss | 7 | 3 | 3, 6, 6 | 9, 18, 18 |
| Gap-aware RGB rule | 7 | 3 | 3 | 9 |
| v2 R/G with original V/Q | — | 3 | 6 | 18 |
| v2 R/G with repaired V/Q | — | 3 | 6 | 18 |

The historical controls were added before motion in the second study and retained for the third. A perfect count here leaves no observed error for another fixture scorer to repair. Neither v3-specific benefit nor a general advantage over the auxiliary student follows from these blocks.

## 4 · Is the left grip represented in the old archive?

The [training inventory and wrist measurements](archive-training.csv) cover exactly 144 rack-free Pool A pickups in eight training sessions. For each side and command, eight pickups were free, eight used a 0.8 mm stop and eight a 40 mm stop. No intermediate stop was authored. These stop settings describe the collection. They were unavailable to the policies.

| Left measured arrival offset | +12 command | +32 command |
|---|---:|---:|
| Archived close stop | −11.67 to −10.39 mm | +8.58 to +11.98 mm |
| Archived free or far stop | +12.13 to +13.07 mm | +40.35 to +41.84 mm |
| Two recoverable left far-lip misses | −3.53 to −2.66 mm | +16.69 to +16.73 mm |

The delivered offsets on both missed starts fall **between** the observed clusters for their respective commands. To check more than one scalar, we also compared each measured grip code to the 24 training codes for its side and command. Each training pickup's reference distance is to the nearest training pickup from a different session. For a new pickup, use all 24 as references. The table counts distances larger than the largest of the 24 training reference distances, independently for each v3 reader.

| Development arrivals | Count | [Same side and command](archive-distance.csv), seeds 0 / 1 / 2 | [Same side, commands pooled](archive-pooled.csv), seeds 0 / 1 / 2 |
|---|---:|---:|---:|
| Coverage, left | 18 | 18 / 18 / 18 | 8 / 7 / 4 |
| Coverage, right | 18 | 2 / 3 / 1 | 0 / 0 / 0 |
| Left standard body | 9 | 9 / 9 / 9 | 3 / 5 / 3 |
| Left short body | 9 | 1 / 0 / 1 | 0 / 0 / 0 |
| Right guide layouts | 18 | 0 / 1 / 1 | 0 / 0 / 0 |
| Right finish and rim | 54 | 2 / 3 / 4 | 0 / 0 / 0 |

This **post hoc diagnostic** depends on conditioning. Pooling all 72 pickups per side changes the reference set and the scale. A nearby grip reached by another command cannot establish that the intended command has the right clearance examples. The distances give no statistical rejection rule and do not establish that interpolation is impossible. An independent three-at-a-time calculation reproduced all 126 wrist offsets and all 378 same-command comparisons, with maximum distance discrepancy below 0.000001.

## How to proceed under the master

| Innovation | Evidence and decision |
|---|---|
| I1 · Multiple grip predictions | The base changes a visible input. There is no demonstration here of two modes under identical observations. Keep the point predictor. |
| I2 · Local fixture geometry | The physical guide contrast and two nuisance checks passed. Both historical systems already solved it. No new descriptor or scorer was fitted. |
| I3 · Feasibility | Full command sets expose all-failed starts. A warning model would require separate training, calibration and evaluation groups. |
| I4 · Attribution | The strongest lead is an upstream error in predicting an existing grip distinction. Measured-grip substitution can also hurt. Keep the incumbent. |
| I5 · Decision-sensitive loss | The training support issue is unresolved. Follow the stop rule in §13.1 before changing the loss. |

**Proposed next unit under §§13.1, 16 and 18.** Hold the left far lip, guides, motor routines and command bank fixed. Predeclare intermediate pickup clearances on fresh reset blocks. Execute all three commands on each side of the contrast. Seek a repeatable change from a unique +32 winner to a unique +12 winner with both starts solvable. Retain every empty set. If that contrast fails, continue the coverage diagnosis. A failed set versus a solvable set cannot answer the selection question.

If the contrast qualifies, evaluate the unchanged reader R and fixture scorer V/Q, then compare the existing grip forecaster G with a clearance-aware predictor of that **same code**. Use only the old training pickups, public start pixels, encoders, goal and command. Match budgets and include a command/goal predictor, a visible edge rule, a sham input, direct and auxiliary controls, plus no-interference retention. Check both grip prediction and first-choice seating on independent blocks. Separate design, calibration and confirmation. If archive-only transfer fails, price any intermediate-gap training pickups as a separate new-data condition. Keep this cohort out of training and confirmation. Changing the hand target requires residual errors after the old-state controls in §16.1.

## Provenance and reproduction

The three write-once run folders contain the source and decision seals, independent readbacks, controller receipts, images, trace arrays, terminal geometry and per-command results. The [coverage](../../outputs/revision-study-coverage-dev-20261212-v1/closed.json), [guide](../../outputs/revision-study-guide-dev-20261212-v1/closed.json) and [nuisance](../../outputs/revision-study-nuisance-dev-20261212-v1/closed.json) closures bind each evaluation. Earlier B/C confirmation stayed closed. The source of record during collection was [v1.2](../../outputs/revision-study-baseline-v1.2-20261212/REVISEWAM_ARCHITECTURE_MASTER.md). Its Markdown, PDF and generator are preserved. The previous report's original checksum list targets the then-current root files. Use [the relocated v1.2 checksums](parent-v1.2.sha256) for those bytes after the v1.3 update.

All commands were sealed and independently reproduced before motion. GRASP, CARRY and PLACE remained unchanged. Measured joints reproduced 5,902, 6,070 and 10,051 PLACE commands with zero maximum absolute error. The terminal evaluator checked the pose 45 ticks after withdrawal. Simulator poses and bounds were reserved for grading and diagnosis. In the second and third studies a passive observer also recorded tab movement during pickup after decisions were sealed. No simulator pose, trial identity or post-pickup reading entered the pre-pickup model. No diagnostic fed the controllers or training.

Run from the project root with the restored local outputs and lab environment. These commands audit existing runs without launching the simulator. The comparison page embeds its inputs and can be opened independently. The larger run folders are local and are required for full replay.

~~~bash
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py="$HOME/miniconda3/envs/lab/bin/python"
report=reports/revision-qualification-20261212
sha256sum --quiet -c "$report"/parent-v1.2.sha256
sha256sum --quiet -c "$report"/SHA256SUMS
"$py" -m pytest -q -p no:cacheprovider training/revision_qualification/tests \
  training/revision_stage2/tests training/revision_study/tests training/fixture_seat_evaluation/test_terminal.py
for study in coverage guide nuisance
do
  "$py" -m training.revision_qualification.campaign "$study" audit
done
"$py" -m tools.revision_qualification_audit coverage guide nuisance
"$py" -m tools.revision_clearance_probe
"$py" -m tools.revision_archive_support
"$py" -m tools.revision_archive_crosscheck
"$py" -m tools.revision_evidence_view
~~~

All 96 targeted tests passed, including synthetic trace checks. The execution tables come from simulator recordings. Every study passed the independent closure audit. The static viewer was checked across all nine block and seed selections and at a narrow viewport. The synchronized 96-page master passed its build check and page-fit validation.
