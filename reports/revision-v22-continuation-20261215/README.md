# ReviseWAM 2.2 · Can PLACE wait for the fingers and then withdraw?

**M2 stays open.** After practice with delayed opening, the learned policy stopped prematurely on 0/42 delayed recordings, down from 27/42. It predicted upward withdrawal on all 42. Its finish decision still depended strongly on the earlier grasp. The candidate failed both finish requirements and has no live or refit permission.

This is held-parent replay on sensor-only training data. The instructor drove the actual release and withdrawal. The experiment provides no autonomous seat rate, learned skill-routing result or physical revision result.

## What was tested

In [the previous experiment](../revision-v22-coordination-20261215/README.md), an attempted repair called for a stop too early on 21 of 29 delayed cases. We lacked examples of a successful alternative at the states the learned policy actually visited. Here the instructor demonstrates one. It holds position while requesting opening, checks the response from the finger encoders, then withdraws. The learning question is whether the policy can wait while the fingers are closed **and** raise the arm after the opening is observed.

We registered [the collection protocol](../../plans/revision-v22-release-continuation.json), [the learning comparison](../../plans/revision-v22-continuation-fit.json), [the video selection](continuation-pairs.selection.json) and [the reporting rules](table-protocol.json) before reading outcomes. We kept the seven assigned intents, four new reset parents, two racks, both exercise conditions and every failure. The 56 pairs share assignments. They are independent executions and can reach different physical states. There are four independent reset parents.

[Watch the 116-second video](continuation-pairs.mp4) · [All 112 starts](practice.csv) · [Chapter frames](continuation-pairs.json) · [Verification guide](../../handoff/V2_2_CONTINUATION.md)

The film covers the first parent and all 14 rack and target combinations. The first pair shows why an open gripper is insufficient. Both arms withdraw, yet the tab on the left rests askew. The RGB reviewer calls the left a miss and the right a seat. At 46.93 s and 104.90 s both trials exit before transfer.

## Assisted training data

| Recorded event | Prompt | 36-command delay |
|---|---:|---:|
| Assigned starts | 56 | 56 |
| Learned approach reaches the opening proposal | 47 | 47 |
| Instructor aborts after the gap falls outside the allowed interval | 1 | 5 |
| Measured opening and clear withdrawal | 46 | 42 |
| RGB seat after clearance | 40 | 40 |
| RGB miss after clearance | 3 | 1 |
| RGB unknown after clearance | 3 | 1 |

The delayed exercise keeps the applied finger command at 2 mm per finger for 1.2 seconds. The instructor's supervision target stays at 40 mm per finger. The recorded command and the measured gap remain separate. Every completed delayed exercise crossed the measured 45 mm gap at tick 38 after the proposal. Prompt openings occurred one or two ticks after the proposal. The largest pre-opening tip rise in the cleared exercises was 0.035 mm.

Both siblings cleared on 41/56 pairs, and both received an RGB seat on 35/56. These pairs cover all four reset parents, both racks, six intents and both heights. This meets the precommitted threshold for studying learning. The reviewer supplied no action targets or per-example selection. No simulator grades were accessed.

**Coverage gap.** All 16 attempts at +32 mm offset and 13 mm height stopped before transfer. The same offset at 17 mm height reached the instructor in seven of eight starts. One further −12 mm attempt stopped early. These 18 absences remain in the denominator. PLACE received no corrective data for the missing intent. The six later instructor aborts have a stop target and no invented final movement.

## How learning was tested

We held out each complete reset parent with all sibling actions, racks and delay conditions. The unchanged optical policy, a prompt-only refit and a refit trained on both conditions were evaluated on the **same recorded observations**. Both refits used the same three initialization seeds, 900 updates per member and 48 original demonstrations from a separate fit set. Only the final trunk layer and the motor and event outputs could change. The DINOv2 encoder, recurrent state update, GRASP, CARRY, optical admission and RGB reviewer stayed fixed. No fold checkpoint can drive the robot.

All 112 starts were carried through the analysis. The quantitative response tests apply to the 46 prompt and 42 delayed traces with a demonstrated clear withdrawal. A projected command error measures the vertical component of the action at one recorded robot state. Even perfect predictions on these traces would still require live, unassisted execution on new starts.

## Results on held-out reset parents

| Exercise and policy | Waiting error in mm ↓ | Stop while closed ↓ | Withdrawal ↑ | Valid finish ↑ | Withdrawal error in mm ↓ |
|---|---:|---:|---:|---:|---:|
| Prompt · unchanged | 0.420 | 0/46 | 46/46 | 38/46 | 0.119 |
| Prompt · prompt training | 0.070 | 0/46 | 46/46 | 38/46 | 0.335 |
| Prompt · paired training | 0.080 | 0/46 | 46/46 | 38/46 | 0.441 |
| Delayed · unchanged | 1.478 | 27/42 | 15/42 | 14/42 | 0.550 |
| Delayed · prompt training | 1.075 | 26/42 | 16/42 | 14/42 | 0.567 |
| Delayed · paired training | **0.087** | **0/42** | **42/42** | **37/42** | 0.487 |

Waiting error is the equal-parent mean of the absolute vertical command error per tick before the encoder confirms opening. Withdrawal error averages each exercise's first nine withdrawal commands and then averages across exercises. A withdrawal requires an upward proposal exceeding half the positive instructor mean without a prior stop. A valid finish requires the **first** stop to be a finish, after opening, at a measured tip height of at least 90 mm. Extra recorded frames after a predicted stop are only available for diagnosis.

The paired policy reduced delayed waiting error on all four parents, made a full request by measured opening in all 88 clear exercises, and never proposed reclosing on the 10,738 recorded open ticks. All four held-parent ensembles passed the original demonstration check. The 90% finish floor required 42/46 prompt and 38/42 delayed. It produced 38 and 37. We kept the thresholds and withheld the all-parent refit.

The comparison also exposed a trade-off. Prompt withdrawal error grew, and on 15/46 prompt and 4/42 delayed traces the refit requested opening earlier than the policy that supplied the approach, by up to six ticks. Action changes shift the future observations. These traces cannot establish successful placement or retention under that change.

[All per-start predictions](projections.csv) · [Frozen training features and masks](frozen-features.json) · [All checkpoints, scores and gates](fit-results.json)

## Why the finish failed

Twelve first finishes were between 88.72 and 89.88 mm, all at −12 mm. One delayed +22 mm run had no predicted stop by the end of the recording. The instructor's finish observations across all 88 clear withdrawals ranged from 110.01 to 110.70 mm. The 90 mm evaluation floor and the demonstrated goal are different. Lowering the floor would hide a roughly 21 mm departure from the teacher at −12 mm.

| Assigned offset | Clear examples | Valid finishes | Median predicted finish height | Median teacher finish height |
|---|---:|---:|---:|---:|
| −12 mm | 13 | 1 | 89.27 mm | 110.43 mm |
| 0 mm | 16 | 16 | 97.16 mm | 110.30 mm |
| +12 mm | 29 | 29 | 106.18 mm | 110.32 mm |
| +22 mm | 15 | 14 | 108.79 mm | 110.30 mm |
| +32 mm | 15 | 15 | 109.06 mm | 110.28 mm |

The predicted median includes only emitted finishes. Heights are pooled within each offset for this description. All clear +32 mm examples came from the higher grasp.

**Post-hoc model diagnosis.** We paired −12 and +12 mm grasps at 13 mm height with the same held-out parent, rack and prompt or delayed condition. Thirteen pairs had two clear demonstrations. The largest difference in measured height in the matched comparisons was 0.63 mm. At each of 90, 100 and 105 mm, every pair had a larger finish-minus-continue logit for −12. At 90 mm the mean difference was +16.17. An exact five-group Shapley decomposition attributed +15.10 to the actor's 40-dimensional memory, +2.97 to the optical frame, +0.47 to entry context, −2.37 to pose and velocity, and approximately zero to finger inputs.

The [diagnostic](finish-diagnosis.json) records all 32 feature combinations at each matched height. These mixed feature vectors can be physically unrealizable. They explain how a fixed readout scores its inputs. They cannot establish what caused an actual seating outcome, or what physical effect removing memory would have.

**Next experiment.** Test whether separating the learned finish decision from grasp history preserves the delayed response while transferring across intents. Compare equal-budget readouts using the same corrections, keep the motor policy recurrent, and require fresh independent evidence. Preserve the abort decision and the original finish requirement. No −12 exception, hand-coded release, displacement override, relaxed threshold or privileged outcome label is warranted.

## Evidence and limits

The signed cohort now accounts for 2,107 starts across the linked motor studies, including the 112 in this study. The [practice audit](practice-result.json) verified 50,197 learned calls, including 94 handover proposals, and 12,438 instructor responses including six vetoes. The 66,495 applied targets comprise 50,103 learner writes, 12,432 instructor writes and 3,960 settlement holds. Training retained the six event-only vetoes in the 22,681 observed PLACE calls. No historical evaluation trial entered learning.

The command running the cache stage ended with exit 143 after sealing all 112 entries and before the first fit. We checked for active workers and start markers. The fit then ran once per seed and fold. All 24 checkpoints reproduced their outputs. The read-only audit rebuilt every feature, verified exact recurrent-history agreement on the learner prefixes and matched the portable summary. The H.264 movie decoded through all 3,480 frames. The [verification receipt](verification.json) identifies the source files and artifacts. All 428 regression tests passed, including three synthetic tests of the separate two-stage monitor. No sealed qualification, selection, verification or confirmation panel was used.

[Original architecture and staged evidence rules](../../REVISEWAM_2_2_ARCHITECTURE_DESIGN.md) · [How to reproduce the checks](../../handoff/V2_2_CONTINUATION.md)
