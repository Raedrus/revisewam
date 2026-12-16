# PLACE training evidence

The [exploratory comparison](README.md) identified a demonstration method. New training assignments then began with a fresh, signed allocation. No earlier image, command trajectory or seat verdict entered the new data loader. The starting weights were the three existing, audited P1 members. Their old training history is recorded in the [original lineage audit](../revision-v22-20261215/motor-training-audit.json).

## Fresh signed demonstrations

The [allocation](place-demo-allocation.json) committed the 56 assignments across four reset groups before execution. The recorder signed each source before learning. The [source ledger](place-demo-sources.json) includes the six flagged pairs of similar resets and their measured median camera localizations. All met the registered separation condition. [Independent replay](signed-demo-replay.json) reconstructed 19,928 learned upstream calls, 10,549 teacher commands and 2,160 settlement holds. The 32,637 actuator targets include every start. Seven starts were denied admission. One stopped outside support. The remaining 48 supplied observed release targets. This collection did not run a grader.

## Predicting the teacher's release pose

[Leave-one-parent-out errors](signed-pose-probe.json) use the actual finger midpoint pose from encoders immediately before the first command to open. The target is a pose the instructor reached from an admitted hold. A low error cannot establish how the tab will settle. The instructor also uses the optical measurement, so this is a learnability check of an engineered training target.

| Source | Median horizontal error | 90th percentile horizontal | 90th percentile vertical | 90th percentile orientation |
|---|---:|---:|---:|---:|
| Arrival RGB and joints | 0.044 mm | 0.242 mm | 0.124 mm | 0.018° |
| Arrival FK only | 0.591 mm | 1.557 mm | 0.067 mm | 0.508° |
| Training mean | 11.097 mm | 23.959 mm | 0.206 mm | 0.589° |
| Mismatched optical inputs | 13.794 mm | 33.961 mm | 0.304 mm | 0.805° |

All sibling commands and both racks stayed in the same fold. An independent ridge regression mapped standardized optical measurements and second-order terms to the six relative pose coordinates. A separate all-parent fit was frozen for subsequent learner practice. This predictor changes only the coordinate reference in the learned actor's pose-error features. No desired trajectory goes from the regressor to the actuator.

## Imitating commands

The [registered fits](clone-fit.json) started from corresponding P1 weights for seeds 21341, 21342 and 21343. Each received 1,800 updates with the same examples, regularization and bounded motor output. The optical arm used a cross-fitted reference. Every trajectory included measured responses and the open withdrawal. The loss masks future chunks outside the demonstration and normalizes phases within each trajectory.

| Recorded-prefix diagnostic | Original feature reference | Learned optical reference |
|---|---:|---:|
| Absolute arm command error, mean | 0.547 mrad | 0.474 mrad |
| Demonstrations with a predicted opening | 48/48 | 48/48 |
| Demonstrations with a predicted finish | 48/48 | 48/48 |
| Reclosed observations after measured opening | 0/5,349 | 0/5,349 |

These figures describe commands on recorded observations. Both candidates pass a training check. They establish neither closed-loop reliability nor improved seating. Only the preregistered optical version proceeds to [learner practice](../../plans/revision-v22-placement-rollin.json). Its regression and policies are frozen during each attempt. The assignment service supplies the seven test grips and fixed order at this stage. No autonomous routing claim follows from these trials.

## Practice under the learner's own commands

The signed [practice ledger](place-practice-sources.json) covers 42 new assigned starts, three independent parents, two racks and all seven intents. No teacher or reviewer ran during practice. [Shuffled independent replay](rollin-replay.json) verified 10,201 GRASP, 4,672 CARRY and 7,907 PLACE calls plus 1,620 settlement holds. The executed total was 24,400 writes.

All 42 lifted, 40 executed CARRY and 36 entered PLACE. All 36 requested opening, opened, stayed open and withdrew clear by the sensor event definitions. Two starts stopped outside support, two failed admission and two had unresolved sensors. A complete opening sequence does not guarantee possession immediately before release or a correctly seated tab.

The [correction ledger](correction-support.json) contains 7,778 eligible one-step action targets, including 3,836 from 35 prefixes after confirmed opening. One trace crossed the lower possession threshold before the first formal opening request. The corrective label was abort, with no motor label at that state and no subsequent supervision from the possibly lost hold. The recorded motion was retained. All queries used only observations through their own prediction time.

Starting from the same three optical members, [matched refits](correction-fit.json) ran 900 further updates each. One used two batches of demonstrations per update. The other used one batch of demonstrations and one of corrective actions. Both used the same optimizer, sampling budget and frozen camera encoder. A good recorded-prefix match was required before either could enter development selection.

## Fresh development comparison

[Watch all twelve +22 mm executions](learned-place-22mm.mp4) · [Clip provenance](learned-place-22mm.json) · [Signed assignments](place-validation-allocation.json) · [Sensor outcomes](actor-valid-result.json)

The film includes every +22 mm, 13 mm height example in both arms. [Selection](learned-film-selection.json) was fixed during collection before review. Each chapter covers one new parent. The simulator executed independent resets. Both arms received the same assigned grip and skill order. All three learned policies generated the motor commands. The task-level WAM did not decide when to switch skills in this experiment.

| Refit | Rack | Assigned | Entered PLACE | Open and clear | Known RGB | Wins |
|---|---|---:|---:|---:|---:|---:|
| Extra demonstrations | IO | 21 | 17 | 17 | 16 | 16 |
| Extra demonstrations | OI | 21 | 18 | 18 | 16 | 13 |
| Corrections | IO | 21 | 18 | 18 | 16 | 14 |
| Corrections | OI | 21 | 18 | 18 | 18 | 15 |

The replay verified 45,919 learned commands and 49,114 actuator writes including settlement. Both arms passed the development screen with **29/42** sensor-confirmed wins. Relative to extra demonstrations, corrections gained six wins and lost six. Only three independent reset groups contributed, with separate physical trials for each policy. There is no demonstrated benefit of corrections.

The [prespecified tie-break](../../plans/revision-v22-placement-validation.json) selected the extra-demonstration arm. Its 35 open withdrawals produced 29 positive reviews, three misses and three unknowns. Seven upstream stops remained in the denominator. Neither arm received independent physical grades on this development split. Any proposed motor qualification has to use the separate [six-parent comparison](../../plans/revision-v22-placement-qualification.json) with the original frozen P1. No 2.2 weight overwrote an earlier model.
