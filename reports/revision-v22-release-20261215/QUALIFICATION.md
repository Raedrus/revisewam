# Motor qualification · 58/84 physical seats and one physical regression

**The refitted PLACE policy increased physical seating from 16/84 to 58/84 on fresh, assigned starts. The required retention check failed.** The new policy passed every individual motor floor on each rack. The frozen reviewer recorded two lost wins, including one genuine physical loss. Keep the candidate separate from the deployed baseline. No M3, M4 or M5 evidence follows from this comparison.

[Watch one gain and both lost wins](gain-and-retention.mp4) · [All 168 assignments and outcomes](qualification-attempts.csv) · [Frozen plan](../../plans/revision-v22-placement-qualification.json) · [Blind sensor report](place-qualification-sensor.json) · [Independent physical report](place-qualification-external.json)

## What the comparison measures

The [development tie-break](LEARNING.md) chose additional demonstrations. The three P1 members were initialized from their corresponding baseline weights and fitted on the fresh signed examples. Their pose-error features use a learned estimate of the teacher's release pose at entry. They retained the same kinematic basis, bounded continuous jaw transform and independent recurrent memories. No instructor ran at execution. The policy decides when to open, how to move and when to finish. The training method changed both the demonstration distribution and the learned reference. This panel does not isolate their separate effects.

The assignment service selected each goal and the order GRASP, CARRY, PLACE. The same learned GRASP and two-axis CARRY policies, optical admission rule and blind RGB reviewer served both arms. Each performed a separate first attempt. All early stops stayed in the denominator. The 168 trials represent **six independent reset parents**, each crossed with two racks, seven grasps and two policies. This covers the supported pickup family only.

| Rack | PLACE policy | Assigned | Lift | Admitted | Open and clear | Blind sensor wins | Physical seats |
|---|---|---:|---:|---:|---:|---:|---:|
| IO | Original | 42 | 41 | 35 | 18 | 7 | 7 |
| IO | Refitted | 42 | 42 | 36 | 36 | 28 | 29 |
| OI | Original | 42 | 42 | 35 | 20 | 9 | 9 |
| OI | Refitted | 42 | 42 | 35 | 35 | 28 | 29 |

The new policy opened and withdrew clear on **71/71 admitted placements**. Thirteen other starts stopped upstream. The frozen sensor chain credited 56/84 starts. After locking predictions and the sensor decision, the independent evaluator credited 58/84, or 69.0%, versus 19.0% with original P1. The physical check found no false credited sensor wins in either arm. Two physically successful candidate trials were uncredited. An unscored upstream stop earns zero, without treating it as a measured geometric miss.

| Offset, height | Original physical seats | Refitted physical seats | Refitted sensor wins |
|---|---:|---:|---:|
| −12, 13 mm | 4/12 | 10/12 | 8/12 |
| 0, 13 mm | 4/12 | 10/12 | 10/12 |
| +12, 13 mm | 0/12 | 11/12 | 11/12 |
| +12, 17 mm | 8/12 | 12/12 | 12/12 |
| +22, 13 mm | 0/12 | 8/12 | 8/12 |
| +32, 13 mm | 0/12 | 0/12 | 0/12 |
| +32, 17 mm | 0/12 | 7/12 | 7/12 |

At +32 mm and 13 mm height, none of the 12 candidate starts reached an admitted PLACE. The taller request at the same offset reached 12/12. No offset was excluded from the comparison.

## Retention and attribution

All 84 matched pairs passed the declared reset tolerances. The original won 16 times. The refit preserved 14 under the locked sensor rule and 15 under independent physics. The sensor decision required preservation of **all** original wins, including uncertain outcomes. It remains negative. There were 40 matched changes from a known sensor failure to a win and two from unknown to win. The independent scores give 43 gains, one loss, 15 common wins and 25 common non-wins.

The [case video](gain-and-retention.mp4) is a retrospective illustration. It begins with the first +22 mm gain in schedule order, then shows every lost sensor win. The [selection and paired calculations](qualification-contrasts.json) identify each source. The baseline is on the left.

| Start of clip | Rack and grip | What happened |
|---|---|---|
| 0:00 | IO, +22 mm at 13 mm | Original P1 retained a closed hand. The new actor opened, cleared the rack and seated. |
| 0:24.6 | OI, 0 mm at 13 mm | The original seated. The refit missed. Independent geometry found a non-flush result outside the seating footprint. Both grippers cleared. |
| 0:50.6 | OI, −12 mm at 13 mm | Both physically seated. The frozen reviewer marked the refit uncertain. Its missing credit stays in the sensor result. |

On the genuine loss, arrival-time optical pitch estimates in the hand frame were −4.59° and −9.26°. The actor received different physical holds despite close initial RGB localizations. Opening was requested at measured fingertip heights of 20.7 and 54.8 mm. These observations identify a confound. The paired result compares complete executions and cannot attribute that one loss uniquely to the refit. No physical measurements, grades or qualification images are permitted as repair inputs.

Physical win counts by independent parent were 2→10, 1→7, 2→10, 3→10, 4→9 and 4→12 out of 14. Resampling the six paired parent differences 50,000 times gives an exploratory 95% percentile interval of +42.9 to +56.0 percentage points around the +50.0 point difference. With only six independent groups this is descriptive. It does not establish a population guarantee or qualify zero forgetting.

## Implications for ReviseWAM

A fixed +12 mm grasp at 17 mm height achieved 12/12 with the refitted actor. This small familiar panel has no observed headroom above that fixed action. It cannot demonstrate RQ2 decision benefit. The action selection, counterfactual skill routing, retrospective revision and blind repair questions remain separate. The original challenge, unsupported free-pickup family and all new-condition archives stay protected.

The [follow-up same-command diagnostic](ISOLATION.md) attempted to match arrival holds on 24 fresh pairs. Twelve met the sensor tolerances. The earlier physical miss remains unresolved. A diagnostic pairing cannot retrospectively pass the lost-win gate. A future motor study requires a distinct, evidence-backed change and fresh eligibility tests. Repeating this panel until no losses appear is inadmissible.

## Integrity and cost

[Allocation](place-qualification-allocation.json), [signed sources](place-qualification-sources.json), [blind predictions](place-qualification-blind.json) and the [sensor assessment](place-qualification-sensor.json) precede [external scoring](place-qualification-external.json). The one-way scoring store has no model interface. Live camera, encoder and issued-target histories were replayed in shuffled episode order. All 88,280 learned calls matched, with 94,625 verified target writes including the 6,345 fixed settlement holds. The original had 42,648 calls and the refit had 45,632. All qualification checks used the same original acquisition and control limits.

| Additional simulation work | Starts |
|---|---:|
| Exploratory teacher feasibility, excluded from fitting | 112 |
| Fresh signed training demonstrations | 56 |
| Signed learner practice | 42 |
| Signed development comparison | 84 |
| Signed motor qualification | 168 |
| **Total** | **462** |

These are additional to the 1,041 starts in the [earlier report](../revision-v22-20261215/README.md). Only the 168 qualification starts in this table had independent terminal assessment, charged over the full denominator. The initial 112 were excluded from learning after a signature gap. The other 350 new starts form a separate signed chain. No confirmation cohort was opened.

The subsequent [diagnostic](ISOLATION.md) added 48 starts, bringing the extension to 510 starts and the combined 2.2 accounting to 1,551. These counts include assisted diagnostics and teacher trials. Independent task evaluation covers only the declared qualification pairs.
