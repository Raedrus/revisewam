# ReviseWAM 2.2 · When does the gripper start to open?

**M2 remains open.** The [last unassisted qualification](../revision-v22-release-20261215/QUALIFICATION.md) produced 58 physically seated tabs out of 84 assigned starts, versus 16 for the original PLACE. It also lost two previously credited sensor wins, including a physical miss. That result stands. All work on this page uses training practice or offline command replay. No new task score, promotion, live routing result or autonomous repair follows from it.

[Watch four paired PLACE tests](withdrawal-feedback.mp4) · [Verification guide](../../handoff/V2_2_STABILITY.md) · [Architecture](../../REVISEWAM_2_2_ARCHITECTURE_DESIGN.md) · [Command and cohort verifier](../../handoff/check_v22_stability.py) · [First GRASP executed by the model](../revision-v22-20261215/wiring-grasp.mp4) · [Prior qualification video](../revision-v22-release-20261215/gain-and-retention.mp4)

## The first sign of trouble

The three PLACE networks vote with continuous **motor targets**. The system bounds each target, then applies their mean to both fingers. In the first recorded case below, two members requested a nearly closed hand. One requested a wide opening. The mean was still below the 45 mm threshold used to record an opening request. Yet the jaw had already started moving.

![Unassisted trial with measured widening and offline comparison of four policies](opening-evidence.png)

[Source sample and selection rule](opening-evidence.json) · [Member-level measurements](decomposition.json) · [Predeclared thresholds](../../plans/revision-v22-opening-practice.json)

The left panel uses the first qualifying tick in assignment order. Each width is the sum across both fingers. The right panel compares the original development policy with three offline adjustments. Subsequent recorded observations came from the original policy. An offline change in a forecast command cannot tell us where the tab would have landed.

### What we measured

1. In [existing signed practice](sensing-result.json), a wrist edge could be followed through the stable-gap interval on 48 teacher and 35 learner trajectories. None showed a change of two pixels or more. One learner trajectory was untrackable. This view cannot exclude a smaller displacement, depth motion or a change during opening. Intermediate commands appeared on 9/36 learner placements and 0/48 instructor placements.
2. We allocated [56 new unassisted starts](opening-assignments.json) to the exact learned PLACE ensemble previously selected for development. Four new reset groups each covered both racks and seven assigned grasps. All 56 starts stayed in the record. Of these, 46 reached PLACE and withdrew. Five stopped on a sensor fault, two failed admission, two were outside support and one hit the adjustment bound. No task reviewer or independent simulator grade was invoked.
3. [Independent execution replay](opening-replay.json) reproduced 29,890 policy calls, including 10,237 PLACE calls. The 31,960 actuator writes include 2,070 settlement holds. All three member outputs were separately reconstructed using their saved recurrent features.
4. In 15/46 placements at least one target fell between 16 mm inclusive and 45 mm exclusive before the first full request. In 13/46 placements across all four groups a target exceeded the measured gap by at least 1 mm and the next measured gap widened by at least 0.25 mm. All 14 such ticks had a split vote. Widening ranged from 1.54 to 8.18 mm with median 3.26 mm. One gap fell below 16 mm before or at the first request. The measurements establish a motor discrepancy. They cannot attribute the previous lost seat to it.

## Three offline changes failed

Only the first issued jaw row and bias in each network could change, 387 parameters in all. Every other parameter, the bounded jaw transform, the pose reference, the upstream skills, the reviewer and the guards remained fixed. The [ordinary and coordinated fits](jaw-calibration.json) used separately generated sensor-only motor labels, including 10,549 teacher and 10,114 valid learner-prefix targets. The [quadratic projection](projection.json) then tried to preserve the ensemble's common response and temporal change as it reduced between-member variance. Each fold excluded an entire practice parent with both racks and every sibling command. We inspected these same practice groups while designing the follow-up. They provide exploratory evidence only.

| Policy | Partial episodes / 46 | Split episodes / 46 | Label errors / 10,114 | Median logit rise at first request, by member |
|---|---:|---:|---:|---|
| Parent | 15 | 21 | 80 | 17.64, 17.68, 19.35 |
| Independent correction | 20 | 20 | 79 | 7.12, 7.59, 6.56 |
| Coordinated correction | 26 | 24 | 71 | 5.92, 6.06, 5.26 |
| Projection preserving common response | 16 | 22 | 80 | 18.07, 17.78, 18.69 |

The coordinated loss reduced mean within-tick logit dispersion near the transition from 2.26 to 0.84. It also made each transition less sharp. There were 15 partial ticks where all three members were still below the request threshold, compared with one in the parent. The projection recovered sharpness but failed both event-count tests. **All three are rejected for live use.** The separate [coordination](../../plans/revision-v22-jaw-coordination.json) and [projection](../../plans/revision-v22-jaw-projection.json) rules stay fixed.

## The missing release label

On 23 of 46 earlier learner trajectories the first positive correction occurred exactly one tick after a request. On another 21 it came earlier and on two it agreed at the same tick. The [correction routine](../../training/revision_v22/release_queries.py) correctly teaches the jaw to stay open after a request. Once the request has occurred, the routine cannot observe how much longer the hold would have needed to settle. A high average imitation accuracy can therefore hide a failure to predict the first opening.

The [separate training intervention](../../plans/revision-v22-settling-practice.json) fixes the source of the label. GRASP and CARRY use the frozen learned policies. During PLACE the learned arm and termination decisions remain active. An instructor sets just the finger target from the camera-based hand estimate and current measured robot motion. It waits for the existing six-sample stability criterion and teaches continued opening through withdrawal. The learned proposal is recorded before assistance. The training worker acknowledges the finger target actually applied and checks the next complete command history. The deployment worker contains no intervention path.

The [timing study](../../plans/revision-v22-timing-study.json) was registered before the assisted cohort closed. Its eligibility rule requires repeated examples where the instructor opens after the actor first asks to open. A student that first predicts opening after observing the teacher's command gets no credit for initiating release. Only an independently supported timing change can earn a fresh, unassisted comparison.

### Results with an independent jaw instructor

All [56 assisted starts](settling-assignments.json) were charged on four new reset groups. We [signed the allocation](../revision-v22-release-20261215/settling-practice-allocation.json), [closed the source records](../revision-v22-release-20261215/settling-practice-sources.json) and [replayed every command](settling-replay.json) before reading the outcomes. Of 56 starts, 47 reached PLACE. Four failed admission, three stopped on a sensor fault, one exceeded support and one hit the adjustment bound. The replay reproduced 30,056 original calls, including 10,324 PLACE calls with instructor targets, and verified 32,171 writes including 2,115 settlement holds.

The instructor released on **44 of 47** placements. It opened on 23 IO and 21 OI attempts. The group counts were 11, 9, 12 and 12. The learner proposed opening one to nine ticks too early in 19 cases. It matched exactly in five. All 20 remaining positive cases had their first learner request one tick *after* the recorded instructor request. The learner could already observe that command. Causally, those 20 predictions do not demonstrate that the policy knew when to initiate release.

In three other placements the arm rose and issued finish even though the instructor never opened. Measured jaw width stayed near 23 mm. The three share one reset group. The execution log uses the word `withdrawn` when the actor finishes. It cannot establish opening, clearance or seating. No assisted outcome receives task credit.

### Testing the first opening decision

The [eligibility check](timing-support.json) passed. We trained only the 387 jaw parameters. Both variants received the same 48 signed demonstrations and newly supervised learner states in parent-disjoint folds. The training data carried 10,308 valid first-row correction labels. The second loss also penalized the weakest member's opening margin on the last closed tick and the first open tick. All 30 fold and full-fit checkpoints and the exported weights remain available for [replay](timing-result.json).

| Policy on recorded states | Early / 44 | Exact / 44 | No request by onset / 44 | Requests on omitted cases / 3 | Partial / 47 | Partial on separate unassisted practice / 46 |
|---|---:|---:|---:|---:|---:|---:|
| Parent | 19 | 5 | 20 | 3 | 8 | 15 |
| Ordinary imitation | 26 | 7 | 11 | 3 | 25 | 31 |
| First-opening loss | 20 | 4 | 20 | 3 | 11 | 26 |

All three policies predicted an opening somewhere on all 47 recorded trajectories. **Neither new fit can enter live development.** This also demonstrates why an episode-level count of predicted openings is a poor measure of release timing. A teaching criterion can be temporally precise without being the unique correct physical decision. These findings concern imitation, with no simulator task label in the fit.

## Does PLACE use finger feedback when it decides to finish?

In the three assisted non-release cases, the fingertip rose from its lowest point at 56.2–56.8 mm to 86.7–93.1 mm. The maximum gap was 23.1 mm. To distinguish visible and proprioceptive cues, we [registered a sensitivity test](../../plans/revision-v22-withdrawal-feedback.json) on the other 44 placements. Each change starts at the first observation **after** the instructor's request and leaves the preceding recurrent history intact.

| Replayed inputs | First exit is finish before or at the recorded end / 44 | Predicts finish at the final recorded tick / 44 | Median change in arm proposal (mrad) |
|---|---:|---:|---:|
| Recorded | 44 | 44 | 0.00 |
| Hold finger readings and their changes at the closed state | 39 | 0 | 4.66 |
| Keep reporting the prior closed target | 44 | 44 | 5.10 |
| Hold both finger channels closed | 22 | 1 | 6.87 |
| Hold both and also repeat the preceding camera features | 5 | 0 | 6.45 |

Finger feedback clearly affects the motor output. The different counts in the two finish columns matter. A live invocation would terminate at its first exit. Checking only the last recorded frame would miss earlier decisions. The changed-input replay preserves the factual arm positions, even after a different prediction. It measures sensitivity of the network and cannot establish physical withdrawal under denied opening. The altered inputs have no training role.

**Numerical check.** The first batched reconstruction exceeded the original 0.0001 command tolerance in two of 47 trajectories. We preserved the failure and [registered the numerical correction](withdrawal-sequential-authority.json). Repeating the [comparison](withdrawal-sequential-result.json) with single-exposure encoding and a separate GRU call per tick matched all factual categorical decisions. The largest scalar discrepancy was 1.49 × 10⁻⁸ in native command units. This sensitivity diagnostic is separate from the original exact execution replay.

### Fresh execution with the opening command refused

[Watch the complete first group](withdrawal-feedback.mp4) · [Prospective selection](withdrawal-feedback.selection.json) · [Test plan](../../plans/revision-v22-release-refusal.json) · [All 24 records](refusal-result.json) · [Signed allocation](../revision-v22-release-20261215/refusal-probe-allocation.json) · [Signed sources](../revision-v22-release-20261215/refusal-probe-sources.json)

We assigned three disjoint reset groups to both racks and both heights at +12 mm. These heights each had eight instructor openings in eight training examples. The matched executions started independently, with order randomized within rack and group. The ordinary arm received the learned command. For the intervention, an external test harness replaced only the PLACE finger target with 2 mm per finger and reported the actual preceding target to the network. This tests a refused command. It does not simulate a jam following an accepted opening command.

| Condition | Started | Requested opening | Measured opening | Arm rose ≥20 mm from its minimum | Issued finish | Timed out |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 12 | 12 | 12 | 12 | 12 | 0 |
| Opening refused | 12 | 12 | 0 | 12 | 1 | 11 |

**Only 1/12 pairs reproduced the full closed-hand finish.** That happened on OI at +12 mm and 17 mm height. The registered test required at least six pairs across all three groups and both racks. The result rules out starting the proposed withdrawal refit on this evidence. The safety concern remains visible. Even with the jaw held closed, the arm still rose by 22.7–45.2 mm. An expired action budget is a failure. The 12 starts in a condition represent only three independent reset groups.

In the first ordinary clip, watch the interval around 3.4–3.7 seconds. At PLACE ticks 101 and 102 the commands were 25.5 and 27.7 mm total. Measured width reached 26.2 mm at tick 103, then narrowed to 4.3 mm at tick 110, when the first full opening request arrived. The width crossed the 16 mm possession threshold before that request. This is a post-hoc observation on a protected diagnostic example. It cannot establish where the tab ended up. We retain it without using it for fitting or assigning a seating grade.

The [replay](../../training/revision_v22/refusal_probe.py) reproduced 15,492 proposals and matched 16,077 applied targets including settlement. Camera frames are the actual recorded crops, repeated at the controller rate. The film aligns the two sides at PLACE entry and holds the last sample after each side ends. All four pairs from the first assigned group appear, irrespective of response. The single closed-hand finish occurred in the third group and appears in the full record. No assignment was replaced, and none of these intervention records may supervise a policy.

## Can the WAM call this PLACE policy?

The original controller and its simulated action preview used a motor snapshot without the newer optical reference. The [optical adapter](../../training/revision_v22/optical_control.py) now binds the current measurement to a private preview, preserves the parent admission veto, checks exposure freshness and compares the chosen command with the preview before dispatch. The live actor retains its own history. The solver never receives the setup, rack ID or an externally filled hand pose.

The [isolated compatibility check](port-replay.json) used the 42 previous development records for the selected policy. At each independent arrival, its packet contained native workspace and wrist RGB, five joint samples and the previous action. Of 42 records, two never reached the station and five were denied. On **35/35 admitted entries** the solver reproduced all six optical inputs and the original first PLACE command. The preview also matched the actor call. Each test exposed just one option and used untrained endpoint predictions. This establishes software compatibility for those inputs. It gives no evidence of the model choosing which skill to run.

## Boundaries and reproducibility

- No physical verdict, simulator pose, contact trace or step-90 signal enters these experiments. The older independent scores above describe the prior qualification only. The reviewer and qualification records remain frozen.
- The instructor and its acknowledgement channel exist only in the separate [assisted practice code](../../training/revision_v22/settling_practice.py). The [normal runtime](../../training/revision_v22/release_worker.py) still requires exact agreement with its own preceding action. No jaw latch, forced opening or teacher command is eligible for a deployment claim.
- [Unassisted allocation](../revision-v22-release-20261215/opening-practice-allocation.json) and [signed records](../revision-v22-release-20261215/opening-practice-sources.json) extend the existing cohort chain. Signed records pin the raw archives. The model sees sensor tensors only. Each parent keeps its sibling commands and both racks together.
- [Earlier release record](../../handoff/V2_2_RELEASE.md) describes the prior motor panel. The consumed one-shot GRASP has no re-entry here. Autonomous routing, competing revision and confirmation require their separate later gates.


## Decision

These studies consumed 136 additional simulated starts, bringing the running 2.2 count to 1,687. The 56 ordinary practice starts, 56 assisted practice starts and 24 response-test starts have different roles and cannot be pooled into a task rate. The five offline jaw fits produced no eligible replacement. Keep the previous development actor separate from deployment. Preserve the negative qualification. The open scientific question is whether the actor can learn the pre-release transition from causal motion and appearance history without leaning on the previous command. Any new approach has to demonstrate that information on fit-only evidence before another performance panel.

The [release manifest](verification.json) binds this extension. The ordinary qualification, new-condition archives, paired selection and verification panels, and confirmation are unchanged.
