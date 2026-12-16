# ReviseWAM 2.2 · Release feedback and arm withdrawal

[Architecture §5.2](../../REVISEWAM_2_2_ARCHITECTURE_DESIGN.md#52-learned-policies-inside-the-wam) · [Previous motor result](../revision-v22-coverage-20261215/README.md) · [Previous independent qualification](../revision-v22-release-20261215/QUALIFICATION.md)

**The paired training changed the policy’s response to a rising, closed hand. It missed the registered timing requirement.** In held-out replay the new policy predicted abort at the first 2 mm crossing in 8 of 29 eligible delayed examples. On the other 21 it predicted abort one to four ticks early. One prompt trajectory also caused an early abort. The parent predicted no abort on any of the 29 delayed events. The comparison is closed with no new deployment candidate.

[Watch eight pairs](release-delay.mp4) · [All 64 assignments and outcomes](practice-attempts.csv) · [Motion traces](return-paths.png) · [Fit result](fit-results.json) · [Reproduction guide](../../handoff/V2_2_COORDINATION.md)

## What happened during collection

The **original frozen arm**, with assisted finger commands, executed these trajectories. The subsequently trained policies were evaluated on recordings. The video begins with two −12 mm attempts on IO. At about 5.7 seconds the delayed hand on the right still holds the tab while the arm withdraws. At 9.6 seconds the next pair begins. The delayed hand rises, descends again and eventually receives an opening command. The [video selection](release-delay.selection.json) fixed all eight pairs from the first assigned group before the results were opened. The [chapter index](release-delay.json) maps every segment to its sources.

| Observation | Prompt teaching jaw | Delayed teaching jaw |
|---|---:|---:|
| Assigned starts | 32 | 32 |
| Entered PLACE | 32 | 30 |
| Reached the first release opportunity | 32 | 29 |
| Arm rose 2 mm during the closed wait | 0 | 29 |
| Full opening requested by the harness and measured | 32 | 15 |
| Reported finish while still closed | 0 | 15 |
| Reached the withdrawal time limit | 1 | 15 |

Every delayed episode that reached the release criterion rose at least 2 mm within 7–20 control ticks, with a median of 15 ticks or 0.50 simulated seconds. The policy proposed an opening in both members of all 29 pairs. There were 15 eligible pairs on IO and 14 on OI. The four groups contributed 6, 7, 8 and 8 pairs. The two delayed starts that did not reach PLACE stopped on an admission failure and a range limit. One more entered PLACE but never reached the release criterion. It finished with the fingers closed.

![Measured tip height after delayed release](return-paths.png)

The plot covers the 29 delayed episodes that reached the first opportunity. Fourteen ended with a closed-hand finish. All 15 others rose to between 98.37 and 100.88 mm, descended by 43.21–45.89 mm and received an opening command 209–221 ticks after the first opportunity. Each subsequently exceeded the withdrawal budget. The 36-tick delay was a minimum waiting period. The teacher required a fresh stable pose before issuing the opening. These movements took place within a single learned PLACE invocation, with no extra attempt or skill switch. This [post hoc trace analysis](return-paths.json) gives no seating or independent recovery credit.

The prompt arm of the experiment has no imposed waiting period after a release opportunity. Its zero count in the closed waiting interval follows from how the intervention is constructed. It cannot establish that the arm never rose before the instructor recognized a valid opportunity.

## What this study can establish

A robot can learn when a demonstrator usually opens the gripper and still withdraw with the tab between its fingers. The [optical update](../revision-v22-coverage-20261215/termination-inventory.json) had 48 PLACE demonstrations with a confirmed opening and a finish. It had no closed-hand abort example. In separate training practice, seven withheld openings ended with the arm rising at least 20 mm and reporting finish. The last jaw-only challenger then lost three previously seated starts through withheld openings. That challenger remains excluded.

This experiment tests the arm's response to an opening that happens late or never happens. It keeps the earlier optical PLACE actor, learned GRASP, two-axis learned CARRY and optical handoff frozen during collection. The ordinary task currently has no qualified replacement motor. The earlier [complete refusal experiment](../revision-v22-stability-20261215/README.md) asked whether the policy would **finish** when execution rejected its jaw command. Its 1/12 result stands. The primary event here is the onset of **upward movement before an opening request was applied**. The arm can move upward without ever reaching a finish decision.

## Paired training conditions

[Practice protocol](../../plans/revision-v22-coordination-practice.json) · [Signed assignment](../revision-v22-release-20261215/coordination-practice-allocation.json) · [Frozen sources](practice-authority.json) · [Roster](practice-assignments.json)

Four new reset groups each cover both familiar racks, four assigned poses and two independently executed conditions. The poses are −12 mm at height 13 mm, +12 mm at both 13 and 17 mm, and +32 mm at 17 mm. Each reset group owns every sibling. All assigned starts count, including those that never reach PLACE. These are 32 matched assignments clustered in four groups. Different executions can arrive with different holds.

The training harness controls **only the finger target during PLACE**. It records the learner proposal first and feeds the next policy call the actual previous command. The learned arm and event outputs determine the movement and termination. The policy sees its ordinary images and measured robot state, without the condition or instructor state.

- In prompt practice an instructor can open after six successive settled samples at the destination estimated from camera evidence and robot kinematics.
- In delayed practice the instructor withholds the command for 36 control ticks, or 1.2 simulated seconds, after the same criterion first holds. The pose must still meet the settlement criterion when opening becomes permissible. A lost hold or a failed alignment can prevent release entirely.

The measurement of interest is a rise of at least 2 mm from the first eligible pose, while the measured gap remains in the held range of 16 to below 35 mm, before the first full opening command takes effect. The time of the decision precedes the next measured response. This exercise cannot identify an actuator failure after an accepted full command. Neither the imposed delay nor the actor's own rising movement is an expert target. No simulator verdicts, clearances, body state, contact labels, seating grades, reviewer calls or task-level routing decisions enter this experiment.

## Independent starts

The [old allocation routine](../../training/revision_v22/release_rollin.py) drew repeatedly until the proposed angular or translational coordinate differed by at least 1.4 in one axis from **every** prior parent. After 46 signed motor parents this search could no longer supply a complete new panel. The [bounded sampler](../../training/revision_v22/parent_space.py) counts the exact integer lattice at four decimal places. It splits each axis at every forbidden interval boundary and removes the resulting occupied boxes. The 678,009,222 remaining points out of 192,010,400,180,001 form 32 cells inside one region narrower than 1.4 in every dimension. Any two remaining points would violate the old spacing rule.

The new series retains the same nominal ranges of ±2 mm, ±3 mm and ±4 degrees. It samples uniformly on the original grid, with a finite rejection budget. It excludes exact historical resets and requires **0.9 mm displacement in the plane or 1.05 degrees in yaw** from each of the 46 signed prior motor parents. These distances are three times the respective measured duplicate thresholds. The 1.4 spacing remains in force between new parents. This changes the sampled distribution relative to previous experiments. The [signed registry](../../training/revision_v22/registry.py) still rejects repeated sources and identical images across parents. Flagged near duplicates require the same independent measured separation checks before use. Allocation variables are inaccessible to the policy.

## What was trained

The [correction rules](../../plans/revision-v22-coordination-queries.json) take only the optical handoff, current and past encoder readings, and actually applied commands through the preceding tick. They ask for opening and holding at the observed release pose. When a still-closed hand rises outside the allowed envelope, the only target is to abort. No unobserved recovery movement is invented. On measured release, the teacher can provide complete withdrawal corrections. After the first teacher stop, later rows are excluded. The actor receives no new switch, latch, phase label or instructor input.

The [fit protocol](../../plans/revision-v22-coordination-fit.json) permits learning only if the practice and correction checks independently pass. It compares the frozen optical parent, a prompt-only refit and a refit using both conditions. Each test fold withholds one entire new reset group. All three members retain their own frozen encoders and GRUs. Only the second shared trunk layer and the motor and event projections may change. The first actor row remains the only row used for live control. All eight demonstration rows contribute where observed. Learner corrections supervise one row at a time.

Predictions on recorded sensor histories test the mapping from observations to commands. Once a candidate proposes a different action, the subsequent recordings describe the collecting policy alone. An offline prediction of abort cannot be credited with preventing a failure. Every motor refit still needs its own development, response, retention and independent qualification tests before serving a world model.

## Held-out prediction results

[Signed sources](../revision-v22-release-20261215/coordination-practice-sources.json) · [Command reconstruction](practice-result.json) · [Correction coverage](query-coverage.json) · [Training inputs](fit-inputs.json) · [Timing audit](timing-report.json)

Sixty-two starts supplied 15,630 observed PLACE steps. The correction instructor supplied 10,972 continue labels, 8 finish labels and 29 abort labels. A label applies to a visited state. It does not assert that following the corrected action would return to the later recorded states. The 29 abort targets carried no arm target. Unobserved futures and censored suffixes remained masked. Rehearsal also used the 48 original optical demonstrations, with 10,549 observed steps. The 24 model files represent two refits, four held-out groups and three separately initialized members in each ensemble.

| Held-out measure | Frozen optical parent | Prompt-only refit | Paired refit |
|---|---:|---:|---:|
| First stop was abort exactly at the closed rise | 0/29 | 0/29 | 8/29 |
| Abort Brier loss at the rise, positive examples only | 1.0000 | 1.0000 | 0.0360 |
| Mean vertical command error during delayed closed release, mm | 1.756 | 1.247 | 0.520 |
| Prompt episodes with an opening proposal in the scored prefix | 32/32 | 32/32 | 32/32 |
| Premature stops on prompt openings | 0 | 0 | 1 |
| Reclosure proposals after measured opening | 0/3,406 | 0/3,406 | 0/3,406 |

The two error measures average within parent, then across parents. Vertical command error uses the local tip Jacobian and compares arm increments to the teacher. It does not measure achieved motion. The Brier comparison scores only positive events, so it does not establish overall calibration. In particular, a high abort probability at a later event cannot undo an earlier stop. All four paired models passed the original demonstration checks.

The required count was at least 15 correct aborts on the 29 measured departures, covering at least three groups, and zero premature stops on prompt openings. The paired model got two exact decisions in each group. Of the other 21 it was early by one tick six times, two ticks nine times, three ticks five times and four ticks once. The [recorded decision](fit-results.json) therefore prohibits a full-data refit and a new qualification from this comparison. No threshold, latency allowance, alternate fold or seed was substituted.

The single prompt exception occurred on OI at +12 mm and 17 mm height. The collecting learner proposed opening at tick 105. The finger instructor had not yet judged the approach stable. At tick 119 the offline paired model predicted abort. The recorded tip was 2.015 mm above its lowest point with a 22.98 mm measured gap. On the original trajectory the arm rose 46.42 mm, returned and first received an actual full request at tick 324. Opening was measured at 326 and the trial timed out. The registered rule counts this as a premature stop. This case exposes a distinction between the first *observed physical departure* and a departure *after the instructor has recognized an opening opportunity*. The model never receives that instructor decision.

## Which observations affected the learned response?

A [post hoc sensitivity check](../../plans/revision-v22-coordination-sensitivity.json) used the 29 matched release opportunities and their frozen held-out models. We aligned each pair at the measured opportunity, kept the history through that observation, and changed the finger channels on subsequent ticks. We advanced all three recurrent states again from the observed prefix. Each factual recurrent state and its explicit features matched the original record exactly. The endpoint was the tick of the delayed arm's measured 2 mm rise.

| Inputs on delayed recipient histories | Prefixes with an abort | Mean abort probability at the endpoint |
|---|---:|---:|
| Unchanged | 29/29 | 0.868 |
| Finger encoders from the prompt sibling | 18/29 | 0.547 |
| Previous jaw command from the prompt sibling | 15/29 | 0.429 |
| Both channels from the prompt sibling | 1/29 | 0.130 |

No prompt recipient switched to an abort during the corresponding post-opportunity window in any of the four conditions. This window excludes the earlier prompt exception described above. The [recurrent comparisons](sensitivity.json) show that both measured response and command history influence the learned decision. Mixed sensor histories can be physically inconsistent. These tests cannot establish what the changed controller would have done in the simulator.

## Evidence and decision

All 38,370 learner calls and 40,440 actuator writes, including 2,070 settlement holds, were independently checked. The signed intervals totalled 893.8 wall seconds. The old sampling rule, separate optical checks and new sampling distribution are documented above. The cumulative 2.2 cost is 1,995 starts across many roles. No evaluation or qualification examples entered the fit.

The first input preflight halted before training when CPU normalization differed from the GPU implementation by up to 5.96 × 10⁻⁸. A [separate arithmetic correction](native-parity.json) changed only the two normalization checks, retaining exact equality. The policy-device normalization matched all 187,560 finger entries. The fit launcher later exited with status 143 after writing all 24 checkpoints and the result. Independent read-only verification loaded those exact files and reproduced every result without refitting or repeating any simulation.

**M2 remains open.** The exercise found evidence that the learned response depends on finger measurements and command history. It has not produced a qualified controller. A new study should first establish whether delaying withdrawal until the measured hand opens can preserve a successful continuation, and distinguish this response from simply stopping early. It must preserve the original qualification, retention and independent verification requirements. A looser timing cutoff applied to these observations cannot reopen the study. Skill choice, RQ3 and M5 have no new performance credit.
