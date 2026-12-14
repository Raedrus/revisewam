# What the action model learned

14 December 2026 · K=0 development study · [Experiment](EXPERIMENT.md) · [Implementation and roadmap](../../handoff/V2_01.md)

## What trained

The three independently initialized fits used the same learned actors, targets and split. Each step model predicts the result of a commanded motion. Each endpoint model predicts the remainder of a skill from its initial state, goal and up to three imagined commands. The grip forecast learns from old pickup recordings reread by a placement-trained reader. One model version has a 1,263,434-parameter pre-contact planning path including 257,916 actor parameters. The frozen DINOv2 backbone, residual bank, alternative models, training-only reader and buffers are counted separately or excluded from that path. [Training and checkpoint receipts](model-summary.json)

| Partition | Independent draws | Attempts | GRASP steps | CARRY steps | PLACE steps | Observable evidence |
|---|---:|---:|---:|---:|---:|---|
| A fit | 12 | 168 | 41,491 | 18,708 | 0 | 161 lifted, 113 accepted arrivals, 48 unknown after carry |
| A validation | 4 | 56 | 14,269 | 6,289 | 0 | 55 lifted, 38 accepted arrivals, 17 unknown after carry |
| B fit | 12 | 96 | 0 | 0 | 18,240 | 51 measured openings, 27 observed completions |
| B validation | 4 | 32 | 0 | 0 | 6,064 | 18 measured openings, 9 observed completions |

The counts cover each role's permitted training or evaluation view. The B preparation motions ran physically but are absent from the B model inputs. The completion label combines the frozen reviewer with opening and final gripper clearance from encoders. Independent terminal scores remain separate. [Archive receipt](archive-summary.json)

**Two different questions have different denominators.** The robot reached the end of the CARRY motion 55 times in A validation. An endpoint pose derived from encoders exists for all 55. Only 38 had a sensor-qualified arrival for the grip target. A failed sensor handoff remains unsuccessful for the task. No successful-lift example in A had a known negative carry-entry or arrival label. Those two factors therefore use smoothed constants. A high conditional probability provides no evidence that the model can detect those failures. For example, the seed-17 joint transport Brier score is 0.022 on 39 known outcomes. Allowing arbitrary labels for 17 unknowns gives bounds of 0.017 to 0.285 over all 56. [Calibration, missingness and bounds](held-out.json)

## Predicting motion

The action-input, command-blind and persistence columns use the same measured observations. The command-blind model still knows the skill goal, physical state, recurrent state and previous servo target. Persistence predicts unchanged measurements. All columns average the three seeds on the same trajectories. The current-action input improves ordinary next-joint prediction for all three skills.

| Skill | Action input, mrad | Command blind, mrad | Persistence, mrad | Tip head, mm | FK of predicted joints, mm | Gap head, mm | Sum of predicted fingers, mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| GRASP | 0.0875 | 0.1017 | 2.8138 | 1.397 | 0.080 | 0.356 | 0.045 |
| CARRY | 0.0714 | 0.0846 | 3.7630 | 1.594 | 0.057 | 0.015 | 0.008 |
| PLACE | 0.1091 | 0.1282 | 4.0926 | 0.779 | 0.059 | 0.338 | 0.079 |

The arm metric is mean absolute error across seven joints. The tip metric is the Euclidean distance from the position derived by forward kinematics from measured joints. The gap is the sum of the two measured finger positions. The last four columns use the same action-conditioned network. Deriving both quantities directly from predicted joints improved agreement in all three skills. The original gap head lost to persistence for all three. The diagnostic calculation changed no command. [Consistency audit](kinematic-consistency.json)

![Held-out one-step errors and seed ranges](motion-prediction.png)

The four-coordinate model did not consistently benefit from local imagination. Average arrival tip errors on the 55 completed carries were 6.69 mm with both prefixes, 6.21 mm with both removed, 6.24 mm without GRASP and 6.24 mm without CARRY. Full versus endpoint-only by seed was 8.08 versus 5.69, 6.19 versus 5.79 and 5.81 versus 7.15 mm. These results do not support a robust endpoint advantage.

## What happened when the commanded motion changed

The intervention changed the second arm joint by ±0.0075 rad on the second command of a skill. For each reset family, the experiment compared two separate perturbed executions with a nominal execution. A valid contrast needs both starts matched, both command increments within training support, and a realized perturbation of the right sign. The metric is absolute error in the **change** in the next measured joint, averaged over eligible signed contrasts and seeds. The independent unit is the draw, so two signs from the same draw are correlated.

| Skill | Eligible contrasts | Draws | Action input, mrad | Command blind, mrad | Persistence, mrad | Direction agreement, action / blind |
|---|---:|---:|---:|---:|---:|---:|
| GRASP | 12/12 | 6/6 | 0.505 | 0.617 | 0.617 | 12/12 vs 0/12 |
| CARRY | 6/12 | 3/6 | 0.681 | 0.775 | 0.759 | 5/6 vs 5/6 |
| PLACE | 5/12 | 5/6 | 0.730 | 0.804 | 0.819 | 5/5 vs 5/5 |

GRASP is the strongest local evidence. Its direction was correct for each signed effect across all seeds. The command-blind prediction of no change could not indicate the direction. The action model still missed much of the magnitude. The CARRY criterion required at least four effective groups and failed. For PLACE, six contrasts were outside support and one failed matching. The signs on the remaining five carry little independent information because the blind and persistence controls also got them right. Neither full tip nor gap effects consistently improved over persistence. [Every contrast, endpoint comparison and support bound](action-effects.json)

**Interruption.** The supervisor exited with status 143 after 48 complete interventions. Two trials had recorded 243 and 245 GRASP targets and no CARRY target. Their partially written files are preserved and hashed, with no simulated successor invented. Both slots remain spent. The four scheduled starts with no slot directory ran exactly once. The final account is 54 charged, 52 complete, two interrupted. One missing nominal trial removes two signed comparisons and one missing perturbed trial removes a third. A further three CARRY comparisons failed matching. The available-case results cannot support a claim across all skills. [Incident](interruption.json) · [Recovery](recovery.json) · [Sealed observation inputs](intervention-inputs.json)

## What memory contributed

The prior fit uses A fit draws 0–7, the 28 practice examples come from draws 8 and 9, and 10–11 teach the correction. Every donor must have closed before its query. The two collectors sometimes overlapped near a draw boundary. Individual completion times restrict retrieval even for historical diagnostic baselines. These are offline fits on disjoint groups. There is no claim of online training on a wall-clock stream. All 56 held-out queries had at least one eligible earlier support entry for each branch. This panel cannot demonstrate correct rejection outside support.

| Held-out metric | Seed 17 | Seed 29 | Seed 53 | Mean |
|---|---:|---:|---:|---:|
| Grip forecast with memory | 0.4707 | 0.4765 | 0.4252 | 0.4574 |
| Same forecast with empty memory | 0.6462 | 0.6021 | 0.5745 | 0.6076 |
| Direct grip predictor | 0.4459 | 1.0009 | 0.6440 | 0.6969 |
| Per-command mean | 0.4735 | 0.7713 | 0.4663 | 0.5703 |
| Direct retrieval | 0.3657 | 0.4428 | 0.3605 | **0.3897** |
| Measured-hand placement Brier | 0.1940 | 0.1244 | 0.2168 | 0.1784 |
| Direct scorer Brier | 0.1923 | 0.1354 | 0.2322 | 0.1866 |

The first five rows are mean squared errors on standardized hold coordinates on 38 known A arrivals. Each seed uses its own reader and the same scale within that seed. Lower is better. The last two rows concern the observed arrival hand rather than the pre-contact forecast, with 32 known outcomes in B. The observed prevalence predictor fitted on B gives a Brier score of 0.2021 on B validation. Memory helped the forecast relative to empty context. Direct retrieval remained better at predicting the hand code for all three seeds. None of these scores constitutes a completed physical seat.

## Where the three-step prediction breaks

The original planner decodes three rows per skill before its longer-horizon summary. All 168 within-draw goal pairs in A validation differed at the first issued command. The first imagined command reproduced the actor at all 56 GRASP starts, 55 CARRY starts and 32 PLACE starts when initialized from the corresponding real skill entry. At command two, the three seeds matched 0/0/0 GRASP starts, 1/0/0 CARRY starts and 0/0/0 PLACE starts. None matched the full three-command entry prefix. The tolerance was 0.1 mrad for each arm joint and 0.02 mm per finger. Later command targets cannot validate a prediction whose action prefix has diverged. [Original prefix audit](prefix-audit.json)

The 64-coordinate actor state contains 40 recurrent coordinates and 24 pose, velocity, finger and context coordinates. In a **diagnostic only**, replaying measured recurrent coordinates while retaining the other predictions reduced GRASP's average maximum joint-target error from 0.725 to 0.233 mrad. Replacing only the other 24 coordinates left 0.716 mrad. The corresponding CARRY errors were 0.453, 0.201 and 0.431 mrad. For PLACE they were 0.667, 0.344 and 0.630 mrad. Actual successor evidence is allowed in this attribution test only. [State substitution audit](second-command.json)

### An alternative that uses only the current exposure

The actor already knows how to update its memory. Within one exposure, use the learned transition to predict joints, run forward kinematics and advance the **same frozen actor GRU** with the predicted measurements, predicted previous command and current image features. Decode the next action from this updated state. The [implementation](../../training/revision_v2/window_audit.py) generates all three rows before comparing any to the real commands. It never reads the next exposure. There is no weight update. This was developed after seeing the error on the same validation draws. The result is exploratory.

![Predicted-command agreement within a camera interval](recurrent-diagnostic.png)

| Skill | Complete windows | Original through row 2 | Recurrent through row 2 | Blind joint predictor with GRU through row 2 | Original through row 3 | Recurrent through row 3 |
|---|---:|---:|---:|---:|---:|---:|
| GRASP | 4,738 | 0.57% | 57.48% | 53.45% | 0.01% | 29.38% |
| CARRY | 2,063 | 2.28% | 57.88% | 51.37% | 0.08% | 25.08% |
| PLACE | 1,998 | 0.73% | 37.52% | 36.88% | 0.02% | 10.52% |

Both prefix lengths use every complete three-command exposure as the denominator, including divergence at earlier rows. Each reset draw counts equally. Each role has only **four independent draws**. These windows include intermediate motion. Only 56, 19 and 11 respectively began at skill entry and had a full three-row camera interval. The live candidate planner lacks future CARRY and PLACE frames. No measured downstream image can be used to improve a pre-contact score. The principle needs a separate experiment with predicted handoff features and a fallback at a new exposure. The recurrent update recovers substantial command agreement even with the blind joint predictor. Its benefit cannot all be attributed to current-action conditioning. No variant received physical task credit. [Window summary](window-summary.json) · [GRASP](window-audit-0.json) · [CARRY](window-audit-1.json) · [PLACE](window-audit-2.json)

