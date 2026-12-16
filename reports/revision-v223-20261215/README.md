# ReviseWAM 2.2.3 · Visual prediction between camera exposures

**GRASP benefited from forecasting the next visual features. CARRY had a smaller, less consistent result.** On 28 fresh simulated pickups, the plain visual predictor improved GRASP second-command agreement at camera refresh from 17.48% to 32.31%. It did about as well when the current command was hidden from the visual branch. The data support using visual history for prediction. Whether the model predicts how a different action would change the image remains open.

[Study registration](../../plans/revision-v223-exposure.json) · [Fitting rules](../../plans/revision-v223-visual-fit.json) · [Results by seed](rates.csv) · [Paired gains and losses](paired.csv) · [Verification](../../handoff/V2_2_3.md) · [Training data preparation](PREPARATION.md)

![Camera refresh results for the learned upstream skills](refresh.png)

## The controlled comparison

A camera image normally arrives every third control tick. At other ticks the actor uses cached features. The [2.2.2 study](../revision-v222-20261215/README.md) showed that forecasting the visual update could be worse than reusing the last feature vector. This experiment isolates the update, with frozen BC05 actors, joint dynamics, kinematics, camera timing and guards. Except in the separate linear tracking control, every variant uses its corresponding frozen 2.2.2 joint model. No variant was promoted.

The experiment assigned all seven allowed offsets and heights on each of four newly prepared free-pickup groups. Each run ended before PLACE. All 28 reached the pickup-only endpoint. All 10,044 learned proposals, guarded targets and simulator target writes matched on replay. This checks commanded motion. There was no live grasp selection, routing, seating or repair test.

| Visual branch | GRASP at refresh | CARRY at refresh | GRASP through tick 3, all starts | CARRY through tick 3, all starts |
|---|---:|---:|---:|---:|
| Previous 2.2.2 predictor | 6.86% | 12.16% | 31.31% | 38.13% |
| Reuse cached features | 17.48% | 21.18% | 37.32% | 43.70% |
| Plain learned change | **32.31%** | 22.10% | 43.63% | 44.17% |
| Hide action from visual branch | 32.48% | 22.36% | 44.10% | 44.31% |
| Supply penalty | 31.53% | **23.78%** | 43.72% | 45.21% |
| Centered sliced penalty | 32.00% | 22.36% | 43.93% | 44.46% |
| Both penalties | 30.95% | 22.44% | 43.27% | 44.29% |
| Linear tracker with cached features | 16.66% | 20.81% | 29.40% | 42.95% |

Bold indicates the two branches that met their registered comparison criteria. The primary denominator was 2,202 [GRASP](grasp.json) and 989 [CARRY](carry.json) refresh windows. The full horizon test used 6,637 and 2,959 overlapping nine-tick windows respectively. The first command is decoded from measured state. Later commands are generated from predicted observations and the actual frozen GRU. A prefix must match the guard, dispatch, camera clock, event and all nine bounded targets within 0.1 mrad per arm joint and 0.02 mm per finger. No later match rescues a broken prefix.

- **GRASP.** Plain prediction gained 14.83 percentage points over reuse. The gains by seed were 16.57, 14.17 and 13.75 points. The four parent gains were 14.55, 15.50, 14.58 and 14.70 points. At tick 3 across all windows the gain was 6.31 points. None of the regularizers outperformed the plain model consistently.
- **CARRY.** The plain model gained 0.93 points over reuse, with a loss in one seed. It missed the primary criterion. The secondary supply variant gained 2.60 points over reuse and 1.67 over plain. It beat plain in three groups and tied in one. Across seeds, it gained 49, 48 and 69 refresh matches while losing 19, 39 and 58 relative to plain. It is a hypothesis for replication.
- **Action dependence.** Hiding the current command and its predicted joint change from the visual network altered agreement by +0.17 points for GRASP and +0.26 for CARRY relative to plain. Both controls retain previous targets, current actor memory and the same action-aware joint branch. Neither result establishes that the visual predictor needs the current command. Passive execution cannot isolate the response to an alternative command.
- **Representation.** Supply regularization raised the effective rank of the CARRY visual code from 6.86 to 11.15. On GRASP it raised rank from 9.51 to 12.25 while reducing refresh agreement. More variation alone is insufficient.
- **Horizon.** Plain GRASP matched through six commands on 3.96% of windows and nine on 0.28%. Supply CARRY reached 3.64% and 0.24%. Reuse did better at nine ticks for both. These figures rule out a claim of reliable long-horizon imagination.

The four reset groups have equal weight, followed by equal seed weight. The central 95% intervals from all 256 parent resamples were +14.56 to +15.27 points for plain GRASP versus reuse, −0.33 to +2.19 for plain CARRY versus reuse, and +0.56 to +2.66 for supply CARRY versus plain. Four groups and overlapping windows support descriptive comparisons only. The many seeds, windows and secondary variants provide no additional independent task trials.

## What was trained

Only [the visual branch](../../training/revision_v223/visual.py) changed. Each role-authorized training prefix supplied cached 24-D visual features, the frozen actor state, recent joint increments, past target error, public goal, camera age, proposed command and predicted joint change. A 96-D intermediate state projects to 64 coordinates. A zero-initialized residual predicts changes within the frozen actor's feature range. The [loss](../../training/revision_v223/fit.py) combines next-feature regression with error in the next command decoded by the frozen actor. Future observations and issued commands appear as training targets only. No privileged simulator state, contact, scoring channel, task feedback or prior assessment group entered the optimizer.

The supply variant adapts the capacity comparison in [SADL, §3 and Algorithm 1](https://arxiv.org/html/2611.21596v1). Here the demand reference uses a detached variance deficit. The supply penalty acts only on the intermediate visual representation. The sliced variant adapts the characteristic-function regularizer in [LeJEPA, §5](https://arxiv.org/html/2511.08544v1) to eight fixed blocks of eight directions. The penalty centers four ordered prefixes within a trajectory. The uncentered representation is preserved for prediction. These are visual-branch adaptations. The planned shared-belief and fixture comparisons remain open.

Training used six historical A_fit groups, 84 GRASP and 80 CARRY trajectories with 6,896 and 3,047 candidate refresh examples. Two-update development checks used training records only. The [motion registration](motion-authority.json) preceded acquisition. Acquisition was blinded while the final training and readout code was completed. The [fit manifest](fit-authority.json) followed roster closure and preceded the 30 registered fits. Each branch trained for 480 updates with the same batch sequence and initialization within skill and seed. All [weights](frozen-vision.json) were fixed before the [validation replay](validation-packets.json). The whole readout was reproduced without retraining.

## Camera warnings and sensitivity

Isaac Sim reported three discarded render frames in the log intervals for starts 13 and 14. All 3,405 stored captures were present on the scheduled ticks. The two wrist crops were identical between ticks 81 and 84 on start 14 while an arm joint moved about 0.0284 rad. This is consistent with one stale view. The logs cannot establish exact source exposure time. [The capture audit](capture-audit.json) preserves the alerts. No trial was removed or replaced in the primary analysis.

Excluding both affected starts in a separate post-hoc check gave 32.54% versus 17.52% for plain GRASP versus reuse, and 23.42% versus 21.08% for supply CARRY versus reuse. The direction of those effects survived. The sensitivity result had no effect on training, model selection or the registered verdict.

## Decision

Keep these weights frozen as research comparisons. The next useful test is a matched intervention on fresh development starts. Test whether a change in candidate command predicts the **direction of the observed change** better than an otherwise identical action-blind visual model. Pair that with the planned event-window and endpoint controls. Do not optimize on these 28 starts. The integrated WAM still needs independent qualification, P1-compatible placement evidence and actual routing alternatives. No autonomous revision or M5 claim is unlocked.

[Locked verdict](comparison.json) · [Verification receipt](verification.json)
