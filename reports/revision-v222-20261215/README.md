# ReviseWAM 2.2.2 · Can the model predict its own next command?

**Yes, for many second commands. Longer predictions still fail.** On four held development groups, providing the current motor target to the transition model improved second-command agreement by **12.02 percentage points for GRASP** and **7.95 for CARRY** against a matched masked model. The advantage was positive in every group at every seed. Most of the improvement over the older model comes from accounting for how the joints track their targets. A simple tracker beat the corrected model on CARRY. The experiment tested archived motion. The robot made no new task decisions.

[Phase C specification](../../REVISEWAM_2_2_2_PROTOCOL.md) · [Registered experiment](../../plans/revision-v222-dynamics.json) · [Per-parent and seed metrics](motion.csv) · [Gained and lost windows](paired.csv) · [Verification](../../handoff/V2_2_2.md)

![Command prediction and the effect of a camera refresh](motion.png)

## What changed

The old model predicted nine joint increments directly. The [new response model](../../training/revision_v222/responses.py) starts from the latest measured velocity. It learns how acceleration depends on four recent increments, the previous applied target error and the proposed target error. Per-parent and per-trajectory weights prevent long recordings from dominating. The simple version fits separate arm and finger regressions. The corrected version allows the response to vary with joint configuration, downweights large residuals during identification and learns a bounded neural correction from the actor's state. It also predicts 24 visual-feature changes and three exit logits. The masked version refits **both** the tracking calculation and the network without the current target.

For every future tick, analytic kinematics and the actual frozen GRU produce the next proposal from predicted sensors. The actor, gripper limits, camera timing and all seven candidate definitions were unchanged. The first recorded action is available only to the factual one-step error calculation and supervised training. Freely decoded agreement starts from the measured prefix and recomputes every action. No future sensor, setup label or simulator score drives that prediction.

- **Sample.** The original BC05 rack-free A_fit archive provided 84 training pickups from groups 0–5. Four stopped before CARRY. The optimization used 20,846 GRASP and 9,212 CARRY transitions. Training-only exploration examined velocity and linear fits, with a three-update GRASP wiring check before registration. Groups 6–7, used for the previous diagnostic, were excluded. Groups 8–11 provided 56 diagnostic starts, 56 GRASP and 53 CARRY trajectories. They were historical development practice for another purpose, hence no fresh-transfer claim.
- **Lock.** The [source manifest](authority.json) preceded all 12 registered fits. Three seeds per skill and branch, matched initialization and sample order, 480 updates each. All [final weights](frozen-models.json) were sealed before extracting the [diagnostic sensors](held-packets.json). No seed or epoch selection. The earlier masked and unmasked models were evaluated unchanged on these same groups. No opportunity screen or confirmation trajectory was fitted.
- **Measurement.** All 13,317 GRASP and 5,754 CARRY windows include nine accepted commands in one invocation. The first command is decoded from a recorded actor state. Agreement then requires the same commands within 0.1 mrad on each arm joint and 0.02 mm per finger, compatible dispatch, events and exposure timing, and no earlier invalid step. Count the full prefix through each horizon. Average windows within parent, then parents equally, then the three seeds equally. The old and deterministic controls have one fixed prediction each.

## Results

| Through the second command | GRASP | CARRY |
|---|---:|---:|
| Previous model, current command available | 0.01% | 0.00% |
| Previous model, current command masked | 0.00% | 0.00% |
| Constant velocity | 38.18% | 11.74% |
| Linear tracking with previous visual head | 59.17% | **73.00%** |
| Corrected model, current command masked | 48.52% | 62.67% |
| Linear tracking with new visual head | 58.34% | 70.62% |
| **Corrected model** | **60.55%** | **70.62%** |
| Corrected model, reuse last features at refresh | 63.90% | 74.15% |

| Corrected model by horizon | 1 tick | 2 ticks | 3 ticks | 6 ticks | 9 ticks |
|---|---:|---:|---:|---:|---:|
| GRASP | 100% | 60.55% | 29.25% | 0.200% | 0.0025% |
| CARRY | 100% | 70.62% | 38.43% | 0.386% | 0.0057% |

The first tick checks the actor and packet. The second tests a predicted successor. A missed command ends agreement even if later physical motion would recover. The result cannot determine whether any policy would have seated successfully.

| Corrected minus comparator, percentage points | GRASP, mean and parent interval | CARRY, mean and parent interval |
|---|---:|---:|
| Matched mask | +12.02 [11.48, 12.57] | +7.95 [7.41, 8.37] |
| Linear tracker with previous visual head | +1.38 [−0.82, 2.89] | −2.38 [−2.93, −1.79] |
| Linear tracker with new visual head | +2.21 [0.49, 3.38] | approximately 0 [−0.04, 0.06] |
| Reuse last features | −3.36 [−3.71, −3.04] | −3.53 [−4.37, −2.85] |

The [registered action criterion](comparison.json) passed for both skills. The separate nonlinear criterion passed for GRASP on three of four parents against both linear controls. Its advantage over the simpler tracker remains uncertain. It failed for CARRY. The intervals enumerate all 256 resamples of four parent groups and are descriptive. Windows overlap, and seeds share experience. The experiment is too small for population inference.

**The next error is visual prediction.** With no new exposure on the first transition, the corrected model matched the second command in 87.87% of GRASP and 100% of CARRY windows. When an image refreshed, agreement dropped to 5.54% and 11.80%. Reusing the last features on exactly those refreshes instead yielded 15.65% and 22.39%. The zero-change control improves the result but still loses most refreshes. No controller was switched to that control.

## Failed pickup retained

After the fit lock, the legacy loader stopped on a log containing 228 proposals but 227 accepted writes. Before any comparison, a [narrow readout amendment](veto-amendment.json) bound the source and all existing packets. The original actuator calculation reproduced every write and the terminal fifth consecutive severe clamp. The [receipt](veto-receipt.json) records the unissued proposal. The final pickup contributed all 219 complete GRASP windows and no invented CARRY or post-veto state. A serialization wrapper converted NumPy indices to JSON integers. The original model locks, selected parents, metric definitions and scoring program stayed fixed.

## Where Phase C stands

The [role inventory](eligibility.json) covers 49 schedules, including 1,592 signed starts in 19 cohorts. It found **96 historical B_old_fit assignments under BC05 PLACE, zero eligible P1 placement fit assignments and zero dedicated route_fit assignments**. Candidate B requires the three-member P1 PLACE ensemble. Both 112-start opportunity screens remain assessment-only. The [reviewer issues](../revision-v221b-20261215/README.md) also remain open. No full WAM, new seating labels, motor changes, physical autonomous revision, task improvement or deployment claim follows.

1. **Prediction.** Keep these predictors frozen. In a separately registered comparison on disjoint data, test whether predicting the next *change at exposure time* from the last observed image features and intervening motor response beats feature reuse. Include simple linear tracking, the present corrected model, a command mask and unchanged-feature controls. Report the effect at refresh separately. Do not optimize the same four groups again.
2. **Task evidence.** Bound one independent optical challenge on fresh data, without changing the reviewer or policies. Resolve family eligibility under §6 before any seating-based fit. Obtain separately registered P1 held-tab placement evidence and independent routing practice with actual alternatives. Preserve the unseen constraint. No old assessment can be relabeled into these roles.
3. **Decision and revision.** Compare the full model against a direct RGB predictor and retrieval. Test skill routing separately. Only after sealing the old task can new placement evidence ask whether rereading the upstream archive changes a useful early decision. M4 and M5 remain closed.

[GRASP evidence](grasp-windows.json) · [CARRY evidence](carry-windows.json) · [Verification receipt](verification.json)
