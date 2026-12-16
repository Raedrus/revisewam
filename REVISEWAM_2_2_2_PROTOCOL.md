# ReviseWAM 2.2.2 · World model and retrospective revision

**Phase C implementation specification · 15 December 2026**

**Goal.** Given the same sensor history, motor library and action budget, establish whether predicting consequences improves a real first attempt, whether the WAM chooses the right learned skill during execution, and whether a new downstream requirement can improve earlier choices by rereading old pickups. Report those three answers separately. An inconclusive or negative result closes that comparison with its records intact.

The [2.2 master](REVISEWAM_2_2_ARCHITECTURE_DESIGN.md) and [revision theory](REVISEWAM_2_2_REVISION_THEORY.md) govern. [2.2.1](REVISEWAM_2_2_1_PROTOCOL.md) and [2.2.1B](REVISEWAM_2_2_1B_PROTOCOL.md) were bounded development exceptions. This document defines the implementation order within §9.2 and §10.2. It grants no additional live motion, new-task exposure, M2 repair, promotion or confirmation. The first [offline registration](plans/revision-v222-dynamics.json) has its own finite budget. Later collections require their own sealed roles, inputs, schedules, gates and authority before execution.

## Starting state and scope

[Candidate B](reports/revision-v221b-20261215/README.md) is the development benchmark. With free pickup, BC05 GRASP and CARRY, the three-member P1 PLACE, the original optical handoff and the clean RGB reviewer, the winning offset reversed on four parents. The losing offset withheld release. This supports a release-sensitive decision test. It cannot identify a need for a richer hand representation. A direct RGB ranker could solve this fixture. Candidate A used a different bundle. Never pool these trials or promote one bundle on independent scores.

Keep the exact Candidate B versions, guards, physics, sensor calibration, command cadence and settlement rule. Keep every earlier failure visible. The separate earlier one-attempt selector established a model-to-motor connection for GRASP only. Candidate B used assigned interventions. Full family qualification remains open, including the two raw RGB false seats. No fixed action selected from test results may be embedded in a policy.

The only information crossing the live boundary is calibrated RGB, measured encoder history, previous applied target, public goal, observation timing and the model's own state. No schedule, layout name, hidden shift, true pose, contact, simulator outcome or descendant enters fitting, supervision, thresholding, stopping, uncertainty, calibration, routing or repair selection. Keep the step-90 signal diagnostic only. The reviewer sees anonymous before/settled RGB only. A separate event reducer combines it with observed opening and withdrawal. Seal all predictions and attempts before the external score is revealed. Independent scoring may invalidate a claim or diagnose an error. It cannot select training cases or a model.

## 1 · Short-horizon consequences

Start from [the diagnostic](reports/revision-v221b-world-20261215/README.md) in which substituting recorded joints restored most second commands. Keep the actual frozen actor GRU, analytic Panda kinematics, seven arm plus two finger targets, 24 visual coordinates and three termination logits. Use the existing 5-tick sensor history. Learn a tracking response from recent joint increments, the preceding target error and the current bounded target error. Predict the unexplained motion using a configuration-dependent correction and an actor-conditioned network. The command-masked comparator removes the current action from every transition path. Both branches retain the real decoder, past command, actor memory and legal observations. They differ only in access to the current command.

Fit on permitted old GRASP and CARRY histories. Report the frozen 2.2.1B networks, velocity, learned linear tracking, tracking plus correction, its masked counterpart and the visual refresh ablation. Keep horizons 1, 2, 3, 6 and 9, the original action tolerances and first-disagreement censoring. Compare cached and refreshed visual features separately. Each actor sees its own imagined successor and retains its own recurrent state. The first command starts from a measured state. Only later commands test imagination. No measured future state can enter free prediction.

This is a bounded engineering test with no live authority. The [registration](plans/revision-v222-dynamics.json) defines the stop. A favorable result can nominate a mechanism for subsequent checks. A negative result leaves that claim unsupported. No second optimization round on the diagnostic groups. Endpoint and direct controls remain useful regardless. Match PLACE to P1 before fitting that skill's dynamics. No inference about intervention response follows from passive trajectories alone.

## 2 · Evidence for the old task and a shared WAM

Before any new task fit, publish a compatibility and role inventory. Do not silently replace P1 by a historical BC05 PLACE or a supported-family refit. Preserve §6 family-specific motor and handoff requirements. Keep the reviewer question finite. At most one separately registered, independent optical challenge per claimed family, with at least 16 fresh parent groups, both classes with at least three known examples each, at least 80% jointly known, 90% agreement on accepted cases and zero observed false seats. Include matched hand poses, flush versus perched, open versus closed withdrawal, occlusion and clear geometric misses. Keep the raw-call test and full event-chain test separate. Use approved independent blind optical reference only. Insufficient evidence leaves seating-dependent work closed. No threshold or training change from the challenge.

The A and B letters below denote experience pools, independent of the names of the development fixtures.

| Role | Observation and update | Required separation |
|---|---|---|
| Old B fit | Independently prepared held tabs. Fit the hand-only 4-D reader, fixture encoder, P1 effects and conditional opening, withdrawal and seating heads. | Hide pickup preparation, action labels and origin. Hold out B validation parents. |
| Old A fit | Rack-free raw pickups with verified camera, finger and command histories. Apply the frozen reader to eligible arrivals. Fit the pickup-only forecast and survival. | No fixture, placement gradients or seed identifiers. Reserve dictionary parents separately from forecast fit and access. |
| Route fit | Independent old-task attempts, interruptions, mixed entries and assigned admissible alternatives. Fit common belief, progress, intent, entry support, option transition, continuation value and direct head. | Supervise only executed alternatives. Keep calibration and assessment disjoint by parent. No prescribed stage at inference. |
| Development, qualification and access | Frozen checks on assigned roles only. | Never train, add memory or choose labels from either 112-start screen, a challenge or confirmation. |

Screen sources by actor and preprocessing hash, handoff, action definition, review lineage, effective parent, duplicates, camera timing and stored feedback. Count every failed preparation. Bind splits before exposing outcomes. With compatible data, fit the frozen DINOv2 visual paths, causal task belief and relational hand–fixture scorer under §§3–6. Keep the restricted A forecaster separate from shared task belief. Fit the two-timescale bridge with two predicted event windows per invocation, including no-window and overlapping cases. Decode six input knots between windows and advance the real GRU. Compare endpoint-only, direct memory regression and local-response ablations. Live control executes every tick. Use independent seeds, fit-only normalization, parent-balanced losses and fixed final snapshots. Optional centered subspace regularization and SADL require distinct comparisons with plain features. No rank metric can substitute for behavior.

## 3 · RQ2 grasp decision

The shared decision function owns the action. From the same pre-motion observation compare the seven registered offset/height pairs with identical action support, first-attempt budget and fixed decoders. Score mutually exclusive failure, placement and continuation branches with the horizon-limited backup of §5.4. Count each survival or release factor once. Include center, best fixed, equally informed direct RGB, sensor retrieval, old point forecast, command-masked and endpoint-only predictors. Retain the original unmodified control and a no-headroom case. The experimenter cannot supply the winning offset or restrict a menu by rack.

Lock the observation digest, all predicted outcomes, support vetoes, model hashes, chosen skill, exact offset and height **before motion**. Bind those arguments to the learned decoder in the same trial. Check raw proposals, bounded writes and readbacks. Score all failures, refusals and aborted attempts. Preserve the original selected intent after a failed start. On matched prefixes swap imagined successors while keeping option identity, direct logits, observation and support fixed. Verify that the predicted effect agrees with actual outcomes of fresh supported interventions. Require first-attempt benefit against strong alternatives and a consequence-dependent decision. A tied direct predictor limits the planning claim even at perfect task success.

## 4 · RQ2 live skill routing

At each decision, compare fresh or continuing GRASP, CARRY and PLACE invocations under a shared measured belief and remaining budget. Stop on supported terminal evidence, abstain on absent support and prohibit an ordered fallback. Do not feed the schedule, elapsed demonstration stage or a prescribed next action. At least 40% of deliberately ambiguous starts must support competing motor skills. Include continued CARRY versus starting PLACE on a qualified interior handoff and cases favoring each. Compare fixed sequence, learned direct routing, nearest entry, gate alone, matched and shuffled successors. Require better executed decisions on fresh interrupted and mixed starts, ordinary-start retention, at least 90% correct refusal on registered unsupported corruptions and zero fallback dispatch. Two grasp arguments cannot satisfy this test.

## 5 · RQ1 retrospective revision

Seal the old WAM, eligible pre-shift archive and all controls **before** new B. Reserve genuinely unseen geometry, keeping IO, OI and the two screened fixtures familiar. Test pickup interference separately. On independent new-B placements compare the old model, strong score and fixture refits, fixed-code forecast repair, equally wide old-code and generic wrist controls, and a nested 4→8 reader with a dedicated hand path. Freeze the four original coordinates. Admit expansion only on independent evidence that extra hand measurements resolve a consequential distinction.

Export only the frozen hand reader and allowed preprocessing. Reread old A with no new upstream fit trial after discovery. Keep coarse probabilities, transport and placement payoffs fixed in the primary mechanism comparison. Within each supported cell reweight the old conditional distribution by the exponential of a learned forecast correction and renormalize. Zero correction must recover the exact prior. Compare continuous point prediction, true no-reread, restricted reread, command mean and within-command shuffled correspondence. Evaluate on disjoint parents at reset, lift and carry. Report the earliest usable timing and executed effect. A lift-only improvement cannot earn reset credit. Report the §7.4 decision bound separately from physical benefit.

## Exit and handoff

Freeze separate verdicts for grasp planning, live routing and retrospective benefit. Use independent parents as the unit of replication. Predeclare matched arm budgets, seed aggregation, effect sizes, treatment of unknowns, multiplicity and stopping rules before each new assessment. Include losses on previously successful starts. No rearrangement of these stages releases M4 or M5. For M4, compare KEEP and authorized model repairs first, followed separately by policy or router repairs. Blind discrepancy detection may open a comparison. It cannot choose a repair. Use independent SELECT and VERIFY data and atomic rollback. M5 remains sealed.

| Implementation | Responsibility |
|---|---|
| [2.2.2](training/revision_v222/) | Isolated role audit, short dynamics, paired comparisons, fixed budgets and receipts |
| [2.2](training/revision_v22/) | Shared belief, invocation, bridge, placement, planning, archive, revision, monitoring and repair contracts |
| [2.2.1B](training/revision_v221b/) | Frozen comparison packets and synthetic integration controls only |

The current delivery is complete when the eligible offline test has a reproducible outcome, the old-task dependencies have explicit evidence, and unavailable claims remain closed. An implemented interface has no physical credit on its own.
