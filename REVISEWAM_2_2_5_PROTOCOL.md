# ReviseWAM 2.2.5 · The WAM chooses and executes

**Development implementation under [2.2](REVISEWAM_2_2_ARCHITECTURE_DESIGN.md) and [Phase C](REVISEWAM_2_2_2_PROTOCOL.md).** Can a model forecast the effect of each grasp, choose an intent from its own observation and dispatch compatible learned skills on that same trial? Can the resulting hand measurements revise the next forecast without a new collection of placement labels?

This page is an implementation guide. Four machine-readable plans contain the binding precommitments. [Practice](plans/revision-v225-practice.json) preceded acquisition. [Model fitting](plans/revision-v225-model.json), [live comparison](plans/revision-v225-live.json) and [on-task revision](plans/revision-v225-stream.json) were fixed before training. All are old-task development studies. No hidden shift, promotion or confirmation is authorized.

## What the robot is optimizing

The unqualified optical reviewer made two false seat calls in the earlier [opportunity study](reports/revision-v221b-20261215/README.md). No approved independent optical challenge has closed that issue. The optimizable endpoint is **confirmed gripper opening followed by clear withdrawal**. Opening requires a request and a measured jaw response. Withdrawal includes settlement and the measured final tip and gap conditions of the frozen [event reducer](training/revision_v22/events.py).

The model receives no seat label. It can still place a tab correctly because P1 is a learned placement policy and the familiar fixtures have demonstrable release contrast. A perched tab can also have clear withdrawal. Report every independently measured miss. The reviewer sees only the approved anonymous RGB pairs after execution. The separate physical inspector can report results only after the frozen sensor-side verdict. Qualification of the reviewer, a new handoff, a family or a revised model cannot follow from this experiment.

## Training once on the old task

| Population | Use | Information withheld |
|---|---|---|
| 56 independent old B assignments on four parents | Learn placement response under P1 | Grasp arguments, preparation and hidden setup |
| 42 historical free A pickups on three parents | Establish a dictionary of hand codes after the reader freezes | Fixture response and scores |
| 28 new free A pickups on four parents | Learn the conditional pickup and transport forecast | Task belief, fixture and placement gradients |
| 42 routing starts on three parents | Learn progress, supported option choices, transition and direct rivals | Stage number as input and unexecuted outcome labels |
| 12 routing calibration starts on two parents | Fix empirical skill entry floors, including cold entry | Fit updates and test examples |
| 16 old B validation starts on two parents | Report opening and withdrawal prediction after freezing | All weight, threshold and model selection |

The fresh groups comprise 154 assigned starts. The historical archive is separate. [The compatibility inventory](reports/revision-v225-20261215/INVENTORY.md) documents the excluded BC05 placement data and all prior assessments. The expanded camera-visible reset support allows translations up to 5 mm and 6 mm in the table plane, and yaw magnitude up to 5.9°. Signed parent and RGB duplicate checks apply across studies. Setup jitter is absent from the inference request. No skill is retrained.

### Downstream response and upstream prediction

1. The original three-member P1 policy produces the actual placement commands. From hand-only wrist RGB, finger history and 16 frozen DINOv2 tokens, the reader produces four continuous coordinates. The separate fixture encoder receives the 3:2 rectification, a 192 × 128 CoordConv input and 24 × 16 DINOv2 tokens. Its four slots interact with the hand through the existing cross-attention and bilinear scorer. A 64-D auxiliary prediction estimates the mean P1 actor features during the placement. Only observed invocations have that target.
2. Fit the opening and conditional withdrawal logits. A single-class factor falls back to a smoothed fit-only constant. The third output is excluded from the loss and the decision. Refit with each visual path removed separately. This estimates what the paired inputs contribute.
3. Freeze the downstream weights and export only the hand reader and its hand-only normalization. Apply it to the original archived free arrivals. Use the largest supported count from 4, 3, 2 real medoids with at least two distinct parents per cell. Freeze the dictionary. No coordinate is treated as a true pose.
4. Use the disjoint new A parents to fit the restricted prior and scene residual. Predict observed cell likelihood with four-way cross-fitting of the prior. Estimate per-action transport from every assigned pickup. Use the [two-timescale forecast](REVISEWAM_2_2_4_PROTOCOL.md) as a fixed source of predicted features. It has no motor path. At a real lift, re-estimate the arrival distribution using the observed hand and the CARRY-entry forecast. Never time-shift this observation back to pickup.
5. Fit the 64-D recurrent task belief and option model on separate old-route experience. Use measured progress predicates and matched successor targets, cold and truncated prefixes, and ordinary histories. Read current RGB, recent joints and the previous applied command. Executed actions supervise the proposal, observed continuation and outcome heads. Cold training histories were extracted from continuous practice. The physical memory-reset comparison is separately charged.

For grasp argument $u$, let $s_u$ be the measured transport forecast, $p_{uj}$ the predicted probability of arrival cell $j$, and $q_j(v)$ the estimated joint probability of opening and clear withdrawal given the paired hand code and observed fixture $v$. The pre-pickup score is

$$
J(u) = s_u \sum_j p_{uj}\, q_j(v).
$$

The learned skill probability is common to all seven grasps. It does not alter their order. Only the forecast of the public intent changes inside the restricted A path. The camera-derived fixture context enters the decision through $q$. No predicted terminal observation from a sibling is visible. Values for later options use the learned branch probabilities, support and continuation outcomes.

## Who controls motion

The [controller](training/revision_v225/inference.py) runs in a separate process. On the first frame and subsequent fresh exposures it updates belief, evaluates skill support and ranks the eligible actions. It carries actor memory forward on intervening ticks. A continuation cannot change the selected offset, height or station target. A new invocation requires a fresh exposure. Physical handoffs and the original amplitude, repetition and timeout limits can veto an action. They cannot emit a movement. A completed final decoder ends active motion. There is no regrasp, teleoperation or ordered next-skill table in the live controller.

The [wire](training/revision_v225/port.py) accepts the camera and measured sensor history. First the worker returns the decision and exact goal. The trusted host writes a hash-chained, synchronized record and echoes its digest. Only then can the worker advance the selected decoder. Its raw proposal is bounded, journaled, applied and checked against a separate simulator readback. The next invocation requires the preceding acknowledgement. All original native frames, proposed commands, actual targets and observations are replayable. The external score has a separate path outside the controller.

The [live comparison](training/revision_v225/live.py) uses four new parent setups on both familiar fixtures, eight independently executed methods apiece. Each sees a new observation. Methods are the three-seed world model, direct RGB model, same-action retrieval, training-best fixed choice, exchanged hold predictions, an endpoint substitution, centered grasp and cold-memory WAM. The endpoint substitution retains auxiliary features and is a sensitivity analysis. Cold trials clear all task and actor memory at completed nonterminal handoffs. Each new invocation sees only current observations and the public goal. The physical attempt budget cannot reset. Report sensor vetoes and how often multiple **skills** were simultaneously eligible. A well-chosen offset demonstrates a different capability from choosing between two viable skills.

## A separate on-task revision rehearsal

After locking the comparison, start a new signed stream on the familiar task with eight independent unassigned work attempts. Only the pickup identifier selected by the model, its forecast distribution $p$ and the cell read from the hand at actual arrival can write to the proposed memory. The reader remains immutable. There is no new fixture placement-label set and no use of the 64 measured comparison starts.

For each supported command, count observed arrivals in cells $n_j$. With $N=\sum_j n_j$, the correction on positive support is

$$
p'_j = \frac{4 p_j + n_j}{4 + N},
\qquad
p'=\operatorname{Tilt}\!\left(p,\log\!\left(1+\frac{n}{4p}\right)\right).
$$

Zero-probability cells remain unavailable. For each action, require three or more measured parents, positive average leave-one-parent-out Brier gain for all three seeds and improvement on a strict majority of those parents. Otherwise retain the old distribution exactly. This conservative count update can sharpen a command prior. It cannot discover missing hand evidence, interpolate new actions or distinguish a new failure cause.

Freeze the resulting anonymous count table. On eight more independent setups execute both the parent and the candidate with the same skill authority. Measure forecast error on the candidate's own executed grasp using both predictions committed before motion. Separately report changed actions and clear withdrawals won and lost across the matched executions. No external grades are collected for this stream. It is an engineering test of one FORECAST repair. Autonomous choice among competing repairs, historical rereading under a newly discovered representation, independent SELECT and VERIFY, retention under blind shifts and Phase E remain separate requirements.
