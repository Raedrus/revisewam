# ReviseWAM 2.2 · Official architecture design

**Learning what to predict, choosing which skill to run, and revising the model from experience**

15 December 2026 · Implementation specification · Franka Panda simulation · Parent [`b8be5a0`](https://github.com/Raedrus/revisewam/commit/b8be5a08782a63855e8f1c54534f9f025278a3bb)

**Decision.** ReviseWAM owns the next skill, its arguments, the decision to continue or switch, and the learned motor command sent to the robot. A single observation history supports all those choices. Between attempts, the system can reinterpret old observations, change a bounded part of its predictive model, or keep the deployed version. The experiment runner supplies a task and a budget. It has no next-skill field.

**Status.** This document governs new 2.2 implementation. It confers no execution authority. The last verified 2.1 state is M1 passed, M2 partial, live planning and autonomous revision unqualified. No 2.2 model has been trained or run. Phase E remains sealed. Historical designs, actors, reports, and consumed assignments retain their original meanings.

[Scientific claim](#claim) · [Evidence](#evidence) · [Information boundary](#boundary) · [Live control](#live) · [Learning](#learning) · [Qualification](#qualification) · [Revision theory](#theory) · [Autonomy](#autonomy) · [Experiments](#experiments) · [Implementation](#build) · [Review decisions](#review) · [Checks](#checks)

<a id="claim"></a>

## 1. The experiment that defines ReviseWAM

Imagine the robot facing a new rack. Two familiar grasps both transport the tab successfully. One leaves the fingers in the way of a guide. A stronger placement scorer might solve this from what the old model already represents. Alternatively, the robot might need to notice a distinction in the hand that it never had reason to predict.

The robot must tell those explanations apart. It learns from independently prepared placements, freezes a new way to read the hand, and applies it to wrist images and finger readings recorded **before the rack was introduced**. For each candidate action it predicts which hold it will produce. It tests whether the added distinction is predictable at reset, only after lift, or too late to change a useful choice. It must also recognize execution faults and cases in which changing nothing is best.

The proposed contribution is a controlled way to discover a prediction target after collecting experience, test how early the target can improve a real decision, and let the system verify a repair against alternatives. The strongest evidence is an executed change of action that succeeds on fresh starts and preserves earlier wins. A better embedding or an attractive video alone cannot establish this.

| Question, retaining the 2.1 numbering | Required evidence | What defeats the claim |
|---|---|---|
| **RQ1 · What should the model learn to predict?** | A new downstream distinction adds information beyond strong old-code and fixture refits. Reinterpreting sealed rack-free pickups improves early actions with zero new upstream fit trials after discovery. | A wider old-code model, delayed access, command lookup or shuffled correspondence explains the result. A lift-only effect supports a narrower claim. |
| **RQ2 · Why model action consequences?** | Under identical options and learned motor weights, predicting interventions improves both grasp choice and live skill routing. Each has its own comparison. | Direct recognition, retrieval or endpoint prediction matches the result, or the gate determines every choice. |
| **RQ3 · Can the robot decide what to revise?** | Blind to the cause, it selects KEEP or a scoped change, verifies the candidate independently and preserves protected behavior. Measure diagnosis and repair utility separately. | A person chooses the fix, an alarm dictates the fork, an external grade influences a choice, or fresh alternatives explain the gain. |

**Scope.** The supplied option vocabulary is GRASP, CARRY and PLACE. Their policies learn motor behavior. ReviseWAM learns when to use each and what it will cause. Discovery of new skill names or an unlimited motor repertoire falls outside this release. The benchmark is first-attempt assembly in simulation. Real-robot performance is untested.

### Two operating timescales

```text
Within an attempt
  workspace and wrist RGB + encoder history + previous accepted target + public goal
                        ↓
  shared sensor features → persistent task belief → supported options and arguments
                        ↓                                ↓
        hand and fixture evidence ← imagined effects of each learned actor
                        ↓
           one comparison of predicted task outcomes
                        ↓
    lock chosen option and goal → selected learned decoder → generic actuator bounds
                        ↓
         target write and readback → next measured observation → same WAM

Between attempts
  sensor discrepancies → freeze parent → fit competing repairs in isolation
      → fresh SELECT → one fresh VERIFY → atomic commit or KEEP
  new placement practice B → frozen hand reader → old rack-free A → new forecast

Outside both loops
  independent physical evaluator → post-lock scientific audit only
```

One model means one versioned decision function and one owner of live actions. Separate learned heads make the predictions testable. A separate process can host a decoder or the camera encoder for isolation. It cannot choose a different action. The repair coordinator never drives the arm.

<a id="evidence"></a>

## 2. Starting evidence and what changes in 2.2

The [2.1 specification](REVISEWAM_2_1_ARCHITECTURE_DESIGN.md), [later training restriction](reports/revision-v21-20261214/TRAINING_BOUNDARY.md), [revision theory](REVISEWAM_2_2_REVISION_THEORY.md) and supplied expert report are inputs. This document resolves conflicts for 2.2. The strict sensor-only rule supersedes the historical [initial reviewer exception](REVISEWAM_2_1_FEEDBACK_AMENDMENT.md). No prior assessment becomes practice.

| Verified observation | Design consequence |
|---|---|
| [PLACE development](reports/revision-v21-20261214/PLACE.md) improved from 7/24 to 16/24 with P1. [Seven-intent qualification](reports/revision-v21-20261214/QUALIFICATION.md) produced 15/42 seats. | Carry forward the learned bounded continuous P1 ensemble. Its screen changed several weights. No claim that the jaw transform alone caused the gain. |
| The [ordered executor](training/revision_v21/executor.py#L84) loops over three stages. The [earlier choice driver](training/revision_v2/choice.py#L109) records a decision and executes the assigned intent. [Offline boundary recognition](reports/revision-v21-20261214/SKILLS.md) scored 115/168, shuffled successors 157/168 and nearest entry 168/168. No query supported two motor skills. | Replace the evaluation execution path. The old selector was a historical shadow model. These results do not identify architectural fragmentation as the cause. |
| The [108-start local intervention](reports/revision-v21-20261214/MOTION.md) found smaller one-tick response errors with action conditioning. PLACE had evidence for only one perturbation sign. | Re-test both directions with compatible policies and longer horizons. A one-tick prediction gain cannot establish a better decision. |
| [Recurrent replay](reports/revision-v21-20261214/RECURRENCE.md) recovered 5,103/5,103 PLACE commands within tolerance using original vision features and full-precision recurrent decoding. | Preserve independent actor memories, measured feedback and the numerical convention. Distinguish tolerance from bit equality. |
| In the [32-menu contrast](reports/revision-v21-20261214/CONTRAST.md), the centered action already attained all available wins. | Keep center visible. Demonstrate reachable, repeatable differences before estimating selection gains. |
| The [112-start closure](reports/revision-v21-closure-20261214/README.md) admitted 32/56 free and 34/56 supported starts. There were 24 unresolved free arrivals, 21 supported range stops and only one measured natural invalid arrival. No PLACE was executed. | Keep handoff coverage, invalid-entry risk, actor capability and seating as separate measurements. |
| The [repair comparison](reports/revision-v21-repair-20261214/README.md) found 40/56, 32/56 and 35/56 optically valid arrivals for the arrival-only, pre-opening and local corrections. The partial outline passed 30/43 cases at 20% simulated occlusion. | Neither repair was promoted. A clipped outline needs an independent reference on natural clips. Horizontal error alone cannot establish that pitch correction will work. |
| [Clean RGB review](reports/revision-v21-20261214/CLEAN_FEEDBACK.md) abstained on 57/64 fine-height cases. The [128/128 result](reports/revision-v21-20261214/INSPECTOR_RESULTS.md) belongs to a different study with inspector-supervised initialization. | Qualify a clean reviewer for the claimed operating region. Preserve the historical result outside the learning path. |

The [2,126-start accounting](reports/revision-v21-20261214/VERIFICATION.md) covers the original development run and its 360-start continuation. It includes captures and incomplete attempts. The later closure and repair studies have separate registers. Never aggregate these as task successes.


<a id="boundary"></a>

## 3. Information boundary and data ownership

### 3.1 One rule across the entire model lifecycle

**No simulator truth, privileged teacher, or descendant of either may influence training, feature selection, inference, support, thresholds, early stopping, routing, alarm generation, repair ranking, promotion or rollback.** This includes a neural network distilled from forbidden labels, even if it later reads only RGB. Reject a checkpoint with unresolved training provenance from the primary comparison. Refit the affected component from permitted sources or leave its claim closed.

| Consumer | Allowed | Excluded |
|---|---|---|
| Live belief and planner | Synchronized wrist and workspace RGB, measured joints and fingers, last applied target, causal sensor flags and validity, public calibration, robot kinematics, task goal, candidates and own invocation history | Trial identity, assigned stage, next option, hidden reset or shift, rack label, setup dimensions that vary secretly, true object state, depth or segmentation buffers, contact impulses, future images, terminal grade |
| Learned motor | Selected skill and its locked goal, own memory, allowed sensor crops, measured history and last applied target | Alternate plan, teacher command, stage script, time to finish, desired trajectory from simulator state |
| Handoff and hand reader | Calibrated sensor evidence at or before the decision. The grip reader receives hand-only imagery and fingers. | Hidden support, guide ID, true grip or contact. No fixture input to the hand code. |
| RGB reviewer | Separate anonymous before/settled RGB pairs from the declared review cameras | Joint state, action, clock, condition, true clearance, simulator label, episode path, prefilled success |
| Event reducer and revision service | Accepted action trace, measured responses, causal event records, qualified blind RGB calls, role-authorized practice or paired evaluation outputs | Inspector-trained outputs, review images as live policy inputs, fault identity, post-lock analysis, external scores |
| Scene and assignment service | Generates the public task and hidden controlled variation, handles physics, isolation and bookkeeping | No hidden fields or per-case instructions on the model wire. No filtering on eventual outcomes. |
| Independent audit | Physical poses, clearances, stability, velocities and diagnostics joined to locked decisions by opaque key | No channel back to learning or experiment selection. May invalidate a claim or rule out an explanation. |

Treat the three-second PLACE tracking observation as diagnostic only. Keep simulator-only validity checks in the environment log. A broken initialization is charged and reported under the registered missingness rule. No search for a favorable replacement. A simulator can generate images and actuate joints without making its internal state a training label.

Use allowlisted processes, typed tensors, read-only role stores, separate audit credentials and a one-way outcome sink. No simulator module, demonstration code, archive browser or audit imports in the deployed model worker. Hash the complete lineage of weights, preprocessing, initialization, training inputs, validation criteria and fitted transforms. A hash proves consistency with a reference on a trusted host. It does not prove that a signal was legitimate.

**Denial tests.** Remove, permute and poison all hidden metadata, scores, filenames, future exposures and sibling labels while preserving the permitted packet. Decisions, guards, emitted commands and authorized fit inputs must be identical. Poison the task-stage field at the runner boundary and require rejection. Audit cached tokens, normalization statistics, alternative camera crops and auxiliary targets. Test a forbidden reviewer checkpoint even when its output type matches the clean reviewer.

### 3.2 Packet and clock contract

Preserve the [parent scene](sim/revisewam_v2/scene.py), calibrated mounts, friction, solver, 90 × 24 × 12 mm keyed tab and fixed public right station. Public goal is $(x,y,\mathrm{yaw})=(0.340\,\mathrm m,0.115\,\mathrm m,0\,\mathrm{rad})$. Geometry variants must be visible, physically realizable and independently scorable. Use 120 Hz physics, 30 Hz control and nominal 10 Hz cameras, with synchronized boundary refreshes for every candidate. Distinguish simulated cadence from measured wall time.

| Type | Required contents |
|---|---|
| `Observation22` | Two native 960 × 1280 × 3 uint8 images, five causal nine-joint readings, previous nine-target float32 vector, validity and exposure age. Reset uses the actual rest target and five measured samples. Reuse only the latest completed exposure. |
| `Belief22` | 64-D persistent state, validated predicate probabilities, support data, current exposure identity for caching. Active actor state and attempt ledger are held separately. |
| `Option22` | Skill, start or continue, exact GRASP $(x_\mathrm{mm},z_\mathrm{mm})$ if applicable, public goal. Record budget and mask reasons separately. |
| `Decision22` | Packet, full model and menu digests, ordered candidates, eligibility and reasons, forecast components, scores, tie rule, selected index and arguments or terminal reason, and a pre-dispatch sequence number. |
| `Motor22` | Actor identity and invocation ID, exact input and goal, recurrent-state digest per member, raw command chunk and event logits, bounded proposal, veto or clamp, serialized actuator write and measured response. |
| `Outcome22` | Event eligibility, value, evidence time and reason, blinded review and first-attempt result. `Audit22` is a separate object available only to the external evaluator. |

Extend [`Observation21`](training/revision_v21/contracts.py) and [`Views21`](training/revision_v21/views.py). At a new invocation require a current exposure. Between exposures require unchanged image bytes, age at most two control ticks, shifted history and exact previous-target continuity. Missing live evidence fails closed. Offline loss masking never grants deployment permission. Absolute tick, episode duration, arbitrary reset padding and assignment order cannot predict task progress. Remaining physical authority constrains feasibility and the backup horizon.

### 3.3 One shared model with separate information paths

A shared global hidden state can accidentally carry the fixture into the pickup forecast. Prevent that structurally. The belief used for choosing an option can see the task. A restricted pickup history uses only pickup and hand views, encoders, prior applied actions and public transit goal. It has separate recurrent state or an explicitly masked replay from the beginning. Zeroing the current fixture vector after fusing earlier views is insufficient.

The same frozen visual weights serve both paths. Cache outputs by camera, exposure, crop, geometry, preprocessing version, precision and backbone digest. The pickup crop and hand crop require background and fixture-substitution tests. A visible physical interference is a distinct shift. Classify it separately from pure downstream novelty. Do not pass a latent task embedding, planner scores, gradients, shared optimizer statistics or a teacher trained on placement outcomes into A.

**The only transfer from new B into A is a sealed hand reader with its preprocessing.** A fresh B challenge may reject a candidate, but cannot supply a sample weight or gradient. Independently fit the routing belief on its own permitted data and freeze it during the retrospective comparison. Fuse its output with the restricted forecast only at decision time.


<a id="live"></a>

## 4. The WAM chooses and executes

### 4.1 Decision function

The only live entry point is `ReviseWAM22.step(observation, public_goal, prior_ack)`. Its output is a sealed decision and at most one bounded target, or no target. A predecessor can neither preassign the skill nor replace the chosen grasp. The controller owns a persistent belief, an attempt ledger and one active decoder invocation. All candidate simulations run on copies. They cannot mutate the state used to execute the winner.

1. At entry, every new exposure, a finish request or a changed safety condition, update the common belief and evaluate every legal option. On intervening ticks the same controller updates proprioception and may continue the active invocation if its decision remains valid. Recheck guards every tick. A finish or a new invocation forces a fresh synchronized view. No macro call is skipped at a decision boundary.
2. Offer GRASP with its arguments, CARRY, PLACE and continuation of the current option where applicable. A learned proposal head predicts option preference, grasp location/height and uncertainty. A learned capability head predicts support. Fixed constraints reject unsafe, unsupported, expired or exhausted requests. A mask may veto and explain. It cannot insert the next action.
3. With the same observation and remaining authority, imagine the consequences of every eligible option. Re-evaluate the continuation alongside fresh options. Select the largest positive supported task value, using the frozen ordering for an exact tie. The direct proposal is a competing baseline and can propose extra candidates only in the separately matched continuous study.
4. A model terminal prediction requires compatible sensor evidence for voluntary STOP. A known abort, failure, terminal completion or exhausted budget forces STOP with its reason. If no positive supported action exists, ABSTAIN. Neither emits a substitute command. An all-zero joint vector would itself be a command. STOP alone earns no seat.
5. Before invoking a real decoder, persist the full decision. Only the selected decoder may produce the live target. Record its output and generic bounds before writing to the actuator. Await the actual write receipt and next measurement before another command. Close the attempt on a veto, stale packet, disagreement or lost acknowledgement. Never call the runner-up on the same tick.

The controller must work from a tabletop start, a genuinely held tab away from the station, a measured station handoff, a paused carry, a backward slip, a released state and a missing or unsupported object. Do not tell it which entry it received. An interrupted running invocation can continue from its real saved state. An independent mid-task reset has no history from another trial. It needs a qualified cold-start actor. A no-longer-valid continuation cannot be revived by replaying old targets.

### 4.2 Grasp intent is an executable instruction

The primary finite panel uses the seven [historical intents](plans/revision-v21-closure.json) in a published canonical order, in mm,

$$
(-12,13),\ (0,13),\ (12,13),\ (12,17),\ (22,13),\ (32,13),\ (32,17).
$$

The legacy four-offset screen at 13 mm remains a separate regression panel. The continuous study uses $x\in[-12,32]$, $z\in[13,17]$, fixed anchors plus a registered shared set of proposed or low-discrepancy samples, nominally 16 total. Log every offered action and count every evaluation. Give all matched arms the same set, including the center, with the same pose estimate. Report unconstrained proposal quality separately. Never round an interior winner to an anchor.

The controller estimates a signed unit axis $d$ and center $p$ from the locked RGB observation. For selection $(x,z)$ it constructs the [GRASP goal](training/revision_v2/control_data.py#L7) once,

$$
g=\big[p_{xy}+10^{-3}x d,\ 10^{-3}z,\ \operatorname{atan2}(d_y,d_x),\ \operatorname{normalize}(x,z)\big].
$$

Height is absolute. The actor uses the actual goal position and yaw. The normalized pair provides redundant provenance. Use a canonical numeric representation and deterministic float32 conversion. Rebuild the expected goal independently and compare bytes. If the model chooses $(+12,17)$, the actor must receive the 12 mm displacement and 17 mm height from that same observation. No recapture, assigned row, new estimate, default height or second reset can intervene. Lock the goal through continuation.

### 4.3 Live state machine

```text
reset or admitted entry → initialize task belief and empty invocation ledger
for each new sensor acknowledgement
    verify history, exposure, previous target and invocation continuity
    update belief and sensor predicates using the observed prefix
    create a new decision or revalidate the active continuation
    persist the decision and the version of every model it used
    if STOP or ABSTAIN, end active motion
    on START or SWITCH, lock the goal and initialize only the selected decoder
    on CONTINUE, check the exact original goal and retain that decoder's memory
    decode once using the latest sensors, save proposal and event logits
    apply the common bounds, save veto or intended write
    if vetoed, end motion and charge the attempt
    write one target, log independent command readback, advance physics
    obtain the next joint readings and requested camera exposure
    if the actor requested finish, retire it and ask the WAM again
```

One invocation per skill in a first attempt. Switching abandons the prior invocation. No re-entry, retry or hidden recovery trajectory. After confirmed opening only the active PLACE withdrawal may continue. The completed withdrawal can be followed by the evaluator's fixed 45-tick hold of the last accepted target. This settlement period is distinct from a motor policy. Live completion requires the measured event chain in §6. The [order-independent invocation worker](training/revision_v21/invocation.py), [decision adapter](training/revision_v21/route_control.py) and [dispatcher](training/revision_v21/router.py) are starting interfaces. The legacy [screen worker](training/revision_v21/motor_worker.py) requires GRASP first and sequential stage increments. It is ineligible for this path.

### 4.4 Proof of control

Each target passes four independent checks. The action selected before motion must match the decoder input. Recomputing the learned decoder from ordered observations must reproduce its command and event. The guarded target must match the target actually written. Finally the next observation must acknowledge that target and contain the measured response.

Instrument the [joint-target writer](sim/scene.py#L118) in a versioned wrapper. Record the ordered joint mapping and target at the last available actuator command boundary, including any downstream transformation and the write/step sequence. Use a separate readback of the actuator target or independently instrument the final setter and successful write. Do not accept an echo of the planner buffer as verification. Log four physics substeps per control tick. A measured joint position may lag a correct target. It cannot establish what target was written. If the last write is unverifiable, report that limit and fail the applied-command claim.

Maintain a hash chain from packet to choice, goal, raw output, bounded target, actual write and next sample. Publish the pre-motion record before the actuator call, using a monotonic sequence and exclusive creation. Log every exception and no-op. Require exact model/intent/event and serialized write agreement. Use bitwise replay under identical execution conditions. For the independent batched numerical check use at most 100 µrad per arm joint and 20 µm per finger, with unchanged event classes. Keep original visual precision and disable TF32 locally for recurrent decoding. Shuffle episode order during verification, always replay forward within an episode. Reverse-time recurrence is invalid.


<a id="learning"></a>

## 5. Train the unified model

### 5.1 Sensor features, memory and learning targets

| Branch | 2.2 default | Supervision and test |
|---|---|---|
| Visual backbone | One pinned, frozen DINOv2 ViT-S/14 weight set. Reuse exact compatible token tensors. Preserve the 128² pickup, wide wrist, hand and legacy square nest crops for actor parity. | [Existing feature path](training/revision_v2/features.py) resizes square crops to 224², obtains 16 × 16 patches and pools to 4 × 4. Verify actor input parity before sharing a cache. |
| Fixture $V$ | Keep 384 × 256 rectified RGB. A two-stride CoordConv stem produces a 48 × 32 grid from 192 × 128. Fuse with 24 × 16 DINO tokens from 336 × 224. Four learned 32-D spatial slots and a 32-D pooled context. | [Native rectangular path](training/revision_v21/views.py). Use matched holds on different fixtures, swap, mask, small translation and lighting tests. Evaluate useful response on genuinely discordant pairs and stability on concordant pairs. |
| Hand $R$ | Wrist detail CNN, attended wrist patches and five-tick finger features feed the four-dimensional core. A separate trainable hand pathway may append four coordinates. | Respect the [hand packet](training/revision_v21/pools.py), including its derived 4 × 5 finger tensor. New branch may reread raw hand evidence. Keep old outputs identical. |
| Belief $b_t$ | Project four 384-D view summaries to 64, current hand detail to 48, measured history and previous command with validity, age, FK and causal flags to 48. A 160-input recurrent network carries 64 features through switches. | Masked possession, station proximity, confirmed release, clear withdrawal and stall. Auxiliary progress predicts remaining completion under a fixed reference policy. Regressions and interruptions can reduce progress. |
| Option description | Candidate skill, normalized intent where present, public goal, resume bit and remaining resource fraction. | [2.1 belief interface](training/revision_v21/belief.py). Evaluate all candidates against the same belief. Neither a prescribed action nor elapsed episode fraction enters perception. |

The 11 mm nominal guide displacement spans 3.3 cells on a 48-wide feature map covering 160 mm. That is a sampling calculation. Only interventions can demonstrate learned fixture reasoning. The two DINO input sizes need separate batching or verified equivalent preprocessing. A single shared weight set does not imply one forward pass.

**Relational placement head.** Retain the [2.1 slot and interaction network](training/world_model/models_v21.py#L70). The hand code queries four fixture slots by four-head cross-attention. Fuse the code, pooled fixture, attended slots, their scaled elementwise hand–fixture interaction and a 64-D predicted PLACE summary. At the core width these supply 164 inputs to a 128→64→3 readout. Normalize branches separately. Keep the original head intact at expansion and add the conditional residual in §7.2. Compare concatenation, bilinear and full attention at equal capacity. Assess wrist RGB, fingers, fixture and their interactions with matched sensor substitutions. A large response to any swap can be a defect if the true outcome is unchanged.

Train the progress head with actual interrupted and mixed-entry sensor trajectories. Use assigned rollouts of the frozen reference continuation with qualified final labels, masks for missing outcomes, and matched observed advances, stalls and regressions. Keep the current prefix causal. An optional rewind augmentation may train a representation contrast. Reversed frames never become action-transition labels. Compare against clock-only, direct classification, nearest entry and a progress-free model.

### 5.2 Learned policies inside the WAM

Use [`SkillActor`](training/revision_v2/actors.py) for GRASP and CARRY and three [P1 members](training/revision_v21/actors.py) for PLACE, subject to source verification. A supplied motion routine can produce demonstrations using permitted observations in a dedicated fit environment. It is absent at deployment. Audit the inputs to every demonstration and correction, including goal localization. Exclude oracle actions even when copied to an ordinary tensor. Keep demonstration action targets separate from live routing labels.

| Skill | Inputs and learned behavior | Explicit engineering retained |
|---|---|---|
| GRASP | Pickup and wide wrist images, measured motion and exact chosen pose. Learn approach, light slide, clamp, lift and termination. | RGB localization, conversion of offset and height, bounded kinematic decoding. No scripted slide length or timed clamp in live control. |
| CARRY | Wide and narrow wrist evidence, measured hand history and public station. Learn transport, compensation and finish. | Baseline endpoint calibration is a learned regression on wrist measurements. Freeze its exact version. A new pitch interface requires a separate policy study. |
| PLACE | Nest and hand images, current robot state and public goal. Learn descent, release decision, continued opening and withdrawal. | P1 per-finger output in metres is $0.002+0.038\,\sigma(6(z-0.5625))$. No latch or forced release. The additional opening input is zero in P1. |

Each member maintains its own 40-D GRU. Decode an eight-row chunk of seven arm increments and one per-finger target with three event logits per row. The kinematic basis maps learned pose coefficients through the damped inverse Jacobian and retains a redundant-joint residual. Average the P1 decoded commands and logits in fixed member order, never their hidden states. Apply only row one, then observe again. Keep the [same bounds](training/revision_v2/actuator.py) in imagined and real execution, including ±0.09 rad arm step, physical joint limits, 0–40 mm per finger and the registered consecutive severe-clamp veto. Abort outranks finish in a tie. Cap issued ticks at 480/260/370 by skill.

For a required refit, train from sensor-only demonstrations and separately allocated learner-state corrections. Include failed prefixes and post-opening withdrawal. Use masked chunk regression on arm and bounded jaw, categorical continue/finish/abort loss and measured sensor response controls. Normalize within trajectories so a long descent cannot swamp withdrawal. Keep action-only demonstration cloning, categorical jaw, measured opening bit and hard override as labeled controls. The override cannot enter the primary arm. Never insert a new belief vector into an old decoder and call the policy frozen. If a future decoder conditions on the common belief, use detached inputs and requalify it.

### 5.3 Dynamics must influence a decision

Train an actor-conditioned short transition for each skill. Given measured or imagined state $z$, candidate context and bounded nine-target $u$, predict nine joint changes, 24 exposure-feature changes and three exit logits for continuation, valid completion and failure. Compute FK, gap and velocity from predicted joints. Advance the **actual actor GRU** on each predicted observation. Keep actor weights frozen. Preserve derivatives through differentiable inputs where used. Retain measured exposure age, planned refresh rules and separate member memories. Do not regress the recurrent state as a substitute for calling the actor.

Follow [`effects.py`](training/revision_v21/effects.py) and [`rollout.py`](training/revision_v21/rollout.py). Train on recorded accepted commands and compare with free decoding at horizons 1, 2, 3, 6 and 9 ticks. Use scaled Huber joint/visual losses, exit and event cross-entropy, decoded-command agreement and recurrent consistency on observed successors. At the first command disagreement the pre-action target is still factual. The next observed state cannot supervise a different action. Censor recurrence after any command, event or exposure mismatch. Never cross an invocation boundary silently.

For longer intervals learn a macro transition from the causal prefix, proposed option and imagined response. Predict the next decision state, duration, termination branch, entry support and conditional hand distribution. Verify predicted, observable windows around slide, lift, transport deceleration and release. An actual future contact tick can index an offline diagnostic only. Compare the same macro network with the short response removed, action masked, effect shuffled, or replaced by an endpoint-only forecast.

Preserve the [2.1 event bridge](training/revision_v21/bridge.py). Predict two distributions over window locations per invocation, including a no-window outcome. Merge overlapping predicted windows and clip to the remaining budget. Outside them, decode six knots of 56-D actor inputs, interpolate over the predicted duration and advance each frozen GRU with those inputs. Predict the endpoint joint history, previous target, feature state and validity for the next explicit window. Compare with direct hidden-state regression. Never load the recorded endpoint or future duration into a live jump. Simulated jumps occur only inside imagination. The live arm must receive every command from its actual decoder.

The primary objective is a masked sum of transition, event and consequence losses on observed branches. Use per-parent and per-skill normalization. Seal scales and coefficients on fit data before validation. Optional inverse dynamics predicts the applied action from two actual observations during training only. Optional tail weighting uses past sensor-prediction residuals on fit groups. Ablate them separately. No contact state or hidden failure labels enter either loss.


### 5.4 Fit a choice rule, then test what drives it

A goal encoder maps the public desired outcome and observed fixture to a 64-D intent. The direct head uses $(b_t, m_t,b_t\odot m_t,V)$ with $m_t$ the encoded goal minus current belief. A training-only inverse head may substitute a measured successor difference. Never supply the next state or a successful future image at inference. Predict option preference and a bounded distribution over the continuous grasp arguments. Preserve multiple modes with candidate scoring. Averaging two successful offsets can produce an unsuccessful middle grasp.

Use separate `route_fit` trajectories from the old task, including mixed entries, interruptions and assigned safe alternatives on sibling starts. Train entry support from observed validity, the transition from actual successors, and the continuation value from observed sensor completions under a registered continuation policy. Fit the direct ranker from the same evidence. Use masked binary losses for each executed alternative and a pairwise term only where matched outcomes differ. Do not label an untried option a failure, train on a prescribed stage number, or use hindsight-best assessment choices as targets. Report coverage of each action and alternative at each entry. If only one option has data, its comparison remains unidentified.

For a supported action, model mutually exclusive failure, integrated placement and continuation branches with probabilities summing to one. For remaining decision budget $n$,

$$
U_n(b,a)=P_{\rm place}\,\hat Q_{\rm remaining}
          + P_{\rm cont}\,\mathbb E[V_{n-1}(b')]
          -\lambda_u\,u(b,a)-\lambda_c\,c(b,a).
$$

Failure pays zero. $V_n$ is the maximum nonnegative supported continuation with zero at exhaustion. Use finite expansion to the registered horizon and a separately calibrated continuation head at a truncated, nonterminal leaf. Marginalize only legal remaining actions. The [original backup](training/revision_v21/planner.py) is the reference. A predicted handoff followed by placement can be integrated once using §7. Never multiply transport, withdrawal or opening twice. Default both penalties to zero for the matched success test. Report uncertainty even when unpenalized. Estimate optional penalties independently and hold them fixed across the mechanism contrast.

Fit calibrated support by option on disjoint parents as in [`capability.py`](training/revision_v21/capability.py). For valid entries use the within-parent maximum nonconformity $1-\hat p_{\rm valid}+\lambda\hat u$. Fix the quantile rule and require finite support. Check invalid admissions separately. Coverage on exchangeable valid groups cannot bound unsafe entries under a new shift. A distance-aware head may be compared with a simple calibrated head. A gate disagreement gets its own analysis. It cannot earn planning credit.

**Require a causal decision test.** On identical prefixes, swap the two imagined futures while preserving goals, option identity, support and direct logits. The value-based winner should change on designed decisive cases. Then execute matched, admissible alternatives on fresh starts and test whether changing the imagined consequence predicts the observed direction. Compare model routing against the direct head with equal sensor access. A scalar progress threshold must never dispatch the next decoder.

**Example of a real choice.** Suppose the active CARRY actor has not requested finish. Both continued transport and a fresh PLACE invocation pass the independent entry tests. If the predicted probability of reaching a better handoff is 0.90 and its subsequent completion value is 0.80, that continuation scores 0.72. If the current placement value is 0.54, the WAM continues CARRY with its own memory. At a later exposure the same comparison may favor immediate PLACE. The WAM then seals that switch, retires CARRY and calls P1 on the measured handoff. These illustrative numbers are never threshold constants. The runner cannot implement this choice by waiting until the CARRY actor finishes.

<a id="qualification"></a>

## 6. Close the execution and feedback gaps

### 6.1 A common event reducer that accepts arbitrary entry

The [2.1 event reducer](training/revision_v21/events.py#L67) assumes nondecreasing stage IDs and a required lift/carry chain. A fresh PLACE entry would be misclassified. Replace this with an invocation ledger. Record the observed initial predicates and a prefix eligibility mask from the same sensor tests used for every option. Record actions by actual invocation. A missing prior action at a cold entry is **outside the assigned suffix**. A skipped required action on an ordinary start cannot be retroactively waived.

| Event | Evidence and rule |
|---|---|
| $L,C,A$ | Lift evidence, actual carry dispatch, then eligible station handoff. Distinguish measured physical validity, instrument admission and policy permission. For a later entry record evidence for the prerequisites, never invent earlier successes. |
| $D,O$ | An accepted PLACE request crosses 45 mm total opening from measured closure. Confirm only on a subsequent measured gap ≥45 mm. Withheld opening, an unknown response and a known abort remain distinguishable. |
| $H,W$ | Record every dip after confirmation. $H$ measures sustained opening. $W$ requires unassisted withdrawal and 45 settlement ticks with the last accepted target held, final FK tip height ≥90 mm and gap ≥45 mm. A dip followed by recovery affects $H$ separately. |
| $S$ | Seat, miss or unknown from qualified independent settled RGB, eligible for seat supervision only after $O=W=1$. Preserve the raw visual call even after an actuator failure. |
| $Y$ | Complete required sensor chain and seat give one. Known failure, unsupported refusal, abstention, budget exhaustion or assistance give zero task credit. Unknown evidence stays unknown for supervision. Never train a missing pose as a drop. |

Report whole-task success on initial tabletop assignments separately from conditional suffix completion, recognition of a terminal state and recovery after interruption. A terminal-entry STOP is never an extra successful seating attempt. Charge every assigned start, including unknowns, crashes and interrupted starts. Report known rates, coverage, confirmed wins per assignment and adverse bounds. For external scoring use the [independent terminal check](training/fixture_seat_evaluation/terminal.py) only after locks. Its keyed eight-vertex geometry, clearances, orientation, stability and gripper checks must be validated for any new fixture. A video of a perch and a claimed success require reconciliation against the exact episode receipt.

### 6.2 Independent RGB feedback

Keep the clean [blind-label surface check](reports/revision-v21-20261214/CLEAN_FEEDBACK.md) frozen as the first candidate. No legacy inspector-supervised model or its descendants may supply labels, confidence, teacher outputs or tie breaks. Historical comparison numbers remain available. If a replacement is required, isolate new practice, calibration and challenge. Train only on blind judgments from anonymized RGB or independently validated optical evidence from permitted cameras. Agreement between two optical methods with shared pixels may reflect a common error. Document their dependencies.

Match gripper pose while varying seat/perch cues, compare occupied and empty racks, rotation, occlusion, edge escapes, lighting and near-boundary ambiguity. Test isolated scenes and actual eligible withdrawals separately. Require at least 16 independent challenge parents per deployment family, both reference classes with ≥3 known examples each, ≥80% jointly known, ≥90% agreement on accepted cases and zero observed false seats. Require live evidence of both clear seats and clear geometric misses. Report fine-height coverage separately. If the proposed task depends on a region the clean reviewer cannot resolve, block seating-based revision there. A new instrument must qualify on fresh data. No automatic borrowing from easier geometry.

The reviewer runs only after settlement. It sees RGB alone. A separate reducer combines its call with measured events. A qualified reference may be assembled beforehand by blinded visual review. No person may supply a live decision, pick a repair, or resolve an ambiguous trial during autonomous operation.


### 6.3 Handoff and pitch are separate interventions

**Handoff.** Compare frozen H2 with a candidate combining a clipped wrist silhouette, measured fingers, FK and workspace contour consistency. Fit a distribution of plausible tab centers and axes, retaining ambiguity. Workspace containment alone does not identify depth or the hidden end. Validate on natural occlusions using a withheld, calibrated optical view or independent visible references with known uncertainty. A view reserved for reference cannot be fused into the candidate. If absolute position is unresolved, abstain. No extra scripted inspection motion.

Use a disjoint calibration set by visibility condition. Given a measured horizontal distance $d$ and conservative calibrated error radius $r$, require $d+r\le10$ mm plus possession, visibility, feasible orientation and actuator support. Never feed a setup tag into this test. An intervention panel may command off-center destinations of 11–15 mm on 16 separately charged starts per family. The instrument still tests against the nominal station, with no displacement label. Validate actual invalidity optically. These are induced challenges. A displaced command alone neither establishes invalidity nor supplies a natural failure.

**CARRY.** First isolate the remaining horizontal error and estimate repeatable tilt using multi-view optical evidence on newly allocated practice. Do not use the post-lock physical angle as a training target or setpoint. Leveling remains a hypothesis. Existing [`SkillActor.decode`](training/revision_v2/actors.py#L79) embeds a horizontal endpoint and a fixed orientation convention. Wiring a pitch scalar directly into that checkpoint cannot establish that a learned policy executes it.

Test an explicit new decoder version conditioned on independently measured lift features, visibility, estimated hand-relative axis and joints. Compare unchanged, constant, learned X-only and learned X-plus-pitch arms. Predict a **total** displacement and angle relative to the declared reference. Candidate proposal bounds are $10\tanh(g_x/10)$ mm and $8\tanh(g_\theta/8)$ degrees. The existing 12 mm total adjustment guard and all joint and tracking limits remain. These are component bounds. Require separate joint feasibility, entry support and refusal out of support. Adding the old correction afterward would violate the total bound.

On eligible training starts, randomize small feasible goal perturbations in a separately versioned skill-training interface. Fit a local response from observed commands to subsequent optical pose and slip. Use paired sensor-only demonstrations or competent executed responses for conditional imitation and residual-goal fitting. Hold out parents to check direction, action sensitivity, clipping and final approach alignment. Use no future state at deployment. Require actual command and pose response to pitch at fixed X, before treating pitch as an action. If unobservable or unsupported, keep the baseline. A new CARRY changes the hand distribution and invalidates dependent forecasters, support and dynamics. Requalify before collecting the primary A archive. Keep GRASP, P1 and reviewer fixed in this comparison.

**Qualification order.** Fit one change at a time. On fresh groups compare a 2 × 2 crossing of baseline versus candidate handoff and baseline versus candidate CARRY. Keep the old arrival-only and pre-opening corrections as distinct controls. The initial 4 parents × 2 conditions × 2 racks × 7 commands give 112 starts **per arm**, including 56 per pickup family. A 48/56 admission count is an engineering target. It cannot replace these independent requirements.

- Follow the [handoff criteria](plans/revision-v21-handoff.json) per family. Require ≥8 measured references, ≥4 groups and ≥2 naturally invalid exits, ≥75% valid coverage, median center error ≤3 mm, ≥90% blackout rejection, and no accepted known-invalid or unresolved poses. Also report every cropped, obstructed and premature test. Two negatives are a minimal screen only. Insufficient natural negatives leave that claim open.
- For a separate joint motor assessment keep the inherited [acquisition floors](plans/revision-v2-acquisition.json) and [individual controls](plans/revision-v2-policy-controls.json) on the corresponding seven-intent cohort. Include ≥6 independent draws, ≥80% lift, ≥75% arrivals per lift, ≥20 placements, ≥24% confirmed visual seats per assigned start, ≥85% visual coverage, ≤20% aborts and no assistance. Rebind the individual skill, retention and responsiveness criteria in a new manifest. Report each condition and rack. A conditional handoff rate has a different denominator from admissions per lift.
- Require clean reviewer qualification, preservation of earlier successes, ordinary-start motor evidence, and independent challenged entries. A passing family qualifies only that family. A failed or inconclusive gate cannot be rescued by pooling families or repeating the same panel.


<a id="theory"></a>

## 7. Revision theory and learning algorithm

### 7.1 What a change means

At a legal decision time $t$, condition on the same available sensor history and candidate $a$. First analyze a fixed continuation through an eligible placement entry. Use the recursive backup in §5.4 for arbitrary routing. Suppress $t$ in the notation.

| Factor | Meaning | How it can change |
|---|---|---|
| $s_a$ | Probability of reaching eligible placement under that continuation, from the current prefix. Includes remaining transport and entry risks once. | Transition model, capability or an explicitly different motor policy. |
| $p_{aj}$ | Distribution over coarse arrival holds $j$ given entry. | A fixed-representation forecast repair changes the likelihood of existing holds. |
| $r_{ajk}$ | Conditional distribution over distinctions $k$ inside hold $j$. | A newly discovered hand representation and its forecast can split a previously undifferentiated hold. |
| $q_{ajk}$ | Placement success conditional on the hold, visible fixture and frozen predicted placement summary. | Score or fixture repair can change the consequences assigned to a hold. |

$$
Q_t(a)=s_a\sum_j p_{aj}\sum_k r_{ajk}q_{ajk},\qquad
q=P(O\mid h,V,f_P)\,P(W\mid O,h,V,f_P)\,P(S\mid O,W,h,V,f_P).
$$

This is the joint probability of the registered sensor proxy under the modeled continuation. Quality against physical outcomes is assessed externally. Do not assume independent factors. The later probabilities are conditional. With no extension, use a single $k$ and the old scorer. Forecast distributions are conditional on eligible entry. A complete failure before entry contributes zero without renormalizing the task rate among survivors.

The architecture has three kinds of revision. **Representation** learns a distinction. **Forecast** predicts how often a proposed action produces it. **Consequence or execution** changes the assessment of an existing hold, its reachability or the actor itself. They require different data, comparisons and permissions. No fixed escalation order identifies the cause.

### 7.2 Discover what to read on B

1. Qualify policy versions, handoff, reviewer and a reusable task belief. Collect old independent prepared placements B and raw rack-free pickups A under those versions. Fit the old task and seal it with its archive **before revealing the new downstream constraint**.
2. In new B, begin with measured held tabs. Conceal all preparatory pickup histories, commands, stops and IDs. Charge every preparation including failures. Check that the new geometry did not also change earlier pickup dynamics in a separate non-fit diagnostic. Treat interference as a mixed shift.
3. Compare a strong nonlinear readout on $c_0=R_0(h)$ and a fixture refit with a nested reader using additional hand evidence. For $d\in\{O,W,S\}$, initialize a zero-contribution logit residual on the fixed old function,

$$
\ell^+_d=\ell_d^0(c_0,V,f_P)+a_d(c_0,V,f_P)^\top e(h),\qquad e=R_+(h)\in\mathbb R^4.
$$

The new reader has its own pathway. Use a nonconstant initialization for $e$ and zero the final coefficient layer. Check gradients once the head moves. Keep the old four coordinates and all core preprocessing fixed. Fit masked binary cross-entropy, with a matched response contrast for independently supported same-hold/different-fixture pairs. Use a log joint probability or actual probability difference for preferences. Never sum separate success logits. An unsupported factor stays unqualified.

4. Use grouped out-of-fold redundancy diagnostics, a same-width transformation of old code, fixture-only repair and shuffled extra evidence. Require held-out B evidence in the relevant factor and a proper joint comparison,

$$
D_B=\mathbb E_{\mathrm{parent}}\left[(Y-\hat q_{\rm restricted})^2-(Y-\hat q_{\rm extended})^2\right].
$$

Keep signed differences, coverage and full denominators. A large held-out kernel-ridge $R^2$ for predicting $e$ from $c_0$ indicates possible redundancy. It neither proves redundancy nor implies zero variation in consequences. A low $R^2$ can be noise. A conditional distinction need not be geometrically orthogonal to the old coordinates.

### 7.3 Read A again and learn the distribution

Use [discovery](training/revision_v21/discovery.py), [lineage controls](training/revision_v21/pools.py), [immutable reader export](training/revision_v21/relabel.py) and [forecast permissions](training/revision_v21/forecast.py) as the parent contracts. Export only $R_0,R_+$ and required hand preprocessing. Re-read eligible raw arrival observations once per immutable reader. Persist old and new codes with source digests and eligibility. Require exact equality of the original four coordinates. Lift targets are separately masked and require domain compatibility. An unusable lift image does not erase a valid arrival.

**Finite first implementation.** Keep the continuous 4-D and 8-D codes. For integration use a deterministic fit-only dictionary of actual old-code medoids on A, with conditional extension medoids inside each coarse cell. Freeze coarse indices at the old seal. Use whole-parent cross-fitting and stable assignment on a disjoint dictionary subset. Start with four coarse cells and at most two subcells per cell if supported, fixed before challenge. Preserve a single subcell when independent training coverage is inadequate. Register minimum effective counts, distances and a deterministic tie rule before fitting. Require support for actual paired codes at use. Avoid inventing implausible cross-products of independent codebooks.

Evaluate the sealed placement model on the same paired representatives in both forecast arms. Audit the approximation against continuous point prediction, continuous measured-hand scoring and direct empirical mixtures. If discretization itself creates apparent aliasing, reject the attribution to the original representation. The true deployed parent is always an extra comparator. A refitted finite approximation must earn its own performance.

Let $U_t$ be the old permitted predictions, intent and public goal. $X_t$ is the additional legal pickup history available at $t$. Fit a restricted conditional prior $r^-_{ajk}$ from $(j,U_t,a)$ using reinterpreted A-fit records. It can exploit command-specific means. No historical marginal of the new representation was known before rereading. Learn a residual that can use $X_t$,

$$
r^+_{ajk}=
\frac{r^-_{ajk}\exp f_\theta(k,j,X_t,U_t,a)}
     {\sum_l r^-_{ajl}\exp f_\theta(l,j,X_t,U_t,a)}.
$$

Apply the same update to $p$ for a fixed-code FORECAST repair, with its own authorized archive. The main RQ1 comparison holds $p,s,q$ fixed. Train only against executed future hold categories. Initialize $f=0$, use stable log-softmax on the common supported set, and freeze the cross-fitted prior. A training row supplies its observed $j,k$. Inference integrates over predicted $j,k$. The true arrival is never a reset input.

Use masked negative log likelihood for the new category, an optional continuous residual regression and separate survival losses for observed transitions. A challenge compares conditional log loss and calibration within commands and across matched intents, with continuous normalized error from [`access.py`](training/revision_v21/access.py). A better fit to A must generalize to independent parents. Prediction disagreement alone is insufficient. Keep the [2.1 point forecaster](training/revision_v21/forecast.py) as a first-class competitor. Prefer it if the distribution adds no decision value.

A residual memory, if enabled, stores errors against a frozen prior from earlier disjoint sessions, keyed by pickup-only visual evidence, action and public goal. Exclude future entries, the query, siblings and repeated sources. Fit any mixer on a third block. Empty support returns the prior. Fresh upstream practice after the shift is permitted only in a separately charged adaptation arm. RQ1 admits none.


### 7.4 What can change the winner?

For one distribution on a fixed finite support, write $P^+=P^-\exp(f)/Z$ and let $q$ be the corresponding conditional payoffs. The variational identity

$$
D_{\rm KL}(P\Vert P^-)-\mathbb E_P f
= D_{\rm KL}(P\Vert P^+)-\log Z
$$

makes $P^+$ the unique minimizer on the supported simplex. A specified moment-constrained projection requires feasible moments and appropriate multipliers. Fitting a neural residual by likelihood does not establish that extra property.

For fixed $s,q$, write $\bar q=\mathbb E_{P^-}q$ and $P_\gamma\propto P^-\exp(\gamma f)$. Then

$$
\Delta=s\sum_j(P_j^+-P_j^-)(q_j-\bar q)
=s\,\mathrm{Cov}_{P^-}(P^+/P^-,q)
=s\int_0^1\mathrm{Cov}_{P_\gamma}(f,q)\,d\gamma.
$$

The first equality uses conservation of probability. The second uses the mean-one likelihood ratio. Differentiating the normalized exponential gives the integral. Zero covariance with $f$ at the starting distribution only removes the linear term. A counterexample is a uniform prior with $q=(0,1,0)$ and $f=(-\log 2,0,\log 2)$. The initial derivative is zero, yet expected success falls from $1/3$ to $2/7$ at $s=1$.

**Separate coarse change and refinement.** Suppress $a$. Let $\bar q_j^-=\sum_k r^-_{jk}q_{jk}$ and $\bar q^-=\sum_jp^-_j\bar q^-_j$. Holding the upgraded payoff and survival fixed, add and subtract the distribution $p^+r^-$ to obtain

$$
\begin{aligned}
\Delta_{\rm coarse}&=s\sum_j(p_j^+-p_j^-)(\bar q_j^--\bar q^-),\\
\Delta_{\rm within}&=s\sum_jp_j^+\sum_k(r^+_{jk}-r^-_{jk})(q_{jk}-\bar q_j^-),\\
\Delta&=\Delta_{\rm coarse}+\Delta_{\rm within}.
\end{aligned}
$$

This is an exact ordered decomposition. Under common support let $u=p^+/p^-$ and $v=r^+/r^-$. The density increments $u-1$ and $u(v-1)$ are orthogonal in $L^2(p^-r^-)$ because $\mathbb E[v-1\mid j]=0$. The scalar contributions can reinforce or cancel. Reversing the update order reallocates interaction. Neither identity proves a physical cause.

The key experimental contrast holds the coarse distribution fixed. If the new reader reveals two different placement outcomes inside an old hold, the scene must still change their probabilities in a direction that matters for a **relative** decision. A large representation change can leave every choice untouched.

**Decision bound.** For any two distributions on common support let $L=\max q-\min q$, $D=\tfrac12\sum|P^+-P^-|$, and $\chi^2=\sum(P^+-P^-)^2/P^-$. Define the unscaled bound

$$
B(P^-,P^+,q)=
\min\left\{ L D,\ \sqrt{\operatorname{Var}_{P^-}(q)\chi^2}\right\}.
$$

Moving $D$ mass across a range $L$ bounds the expectation change. Cauchy–Schwarz applied to the centered likelihood ratio gives the second term. On finite support total variation is available directly and is at least as tight as its [Pinsker upper bound](https://people.csail.mit.edu/madry/6.883-Spring18/files/lecture_10.pdf#page=3) $\sqrt{D_{\rm KL}/2}$ in nats. Use the following bound for the combined revision,

$$
B_a=s_a\left[B(p^-,p^+,\bar q^-_j)+\sum_j p_j^+B(r_j^-,r_j^+,q_{j\cdot})\right].
$$

Let $i$ win under the restricted forecast with margin $m_a=Q^-(i)-Q^-(a)$. The full value improvement of switching to $a$ over keeping $i$, evaluated under that same full model, is

$$
G_t(a;i)=\Delta_t(a)-\Delta_t(i)-m_a .
$$

If $m_a>B_a+B_i$ for every rival, the predicted winner stays fixed. Equality permits ties. Otherwise compute the actual differences and use the same tie rule. A changed gate, continuation, proposal set, cost, survival or scorer lies outside this certificate. An unchanged winner at one prefix says nothing about later choices or protected physical successes. When all payoffs are already computed, the signed difference is cheaper and more informative than an extra gate. Log the bound for explanation and test any claimed compute saving independently.

**Why this is a learning question.** In the fixed-coarse comparison let $P_a^\pm(j,k)=p_{aj}r^\pm_{ajk}$ and $H_t=\sum_a s_a^2 L_a^2 D_{\rm KL}(P_a^+\Vert P_a^-)$. For at least two choices and the smallest rival margin $m$, the [information bound and derivation](REVISEWAM_2_2_REVISION_THEORY.md#how-much-information-can-the-earlier-decision-use) give $\max_a G_t(a;i)\le(\sqrt{H_t}-m)_+$. Only with correct nested conditional forecasts, matched action and entry coverage and valid missingness assumptions can expected KL be read as information gained from the scene. Measured log-loss improvement is an empirical test, never a certificate of true improvement.

### 7.5 Failure modes the theory must leave open

- A finite tilt cannot assign mass to an atom with prior probability zero. Distinguish absent evidence from genuine impossibility and from two states merged by a reader. A widened support is a separate model change requiring data, qualification and protected evaluation. No epsilon mass makes an unsupported action permissible.
- A better sampling proposal cannot create missing target support. Continuous particle integration stays optional. Require an evaluable density matching the actual sampler, actual mixture proportions, corrected weights and uncertainty in the estimates. A co-trained density head or an Euler divergence sum does not automatically provide an exact sampler density. Low effective sample size warns about weight concentration. It cannot identify the cause. No population certificate from a finite particle approximation.
- Conditional mutual information, positive Brier improvement and menu reversals answer different questions. A beneficial timing claim requires an **executed** comparison. Under true nested information sets and identical available actions, the expected value of extra information is nonnegative by conditioning and maximization. Strict gain requires positive expected regret for the coarse choice under more information. An arbitrary switch among ties or a misspecified learned model does not satisfy this.


<a id="autonomy"></a>

## 8. Autonomous revision between attempts

### 8.1 Decide where the information belongs

For each allowed decision opportunity $t$, compare two controllers that agree earlier, expose the new scene information now or at the next legal opportunity, and use identical rules thereafter. Let $Y$ denote first-attempt completion. Record the paired effect

$$
I_t=\mathbb E_{\rm parent}\left[Y(\pi_{\ge t})-Y(\pi_{>t})\right].
$$

Use fresh matched initializations. Count unreachable later stages on both arms. A measured lift can alter a remaining carry or handoff decision. It can never rewrite a completed grasp. If arrival has no alternative left, its observed code is diagnostic. The earliest useful time needs additional gain over waiting, sufficient support and protected retention. Account for every time tested. Do not sum estimates from differently visited states.

For selection use qualified sensor outcomes only. Independently estimate the scientific contrast on a separate, externally scored cohort after lock. Compare against the real parent, a width-matched old code, a forecaster conditioned only on the old summary and action, a true no-reread arm with late measured access, and a shuffled correspondence arm. The restricted distribution also rereads A. It is a distinct control.

### 8.2 Detect discrepancy without assuming a cause

Issue versioned predictions before each observed consequence. Keep separate channels for data availability, measured transport or local dynamics, hold forecasts, fixture or placement calibration, extra hand information and actor execution. Register the exact number of simultaneous tests, including any subchannels. Examples include bounded proper loss, a prespecified bounded sensor error, and the signed nested statistic

$$
X^{\rm rep}=\big[1+\ell(\hat y_{\rm old},Y)-\ell(\hat y_{\rm nested},Y)\big]/2 ,
\qquad \ell(p,y)=(p-y)^2 .
$$

Fit both monitors on prior blocks. Do not truncate negative differences. Aggregate to independent parent blocks. Preserve missing observations and suspend an affected channel when its null becomes indefensible. Alarm evidence stays outside the repair fit unless separately eligible by a previously committed protocol. Record uncertainty and a ranked hypothesis before evaluating repairs.

Use the [2.1 monitor](training/revision_v21/monitor.py) as reference. A candidate positive grid has 12 fractions $g$ from 0.1 through 0.8. With prespecified reference $0<\theta_k<1$ and $M_0=0$, update

$$
M_{k,t}(g)=(1+M_{k,t-1}(g))\left[1+g(X_{k,t}-\theta_k)/\theta_k\right].
$$

Average over bets within each channel. If the largest channel crosses $c$ among $K$ declared channels, the uniform mixture has reached at least $c/K$. Under valid conditional nulls the corresponding [e-detector](https://arxiv.org/abs/2203.03532) argument concerns average run length in eligible blocks. For six channels and $c=500$ the lower bound is about 83.3 blocks. A zero bet in the old recursion contributes a deterministic linear term. A positive grid is a comparison, with no promised delay advantage. Predeclare restart accounting, reference uncertainty and censoring. If assumptions fail, report empirical false alarms, exposure and delay. Never promise a lifetime false-alarm probability from this calculation.

### 8.3 Competing repairs and dependency control

Start all candidates from a common immutable pre-alarm snapshot. The system sees evidence and a budget. It never receives the shift identity. Keep the [2.1 permission names](training/revision_v21/compatibility.py). Study **C1** permits the first six rows. **C2** admits the last two as independently costed alternatives alongside the same model repairs.

| Fork | Writable model state | Required challenge |
|---|---|---|
| KEEP | None | Clean shifts, inadequate support and unresolvable changes |
| SCORE | Conditional outcome heads and their calibration | Strong readout on the original code |
| FIXTURE | Fixture path and eligible score heads | SCORE with identical hand information |
| FORECAST | Existing-code forecast or compatible residual bank | Command prior, retrieval, old dynamics and no adaptation |
| EXTEND | New hand path, response residual, archived extra codes and their forecast | Width, no-reread, delayed, restricted, generic and shuffled targets |
| DYNAMICS | Scoped transition and dependent predictions | Matched head-only refresh, measured action interventions |
| ROUTER | Proposal, support or decision weights under fixed motor interfaces | Direct versus consequence-conditioned decisions |
| POLICY | One learned skill under the same physical authority | Matched dynamics and old-policy controls with refreshed dependencies |

Preserve the original core and raw archive. Rebuild every affected artifact transitively. Reader changes require compatible codes, forecasters, memory and calibration. Fixture changes require slots, entry validation and score calibration. Dynamics changes invalidate summaries, downstream input compatibility and monitor references. Router changes invalidate occupancy and support assumptions. Actor changes require fresh reachability, transitions, capability, compatible archives and end-to-end qualification. A post-shift POLICY win cannot support zero-new-A RQ1. Reject stale features, incoherent cross-version combinations, unapproved write sets or unexplained changes to the shared trunk.

**Explain, then independently test.** For compatible component versions optionally compute all 16 combinations of $s,p,r,q$ on the same candidate pair. Lift an old scorer to refined cells by making it constant within each coarse cell. Use the same support and continuation. For the relative score $v(S)=Q_S(a)-Q_S(i)$ with factors in $S$ replaced by their revised versions, report

$$
\phi_j=\sum_{S\subseteq N\setminus\{j\}}
\frac{|S|!(3-|S|)!}{24}\,[v(S\cup\{j\})-v(S)] .
$$

The four terms sum to the modeled change in the margin. They distribute interaction by averaging orders. Mark the diagnostic unavailable when a hybrid has incompatible training or semantics. Shapley attribution describes model arithmetic. A POLICY change may affect all factors, and a score error can masquerade as a forecast error. No attribution number selects a repair or proves the underlying fault.


### 8.4 Selection, verification and recovery

The [backend](training/revision_v21/backend.py) provides storage and allocation. The [fork coordinator](training/revision_v21/forks.py) controls the round. Neither provides a trained autonomous physical backend. Implement the following transaction with identical roles, authorized sensor evidence, authority and declared interaction ceilings. Charge all extra evidence to the requesting arm and all shared preparations to the common budget.

1. **Snapshot.** Seal model, preprocessing, actor configuration, action support, normalizers, buffers, optimizer, RNG, references, reviewer, raw-data indices and ledger head. Log the alarm, competing hypotheses, eligible repairs, evidence requests and finite budgets. On unobservable or unaffordable changes return INSUFFICIENT with KEEP.
2. **FIT.** Create isolated children, collect only permitted practice and build required dependencies. Freeze all candidates before the first SELECT action. No eligibility threshold or proposed access time can be chosen after its test results.
3. **SELECT.** Evaluate each eligible candidate and KEEP on fresh paired new-condition and protected parents. For challenger $f$ estimate new-condition gain as rescued failures minus lost wins per assignment. For protected draws bound the fraction of parent wins lost. Unknown results take adverse completions. Require lower gain above a prespecified $\delta$, upper loss at most $\rho$, adequate paired coverage and cost within budget. Among eligible candidates maximize the lower gain bound, then prefer fewer changed parameters, lower cost and registered order. Default to KEEP when evidence is inadequate. No deployment from SELECT.
4. **VERIFY.** One sealed challenger against KEEP, once on independent new and protected parents under the same rule. Failure, missing coverage or stale dependencies retain the parent. No runner-up, new seed or uncharged repeat.
5. **Commit.** Atomically attach the verified bundle to its parent and advance the durable active pointer. Hash every dependency. Inject a stale calibration, interrupted write and corrupted child in software tests. Restore the last complete parent on failure. Keep spent interactions, alarm history and consumed roles. Never roll back time, budget or trial ownership.
6. **Audit.** Evaluate alternative repairs independently on fresh matched cohorts, including those the system did not select. Report missed gain versus the best supported rival, uncertainty, lost old wins, false commits, unresolved shifts, latency and total interactions. Report diagnosis before the outcome audit. Tied repairs can leave fault identity unresolved.

For a single binary paired observation per independent parent use [`admission.py`](training/revision_v21/admission.py). With family error $\alpha$ and $K$ challengers the 2.1 allocation uses one-sided tail $\alpha/(6K)$ at SELECT and $\alpha/6$ at VERIFY. Lower-bound gains and upper-bound adverse losses separately. The protected bound uses adverse losses and certain kept wins. Budget additional rounds, times and families explicitly. Do not use binomial limits on fractional parent averages or correlated menu rows. Preselect one independent comparison per parent for that gate or register a valid parent-level alternative. Include the no-change result in every audit.

<a id="experiments"></a>

## 9. Experimental program and gates

### 9.1 First live test reserved for the actual model-to-motor connection

**The dependency is still open.** The inspected 2.1 path contains a decision interface with injected callbacks and a learned actor worker. It does not establish a compatible trained, sensor-driven grasp selector for the current motor bundle. An offline nearest-entry matcher, synthetic support stubs and a planner fitted to a different actor are ineligible. Report the missing artifact before simulator launch. No unrelated live experiment may jump this reservation.

First audit existing weights and fit permissions offline. If a selector can be trained on eligible old-task development records alone, freeze it with its actual version, supported menu and actor compatibility receipt. A newly trained 2.2 selector must be labeled 2.2. If eligible evidence is unavailable, document the specific missing training data before proposing separate collection. No qualification, test or simulation-truth labels may bridge the gap.

The wiring test consumes **one** fresh, disjoint, ordinary reset. The WAM chooses from observations without a prescribed skill, offset or height. Include different heights in the supported panel. If GRASP is chosen, execute that exact intent through its compatible learned actor in the same simulation through its finish, failure or refusal. No demonstration trajectory, replacement action, restart or second attempt. If another option is chosen, record the result and withhold the GRASP wiring claim. Preserve the native recordings and audit §4.4. A verified failed grasp can establish command ownership while failing pickup. A single successful grasp cannot qualify task planning.

### 9.2 Ordered work packages

| Phase | Required implementation and evidence | Exit |
|---|---|---|
| **A · M1** | Source and weight lineage, denial tests, model-owned dispatcher, order-independent event ledger, generic bounds, mock writes, isolated replay, crash handling, profiling, then the reserved live test above. | Live decision-to-write chain verified within its scope. No claim of a trained full system. |
| **B · M2** | Separate handoff, carry, reviewer and actor fits if needed. Execute fresh competence, intervention, normal-entry and protected panels under §6. | Each claimed family clears sensor and motor requirements. Missing class or unresolved risk stays visible. |
| **C · M3** | Establish decision opportunity on development geometry. Build policy-matched old A/B and independent routing practice. Fit old-task WAM. Test dynamics, intent and actual skill routing. Seal before new B. Test retrospective timing with frozen actors. | Separate RQ2 grasp, RQ2 routing and RQ1 verdicts. Failed contrasts remain negative. No model credit for extra motion authority. |
| **D · M4** | Physical backend, blind shift streams, C1 and C2, independent SELECT/VERIFY, transaction failure tests, separate alternative-repair audit. | RQ3 requires useful automatic repairs and appropriate KEEP with retention and complete costs. |
| **E · M5** | Preregister supported claims, cohorts, complete denominators, seeds, primary contrasts, frozen update rules and independent scoring. Open each reserved confirmation once. | Reproducible positive, negative or inconclusive verdict for each RQ. A failed confirmation cannot be reopened as development. |

A phase may advance only under a separate immutable, authorized registration. The runner can continue automatically through eligible work or stop on evidence, capacity or budget. No human chooses a fork during a blind stream. Schedules and success targets are planning inputs. No promised week of completion or publication outcome.


### 9.3 Data chronology and authorization

| Cohort | What it may change | What remains inaccessible |
|---|---|---|
| `demo_fit`, `actor_rollin_fit`, `actor_valid` | Motor behavior and prespecified sensor-only development decisions | Inspector, evaluated trajectories, confirmation and hidden setup |
| `judge_fit/cal/challenge`, `handoff_fit/cal/challenge` | Fit learns, calibration sets declared thresholds, challenge only accepts or rejects | No returning a challenge example to fit or tuning thresholds on its mistakes |
| `actor_qualify`, `opportunity_dev`, `intervention_test` | Eligibility and scientific diagnostics only | No model fitting, bank writes or promotion from external grades |
| `A_fit`, `A_valid`, `A_access` | Rack-free raw pickup, lift and arrival. Only fit can train forecasts and memory. Access is a held-out timing challenge. | New B outcomes, V, Q, placement derivatives and sibling action outcomes at inference |
| `B_old_fit/valid`, `B_new_fit/valid` | Independent measured placements. Learn original and extended hand responses on appropriate fit groups. | Preparatory pickup histories, upstream stops, commands from setup and A derivatives |
| `route_fit/cal/challenge` | Learn progress, capability, transitions and choices from old-task disjoint interventions. Calibrate then challenge. | No new-condition upstream demonstration or adaptation in the retrospective contrast |
| `monitor`, `repair_fit`, `SELECT`, `VERIFY` | Separate observation, adaptation, selection and verification in each registered round | Prior assessment labels, true fault identity and hidden audit results |
| `alternative_audit`, `confirm` | Independent reporting only | No future model updates from these records |

Assign a parent once. Keep all descendants, sibling intents, repeats, frame augmentations, reset variants and matched arms in the same partition. Match old- and new-condition siblings within a comparison without crossing authorization boundaries. Deduplicate by provenance and image hashes, including near-duplicate review. Timestamp and sign each source before reading it. Never use the experimental ID as a feature. Reset internal memory between independent starts. Persistent archive updates require a registered fit role.

For old A and B, collect raw sensors and accepted action logs under the qualified actors. Train old B reader and response, then old A forecasts from sealed old-reader targets. Use independent old-task routing data for the common belief and action comparator. Seal actor versions, old reader, archive, normalization, baseline selection, support and the decision interface. Only then reveal the held-out downstream geometry. The new B preparations may require physical actions. Count every one. No new upstream **fit** trajectory enters the pure RQ1 arm.

### 9.4 Establish that a meaningful choice exists

Always report the constant centered grasp and every offered fixed offset/height. Use a registered development cohort distinct from the novel constraint and final populations. Start with four independent reset parents × two pickup families × two guide arrangements × two repeats × four historical intents, 128 charged attempts. A separate seven-intent check must include height. A credible contrast needs repeated rescues on multiple parents, reciprocal preferences under different observable conditions, and room above the strongest **fixed** action. Report all-failed menus and eligible clear geometric misses. A descriptive hindsight best-of-menu is an upper reference for those observations. It is unavailable to the model.

An asymmetric lip or blocked-center fixture is a legitimate challenge only if the robot can observe it, alternatives remain feasible, the physical evaluator is valid, and no hidden field signals the solution. Test development designs using permitted evidence with a finite prespecified budget. Retain unmodified fixtures and a no-headroom control. Do not engineer or select a confirmation geometry by realized grades. Report the engineered challenge separately. Previously studied gaps, IO/OI layouts and earlier B/C designs are familiar controls. Reserve genuinely new geometry and lineage for transfer.

For **routing**, include starts with two distinct physically permissible motor choices, such as continuing CARRY or beginning PLACE from a qualified interior handoff. A second GRASP argument is not a second skill. Require ≥40% of the deliberately ambiguous challenge cohort to support competing motor skills and repeated evidence favoring different alternatives. Compare actual executions from matched prefixes, including cases where waiting is beneficial. A difference between two proposed first commands alone cannot qualify a switch. Log the fraction decided by veto alone. Preserve ordinary starts, require ≥90% correct refusal of registered unsupported corruptions and zero fallback dispatch. Report recognition accuracy as secondary.

### 9.5 Matched competitors and falsification

| Comparison | Primary rivals and intervention | Required interpretation |
|---|---|---|
| Learned execution | Same assigned intents, policy versus observation ablation, recurrent reset, old motor, matched 1-D versus 2-D correction | Demonstrates motor skill and use of feedback. Assigned order is a control only. |
| RQ2 grasp | Center, best fixed, direct RGB ranker, sensor retrieval, old point model, action-blind and endpoint-only consequence models | Require first-attempt gains against strong alternatives with equal candidate authority, plus correct intervention effects. |
| RQ2 routing | Fixed schedule, direct skill policy, nearest entry, matched learned successor, shuffled successor and support-only gate | Require live improvement on mixed and interrupted entries, plus ordinary-start protection. A deliberate shuffle alone is a weak rival. |
| RQ1 discovery | Strong SCORE, FIXTURE, K=0 forecast repair, equally wide transformation of $c_0$, equally sized generic wrist target, continuous point versus categorical forecast | Distinguish learning a new target from capacity, calibration or better modeling of existing coordinates. |
| RQ1 correspondence and time | True no-reread, restricted reread, within-command grouped shuffling, command mean, earlier versus later access | Require added signal on independent B, forecast advantage on independent A, then positive executed benefit at the claimed decision time. |
| RQ3 selectivity | KEEP, always update, always retrieve, predetermined narrow repair, evidence-matched full fork competition | Test whether the robot chooses a useful change at acceptable cost. Keep broad joint fine-tuning with extra information in a separately labeled arm. |

Fix actor versions, option budget, physics, control cadence, pre-choice sensor opportunity, attempt limit and success definition. Match the initial evidence under registered tolerances. After actions diverge each controller must receive its own subsequent measurements. Replaying identical future observations would suppress the effects being tested. Log mismatches and unavailable comparisons. No cherry-picked reinitialization.

Run S0 clean, S1 pickup dynamics changes, S2 downstream changes with matched upstream physics, and S3 execution changes in hidden randomized order, with independent stream replicates. Include an old-code-sufficient shift, an unresolvable condition, a mixed shift, and a disturbance randomized **after** the early decision. A reset model should have no information about that independent late disturbance. Include delayed onset and false-alarm costs. Keep electrical or software fault injection for rollback testing separate from task evidence. C1/C2 describe permissions, S0–S3 describe evaluation populations. The model sees neither label.

### 9.6 Finite-sample plan and costs

The independent reset parent, or independent stream for continual claims, is the unit of inference. Multiple layouts, options, seeds, frames or restarts do not multiply it. Preserve paired parent differences, report gains and losses, all assigned denominators, clustered intervals and per-seed results. Predeclare a single deployed ensemble or a fixed aggregate across model seeds. No selection of the best seed. Use parent-level resampling or a prespecified paired test appropriate to the endpoint. Prespecify familywise error control across primary claims and access times.

A 15-percentage-point effect is a target worth testing when headroom permits. It does not determine sample size. As an illustration, let independent binary pairs have a 25% chance of rescue and 10% chance of a lost win. For a favorable rejection under a two-sided exact paired sign test at 5%, the calculation in the appendix gives

| Independent pairs | 12 | 24 | 36 | 160 |
|---|---:|---:|---:|---:|
| Probability of detecting the gain | 2.5% | 13.5% | 23.5% | 88.6% |
| With a three-way Bonferroni allocation | 0.7% | 6.0% | 11.7% | 77.6% |

These are illustrative operating characteristics under stated assumptions. Size Phase E from actual independent development discordance, clustering, missingness, multiplicity and desired precision before sealing. Simulate the exact selection rule separately. Do not inherit a three-seed t-test or a 24–36 parent guarantee. Protected loss with zero events in $n$ independent protected wins has one-sided upper limit $1-\alpha^{1/n}$. At unadjusted 95% confidence, 108 and 144 independent wins give 2.74% and 2.06%. With five challengers and the single-round SELECT allocation, even zero losses require 125 independent protected wins to bound loss by 5%. Count prior wins rather than total resets. Repetition on the same parent cannot create this evidence.

Budget every preparation, fit start, interruption, audit branch and matched alternative. With $K$ challengers, one complete round incurs $(K+1)(n_{\rm new}+n_{\rm protected})$ SELECT executions and $2(m_{\rm new}+m_{\rm protected})$ VERIFY executions if a challenger qualifies, before training, monitoring and independent audits. A four-arm 112-start screen costs 448 starts. Precompute a maximum spend. If resources cannot support a positive claim, report feasibility or inconclusive evidence and keep Phase E sealed.


<a id="build"></a>

## 10. Implementation and release contract

### 10.1 Local interface review completed

The supplied report could not inspect the following four contracts. Each was checked against the local parent for this specification.

| Actual parent contract | Consequence for migration |
|---|---|
| [`planner.py`](training/revision_v21/planner.py) has four fixed intents and optional scrambled Sobol candidates, three transport and three placement factors, suffix masks and an exclusive branch backup. | Preserve the four-action regression. Version the seven-action and continuous panels explicitly. Restore withdrawal and count each failure exactly once. |
| [`compatibility.py`](training/revision_v21/compatibility.py) validates write sets, dependency closure, bundle hashes and C1/C2 permissions. | Retain that independent check outside trainable weights. Extend the graph for new artifacts and invalidate all descendants of changed shared features. |
| [`effects.py`](training/revision_v21/effects.py) has skill-bounded factual windows, command/event matching, response censoring and a transition-only optimizer. | Preserve the masks and separate A-fit GRASP/CARRY from B-old-fit PLACE. Do not supervise an imagined action with the recorded outcome of another command. |
| [2.1 §12.3](REVISEWAM_2_1_ARCHITECTURE_DESIGN.md#123-milestones-and-scope-of-automation) requires one sealed confirmation per registered comparison and an independent verdict for each question. | A sealed negative stays negative. M5 is an evidence milestone. A finished run does not imply three positive claims. |

### 10.2 Versioned modules and responsibilities

Create new code under `training/revision_v22/` with versioned model, simulation wrapper, plan and handoff paths. The following paths are proposed. Preserve the [2.1 handoff](handoff/V2_1.md), its dependencies and the original physics. Never modify a file named by an old receipt in place.

| Future files | Interface and required tests |
|---|---|
| `contracts.py`, `roles.py`, `isolation.py` | Typed wire, role DAG, ledger and deny tests. Reject hidden, future and sibling fields, unauthorized lineages and evaluation-as-training. |
| `encoder.py`, `belief.py` | Shared backbone cache, restricted pickup path, task recurrent state and fresh entry support. Compare compatible 2.1 outputs, delayed images, shuffled nuisance and fixture isolation. |
| `motor.py`, `invocation.py`, `handoff.py` | Learned policy bundle, optical entry evidence and versioned CARRY candidates. Reproduce each actor alone. Prove continued memory, cold-entry support and abandonment rules. |
| `dynamics.py`, `bridge.py`, `effects.py` | Predict short responses and long handoffs. Test no-window outcomes, refresh boundaries, second commands, opposite perturbations and factual masks. |
| `placement.py`, `reviewer.py`, `events.py` | Three masked heads, separate RGB instrument and invocation-aware reducer. Test incomplete openings, recrossings, cold PLACE, assistance, failed withdrawal, contradictory calls and absent labels. |
| `archive.py`, `discovery.py`, `forecast.py`, `revision.py` | Immutable rereading, grouped dictionaries, tilt, timing and bounds. Test exact identity at zero tilt, common shifts, missing support, command-only structure and shuffled rows. |
| `decision.py`, `controller.py` | One integrated learned proposal and evaluation path. Test response swaps, continuous intent propagation, no ordered fallback and one dispatched decoder. |
| `sim/revisewam_v22/`, `journal.py`, `replay.py` | Thin actuator and camera bridge, independent write receipt and visuals. Inject a deliberately substituted offset, height, command and stale acknowledgement in a mock. Each must fail. |
| `monitor.py`, `compatibility.py`, `forks.py`, `backend.py` | Blind monitoring, scoped optimizers, real fit and execution adapters, dependency refresh, irreversible consumption and atomic rollback. |
| `run.py`, `audit.py`, `handoff/check_v22.py` | Inspect/offline/development/stream/confirm/audit profiles. Separate external grading executable, full portable rehash, seed and first-attempt accounting. |

The single deployed artifact is a content-addressed bundle with a versioned entry point. Pin task and pickup encoders, feature cache contract, belief, option head, dynamics, readers, forecasts, fixture scorer, actors, support, reviewer role, decision horizon, guards, normalization and preprocessing. Publish separate fit snapshots. Do not serialize a Python callback with hidden authority. Store every fork's component digest, actual training sources, dependency graph, rebuild receipts and optimizer parameter list.

**Fitting order.** Audit or refit actors and independent instruments first. Freeze their compatible versions. Fit short transitions on observed actions and verify rollout masks. Fit old-B responses and old-A targets, the macro bridge, then the old-task routing head. Freeze core versions before exposing new B. Fit the new readout and only then the A-side residual. Every optimizer must match an explicit writable parameter set. Initialize training experiments from the [archived conventions](plans/revision-v2-archive.json) where compatible, with fit-only normalization, AdamW, parent-balanced minibatches, a finite epoch budget, a fixed checkpoint rule and three prespecified training seeds. Bind exact values, loss scales, menu size, support limits and stopping criteria before the first fit. Old plans are historical references only.

### 10.3 Runtime, evidence and release

- Emit an allocation manifest before execution. It must include source hashes, camera/scene and actor versions, roles, hidden assignment schedule held by the runner alone, match tolerances, finite interactions, memory budget, recovery policy, metric definitions, statistical thresholds and release authority. A trial lease is consumed before stepping. No duplicate release on resume.
- Start with serial simulation. The [parent pipeline](training/revision_v21/pipeline.py) checks 14,000 MiB available host memory for a physical launch. Retain that floor, per-worker limits, disk and GPU preflight, and stop before a lease when resources are insufficient. Parallelism needs measured memory headroom and independent locks. Do not rely on a hardware label or an earlier free-memory snapshot.
- Count unique trainable, frozen, calibration-only and active inference parameters from the actual graph. Disclose the [pinned DINOv2 weights](training/revision_v2/features.py), separate GRASP/CARRY actors and three-member P1. The expert's 943,920 and 1,116,056 totals are design estimates for a different configuration. Do not publish them as measured counts.
- Profile cold and warm encoding, camera transfer, actor and planner calls, branching, command readback, journaling, IPC, rendering and any simulator pause. Report p50/p95/p99, missed deadlines, peak host and device memory, latency by option count and updates. A real-time claim needs the actual 33.3 ms tick budget including decision ticks. If deadlines are missed, label the run simulation-paced. Never hide a stall by substituting an old action.
- Release prespecified ordinary, failed, abstained and interrupted examples with native images, exact model crops, predecision scores, selected skill and goal, actor request, applied target, measured response and separate post-lock grade. Mark 10 Hz image repeats in 30 Hz video. Show one complete blind revision cycle if achieved. All overlays must resolve to sealed records. No unearned success caption.
- For Phase E freeze the starting bundle, code, adaptation rule, reset policy, episode allocations, estimands and baselines. A continual experiment may change only the predeclared writable state in allowed adaptation roles. Scored trials themselves stay isolated. Report all outcomes, seed results, lost wins, disagreements between review and physical grade, absolute interactions, failure traces and the per-RQ verdict. Supply a portable verifier and explicitly list archived weights and raw recordings needed beyond Git.


<a id="review"></a>

## 11. Technical review and provenance

**Reviewer judgment.** The strongest paper would show that an unforeseen downstream requirement can change what an already competent robot learns from old sensor records, that the new prediction actually drives its choice of action, and that the same robot sometimes declines to revise. This requires a trained causal controller, a genuinely unseen constraint and credible competing repairs. The current evidence establishes none of those three jointly. The research risk is that a strong old-code scorer or a simple direct controller wins. Publish that outcome if it happens.

### 11.1 What the expert proposal contributes

| Decision | Rationale |
|---|---|
| Adopt the common belief, model-owned live dispatch, exact goal binding, restricted update, within-hold refinement and tighter bounds. | They make the decision and the source of a change observable. The distributional method must still beat the point forecast. |
| Retain the three conditional placement events, independent sensor feedback, native views, action-coupled GRU, analytical FK, disjoint roles and competing repairs from 2.1. | Removing withdrawal merges a perched tab with an aborted release. A shared checkpoint cannot waive information boundaries. |
| Test partial visibility, two-axis motor learning, anti-collapse objectives, positive monitoring bets, uncertainty and attribution individually. | Existing failures motivate these interventions. They do not establish that any one cause is responsible. |
| Defer continuous flows and defensive mixtures, a learned search budget, motor retries and additional sensing actions. | Establish support, matched authority and measured benefit before expanding the execution budget. |
| Reject inspector ancestry in the active system, forced invalids presented as natural failures, initial covariance as a finite switch test, and a score decomposition as causal diagnosis. | Each could let the system appear to solve a different problem from the one posed. |
| Reject unverified numerical guarantees, universal 15-point gates and exact latency or parameter claims. | The evidence needs local measurement and valid units of replication. |

The expert's proposed 12 ablations map to a finite sequence. A9 belongs to M2 and separates handoff from motor. A6, A7, A8 and A11 test decisions, action sensitivity, fixture reasoning and progress in M3. A4 and the point-versus-distribution part of A2 test target discovery. A3 measures bound coverage and compute against exact recomputation. A5 and A12 test attribution and alarms in M4. A10 requires an independently budgeted actor/trunk update. A1 and continuous A2 are conditional research branches. Do not run an indiscriminate factorial study or use Phase E to pick a variant.

### 11.2 Method lineage and research limits

| Primary source | What carries over and what must be demonstrated here |
|---|---|
| [Successor features, §3](https://arxiv.org/pdf/1606.05312) and [forward–backward representations](https://arxiv.org/pdf/2103.07945) | Pairing expected future features or occupancy with payoff is established. The proposed test introduces a later distinction, reconstructs targets from a sealed archive and measures when it becomes actionable. |
| [COG, §4](https://proceedings.mlr.press/v155/singh21a/singh21a.pdf), [Hindsight Credit Assignment](https://arxiv.org/pdf/1912.02503) and [Discovery of Useful Questions](https://proceedings.neurips.cc/paper_files/paper/2019/file/10ff0b5e85e5b85cc3095d431d8c08b4-Paper.pdf) | Prior experience, hindsight and learned questions are established directions. Test the narrower one-way transfer through a later hand reader, with no task rewards on old pickups or placement gradients in A. |
| [Causality-guided self-adaptive representations, §3](https://openreview.net/pdf?id=bMvqccRmKD) and [Grasp-Then-Plan with Failure Attribution, §4](https://arxiv.org/html/2606.03385v1) | Representation expansion and diagnosis-guided grasp/planning optimization have precedent. Require an independent choice among missing state, forecast, scoring, execution and KEEP. |
| [INTACT](https://arxiv.org/html/2607.26056v1), [OA-WAM](https://arxiv.org/html/2605.06481v1) and [knowledge insulation](https://arxiv.org/pdf/2505.23705) | Adapt intent interactions, spatially addressable evidence and gradient isolation. The local four-slot [relational scorer](training/world_model/models_v21.py) already exists. Test the value of simulated alternatives over direct action selection. |
| [LeWorldModel](https://arxiv.org/abs/2603.19312), [LeJEPA](https://arxiv.org/pdf/2511.08544), [Sub-JEPA, §3](https://arxiv.org/pdf/2605.09241) and [temporal centering](https://arxiv.org/pdf/2607.26924) | Test latent prediction and anti-collapse regularization against plain normalized features. Candidate variant uses four causal observations, temporal centering only for the training penalty and eight fixed row-orthonormal 8-D projections of the dynamic 64-D belief. Preserve the uncentered state and static fixture evidence. |
| [SADL](https://arxiv.org/html/2611.21596v1) | Probe whether intermediate encoder variation reaches the bottleneck. The reported BatchNorm setting differs from our LayerNorm pathways. Compare no penalty, SADL alone, centered subspace regularization alone and both. Require held-out action and fixture improvements. Effective rank is diagnostic. |
| [SNGP](https://arxiv.org/pdf/2006.10108), [prioritized memory access](https://pmc.ncbi.nlm.nih.gov/articles/PMC6203620/) and [value equivalence](https://papers.nips.cc/paper/2020/file/3bb585ea00014b0e3ebe4c6dd165a358-Paper.pdf) | Distance-aware uncertainty and behavior-based model evaluation have prior foundations. Optional SNGP must rebuild precision after feature changes. Test invalid admission independently. Uncertainty and expected decision gain cannot authorize a commit. |

No priority claim attaches to exponential tilting, conditional expectation, Pinsker, Cauchy–Schwarz, the Shapley formula, nearest-neighbor retrieval or a particular visual backbone. An ICML-level claim would need the added mechanism to survive its closest controls across independent conditions, with uncertainty, reproducibility and explicit counterexamples. A second task or embodiment would strengthen generality. A single simulated task supports a bounded claim about that task.

**Source record.** The external design opinion titled *ReviseWAM 2.2: Mathematical Theory, Unified Sensor-Only World Action Model Blueprint, and Conference Research Plan* was reviewed as a proposal. The new synthetic ratios and hardware projections did not come with a reproduction package. The independent checks below use a different declared distribution. SHA-256 source identifiers follow.

| Input | SHA-256 |
|---|---|
| Supplied deep research opinion, UTF-8 bytes | `723a39df9d6a660a34421426735dd31db8044bf9e6fec0d320fdfbe7c7908b16` |
| 2.1 design | `c1682e7a338df61b02552d02d82e78d77e1be07693e0a98e108a2a9638562244` |
| 2.2 revision theory | `eb3e1551f759760b1ef0a938588da34ce66bb9f8afacdff2a1fe4817ba55879f` |
| Training boundary | `ab8ff999a66e64b8b3d57dabeb941ee11f0cf3cae824aa88ce5a728f151e9790` |

<a id="checks"></a>

## Appendix · Reproducible arithmetic checks

The following pure numerical test uses 10,000 five-action menus with four coarse states, three refinements, random positive distributions, independent normal tilts and random bounded scores. It checks the two-term decomposition, both finite bounds, absence of a certified switch and four-factor attribution completeness. It also calculates the probability of rejecting in the favorable direction by conditioning on the number of discordant binary pairs. It does not train a network, access a robot or establish performance.

The independent run used NumPy 1.26.0 and SciPy 1.15.3. It found 2,290 switches and 1,296 certified retentions with zero false exclusions. All 100 attribution checks passed. These counts measure this synthetic construction. They must not be combined with the different four-action check in the original theory note.

```python
import numpy as np
from itertools import permutations
from scipy.stats import binom

rng = np.random.default_rng(221215)
def normalized(x):
    return x / x.sum(-1, keepdims=True)

def change(p, q, f):
    h = normalized(p * np.exp(f))
    d = h - p
    centered = q - (p*q).sum(-1, keepdims=True)
    signed = (d*centered).sum(-1)
    span = np.ptp(q, axis=-1)
    tv = .5*span*np.abs(d).sum(-1)
    kl = (h*np.log(h/p)).sum(-1)
    chi = np.sqrt((p*centered**2).sum(-1)*(d*d/p).sum(-1))
    bound = np.minimum(tv, chi)
    assert np.all(np.abs(signed) <= bound + 1e-12)
    assert np.all(tv <= span*np.sqrt(kl/2) + 1e-12)
    return h, signed, bound

shape = (10000, 5, 4)
p = normalized(rng.exponential(size=shape))
r = normalized(rng.exponential(size=shape+(3,)))
q = rng.random(r.shape)
s = rng.random(shape[:2])
qbar = (r*q).sum(-1)
P, d0, b0 = change(p, qbar, rng.normal(size=p.shape))
R, d1, b1 = change(r, q, rng.normal(size=r.shape))
old = s*(p*qbar).sum(-1)
new = s*(P*(R*q).sum(-1)).sum(-1)
assert np.max(np.abs(new-old-s*(d0+(P*d1).sum(-1)))) < 1e-12
bound = s*(b0+(P*b1).sum(-1))
i = old.argmax(1)
rows = np.arange(len(i))
other = old+bound
other[rows,i] = -np.inf
same = (old-bound)[rows,i] > other.max(1)
assert (new.argmax(1)[same] == i[same]).all()
print("menus, certified, switches", len(i), same.sum(), (new.argmax(1)!=i).sum())

# Exact four-factor accounting on the first action of the first 100 menus
def v(S):
    a,b,c,d = [pair[int(k in S)][:100,0] for k,pair in enumerate(pairs)]
    return a*(b*(c*d).sum(-1)).sum(-1)
pairs = [(s,rng.random(s.shape)),(p,P),(r,R),(q,rng.random(q.shape))]
terms = np.zeros((4,100))
for order in permutations(range(4)):
    for j,k in enumerate(order):
        terms[k] += (v(order[:j+1])-v(order[:j]))/24
assert np.max(abs(terms.sum(0)-v(range(4))+v(()))) < 1e-12

def power(n, gain=.25, loss=.10, alpha=.05):
    d = np.arange(n+1)
    cutoff = binom.isf(alpha/2, d, .5)
    return binom.pmf(d,n,gain+loss) @ binom.sf(cutoff,d,gain/(gain+loss))

for n in (12,24,36,160):
    print(n, round(float(power(n)),5), round(float(power(n,alpha=.05/3)),5))
```

