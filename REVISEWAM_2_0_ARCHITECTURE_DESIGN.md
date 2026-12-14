# ReviseWAM 2.0 Architecture Design

**Official implementation specification · ReviseWAM 2.0 · Revision 2.0.1 · 14 December 2026 · Isaac Sim**

| Decision | Contract |
|---|---|
| System | A robot learns to grasp, carry and place a tab, predicts how its actions will change the hold, and decides which prediction to revise when a new placement constraint causes failures. |
| Primary build | **2.0-Core requires sensor-driven motor policies, learned action-conditioned dynamics and autonomous model revision with independent verification.** A run using scripted skills is a baseline. |
| Scientific endpoint | A flush, stable seat after withdrawal on the **first attempt**, paired by independent reset draw. |
| Automation | A single resumable run with a finite sequence of stages and a bounded loop for autonomous revision. A valid run can finish with no revision or a negative result. |
| Frozen reference | [42667e193da5b4d6018225012a1715ddb26688ef](https://github.com/Raedrus/revisewam/tree/42667e193da5b4d6018225012a1715ddb26688ef). Preserve the historical tree, checkpoints, reports and receipts. |
| Authority | This document governs new v2 implementation. It incorporates the initial 64-page design, source audit, expert review and revised Core agreement. The [v1 master](REVISEWAM_ARCHITECTURE_MASTER.md) governs historical reconstruction. |
| Readiness | Implementation contract. The learned policies, new dynamics, revision runner and their performance remain unverified. The design alone authorizes no collection. |

> **What changes in 2.0.1**  
> The previous specification froze hand-authored motions. This revision first **trains three motor policies**, then holds their weights fixed while measuring the effect of world-model revision. A separate comparison lets an autonomous repair change one policy. The distinction preserves the expert’s attribution control and restores learned execution as a requirement.

### From experience to a better action

| Learning problem | What the model learns | How to tell it worked |
|---|---|---|
| [Policy learning](#policies) | Given current RGB, joint history and a goal, what arm and finger commands should the robot issue next? | The learned controllers grasp, transport, release and withdraw from fresh resets with the scripted task routines unavailable. |
| [Dynamics learning](#dynamics) | If those commands are executed, what changes in the robot, hold and chance of completing the next skill? | Predicted differences agree with measured interventions and lead to better decisions than direct scoring or retrieval. |
| [Autonomous revision](#revision) | When outcomes change, should the robot retain its model, repair a prediction, revise what it measures or change execution? | A program chooses a repair without a supplied cause, verifies it on new draws and retains prior capability. |

**Illustrative episode.** Two learned grasps both carry the tab successfully. On a new rack the first grip leaves a finger beside a guide. The robot tests whether the old grip code already reveals the problem. If richer wrist evidence helps, it learns a new reader on prepared placements, rereads earlier pickups and forecasts the added detail for each candidate. On a fresh start that forecast can change the selected goal. The learned policies generate the movements throughout. Only a better executed choice under matched conditions supports the revision claim.

**How to use this specification.** Core requirements are binding. A *reference default* is an engineering choice made here to give the first implementation a reproducible path. Freeze its value in the run manifest before use. Changes require a new version and a matched comparison. A *conditional extension* stays disabled in Core. A *study parameter* depends on development evidence and must be registered before the relevant run can start. Only statements identified as historical results describe measured performance.

**Implementation entry points.** [Policy training and qualification](#policies) · [Action rollout](#dynamics) · [Automatic visual feedback](#feedback) · [Repair selection](#revision) · [Single-launch runner](#runner) · [Method sources](#extensions)

[1 · Research contract](#research) · [2 · Evidence](#evidence) · [3 · Architecture](#architecture) · [4 · Execution](#execution) · [5 · Data and labels](#data) · [6 · Model and losses](#model) · [7 · Training and planning](#training) · [8 · Development probes](#pilot) · [9 · Autonomous revision](#revision) · [10 · Experiments](#experiments) · [11 · Runner](#runner) · [12 · Implementation](#implementation) · [13 · Extensions](#extensions) · [14 · Release and provenance](#release)

<a id="research"></a>

## 1. Research contract

A Franka Panda moves a 90 × 24 × 12 mm keyed tab to a receiving fixture. Two grasps can both lift and arrive yet leave the fingers in different positions relative to the guides. The robot needs to anticipate that difference while it can still change its pickup. The registered protocol specifies the task, skills, sensors and permitted repairs. Learning determines which predicted consequences influence the choice.

| Question inherited from [the master](REVISEWAM_ARCHITECTURE_MASTER.md#s1) | Evidence required | What a weaker result supports |
|---|---|---|
| **RQ1 · What changes?** Can later placement experience teach the robot a useful new prediction from its old pickup archive? | Extra observed hand evidence improves placement prediction beyond a strong readout of the old code. The corresponding target can be read in archived trials and forecast on held-out starts. Retrospective training improves fresh first-choice seats with zero additional pickup training trials after the constraint arrives. | Better scoring alone supports reinterpretation. Better grip prediction alone supports forecasting. A revision of what to predict needs the entire chain. |
| **RQ2 · What is distinctive?** Does rolling out action-conditioned effects improve decisions? | Correct predictions of measured differences between actions and better executed choices than equally informed direct, retrieval, skill-composition and transition-removal controls. | If a direct predictor or memory matches the result, report that simpler explanation. Isolate the gain from a wider search separately. |
| **RQ3 · Can the robot decide what to revise?** | On blind streams let it retain the model, revise dynamics, reinterpret placement, repair an existing forecast or add a measurable distinction. Compare the selected intervention against alternatives from the same parent. Separately test selection when a motor repair competes. | An alarm shows detection. Automatic routing among prespecified repairs supports bounded autonomous revision. A change chosen by a researcher cannot establish this result. |

**What remains engineered.** The task order GRASP → CARRY → PLACE, permitted skill goals, sensor calibration, generic actuator limits, emergency stop and settlement window are specified. The policies learn the motion sequence within each skill, gripper timing and when to hand off. The learned dynamics predict the results of their actions. The planner can compare many goal-conditioned behaviors before contact. The system makes no claim of learning the task order or physics engine.

**Three distinct freezes.** The v1 parent stays immutable. The new policies are trainable during acquisition. Their selected checkpoints are immutable during the primary RQ1/RQ2 comparison and model-only RQ3 stream. An independently registered RQ3 execution study may update one policy from a fork, with its own data, recalibration and rollback. An accepted world-model revision can change the executed motion through the selected goal even while every policy weight stays identical.

**A failure of the strongest hypothesis is informative.** If the old code suffices, repair the scorer or the forecast and record which one worked. If no available action seats the tab, changing the ranking cannot rescue that menu. If the archive lacks the information, report the missing measurement. These outcomes end the corresponding claim without quietly replacing the experiment.

<a id="evidence"></a>

## 2. Historical evidence that fixes the design

The parent already [fits Base on A](training/world_model/train.py#L113), [learns the reader and scorer on B](training/world_model/train.py#L220) and [uses the frozen reader to supervise G on A](training/world_model/train.py#L341). Version 2 tests whether a **later change in the target itself** can be discovered and reused, and whether those learned transitions earn their place in the decision.

The [confirmation handoff](handoff/CONFIRMATION.md), [closed results](reports/revision-confirmation-20261213/README.md) and [deployed policy](training/revision_confirmation/policy.py) establish the following limits. These data are closed to v2 training, selection, threshold tuning and confirmation.

| Verified v1 observation | Consequence for v2 |
|---|---|
| 36 independent draws × 6 conditions × 3 repeats yielded 648 menus. Three actions each produced 1,944 executed alternatives. The three seeds scored 369 / 361 / 361 seats for v3 and 448 / 448 / 448 for gated retrieval. The paired mean gain was 13.01 percentage points, 95% interval 9.69–16.34. | Preserve the v1 reference. Seeds and repeats share physical evidence. Report the independent draw count. |
| Retrieval replaced the grip forecast on 66 of 216 starts. Every gain came through this route. Gated mean, historical reuse and practice-only ridge selected the same actions. All 317 protected wins per seed survived on this panel. | Condition the new forecast on memory. Include both memory substitution and simple means as explicit alternatives. Measure lost wins directly. |
| All 1,944 alternatives arrived. Removing only the final transport multiplier changed 0 of 216 choices per seed. This left the latent inputs to the fallback forecast intact. | Test transport probability, latent transitions and grip prediction separately. Never engineer a target drop rate to manufacture an effect. |
| Of 200 candidate misses, 143 had no observed winner in the three-action menu and 57 had an alternative that seated. Across all alternatives, 1,010 withheld release. Of 934 releases, 572 seated, 48 were partial and 314 failed otherwise. | Measure action coverage separately from decision error. Record release and conditional seating as distinct events. A released tab can still fail. |
| [IO 10 mm, +32 mm](reports/revision-selective-20261213/measured-vs-executed.csv) had 0/24 releases. The historical value near 0.878 was transport multiplied by the legacy placement score on a measured hand. | A new release head needs observable release labels. The old value cannot serve as its probability or calibration target. |
| [Phase 2C](reports/revision-isolation-20261213/README.md) found a related hold difference already visible to the existing reader. The [demo](reports/revision-confirmation-20261213/demo-check.json) appeared to miss and had no terminal grade. | Start with a credible old-code control. Video is evidence for inspection. Success requires an independent settled verdict. |

IO means the negative end has the inward guide. OI puts the inward guide at the positive end. Assigned preparation, stop gap and guide names are experimental bookkeeping. The policy sees the scene through its sensors.

<a id="architecture"></a>

## 3. Architecture and information flow

### 3.1 Learn the skills, learn their effects, then revise

```mermaid
flowchart TB
  subgraph acquire["1 · Acquire behavior before the new constraint"]
    T["Sensor-based demonstrations"] --> BC["Train GRASP, CARRY and PLACE"]
    BC --> O["Fresh learner executions and corrections"]
    O --> P["Qualify all three and seal policy bundle"]
  end
  subgraph learn["2 · Learn consequences under that bundle"]
    P --> A["Pool A · rack-free pickups and carries"]
    P --> B["Pool B · prepared holds and placements"]
    A --> F["GRASP and CARRY dynamics"]
    B --> Q["PLACE dynamics, reader R, fixture V and scorer Q"]
    Q -->|"frozen R"| R["Read old wrist records"]
    A --> R
    R --> G["Grip forecast G and prior context"]
    F --> G
  end
  subgraph act["3 · Plan and execute one attempt"]
    S["Current cameras, joints and goals"] --> X["Roll out actor commands in learned dynamics"]
    P --> X
    F --> X
    X --> J["Rank predicted transport, release and seat"]
    G --> J
    Q --> J
    J --> M["Seal goal and execute learned policies with live sensors"]
    P --> M
  end
  M --> L["Eligible sensor feedback and late visual judgment"]
  L --> U["Detect, compare repairs, verify or restore"]
  U -->|"verified bundle on a later episode"| X
  M --> E["Independent settled grading and report"]
```

The diagram shows the first fit and the direction of permitted evidence. The actor bundle includes encoders, motor heads, preprocessing and action bounds. In the return loop a committed version atomically replaces all affected components before the next episode. Independent grades have no return path. On confirmation, adaptation and memory writes are disabled. A pre-contact forecast may use a predicted future wrist representation. The actual future image becomes available only after the corresponding action.

### 3.2 The skill policies and the six research mechanisms

| Mechanism | Core implementation | Change authority |
|---|---|---|
| **Motor policies** | Three goal-conditioned policies produce arm and jaw targets and skill completion decisions from current observations. | Fit before A/B collection. Freeze together for model attribution. Test single-policy changes only in the execution study. |
| **Dynamics** | Predict short-horizon action effects and longer skill outcomes for GRASP, CARRY and PLACE. | Fit pickup/transport on A and placement on B. Freeze the original dynamics for RQ1. Expose isolated dynamics repair in RQ3. |
| **R and V** | R maps hand sensors to a continuous code. V maps the nest image to a fixture representation. Only R can relabel old pickups. | Freeze the four-coordinate core. Permit one four-coordinate extension with an independent sensor path. |
| **Q** | Estimate release and conditional seat after rolling out the learned PLACE policy from a grip code and fixture. | Fit on B. Compare Q-only and V+Q repair against changing the hand code. |
| **G and memory** | Forecast the hand code at lift and its change through carry. Prior sensor experience supplies context. | Fit only on eligible pickup records with frozen targets. No direct return of a retrieved hold in Core. |
| **Planner** | Compare the consequences of alternative goals using the learned actors. Seal a single pickup goal before contact. | The actor tracks that intent using live feedback. All competitors have equal authority and one attempt. |
| **Autonomous revision** | Detect discrepancies, compare repairs, validate, commit or roll back. | Update a declared subset of a versioned bundle between episodes. The independent grader has no vote. |

### 3.3 Reference task scope

Core starts at the calibrated right station with the existing guide layouts, tab, camera calibration, solver, friction settings and feedback timing. Use the approved station goal for rack-free carry. A new fixture, material, station or pose range requires its own geometry, visibility, controllability and evaluator checks. Fixture D, the proposed asymmetric bevel, remains a hypothesis. It becomes a test fixture only after evidence that the new constraint creates a useful contrast. Keep a pre-exposure checkpoint for any claim of transfer to an unseen fixture.

<a id="execution"></a>

## 4. Action, motion and observation interfaces

### 4.1 Continuous pickup goal

`PickupV2(x_g_mm, z_g_mm)` is the high-level intent given to the learned GRASP policy. It is distinct from the motor command sent at each tick. Both fields are finite real numbers. Reject invalid goals before conversion and log the requested goal, accepted goal and achieved sensor-derived pose separately. Use SI units at the controller boundary.

| Field | Core envelope | Meaning | Model input |
|---|---:|---|---|
| `x_g_mm` | [−12, +32] | Signed distance from the RGB-localized tab centre along its calibrated signed longitudinal axis | `(x_g_mm − 10) / 22` |
| `z_g_mm` | [13, 17] | Absolute commanded fingertip height in the original world/table frame | `(z_g_mm − 15) / 2` |

Define the target point by `pick_xy = tab_xy + 0.001 × x_g_mm × unit(tab_axis)` and `pick_z = 0.001 × z_g_mm` using RGB localization, the calibrated axis sign and yaw convention. This describes an intended contact region. No waypoint sequence follows from it. Measure actual goal tracking separately. A commanded height differs from eventual in-hand depth. The public carry goal is `(x_m, y_m, yaw_rad)`. The right nominal station is `(0.34, 0.115, 0)`. A visible nest or calibrated target is a sensor input. Hidden seat geometry is excluded. The v1 endpoint alone receives `x_g_mm / 32` at height 13.

The seven-command development order is `(−12,13), (+12,13), (+32,13), (0,13), (+22,13), (+12,17), (+32,17)` in mm. Keep this order for deterministic tie breaking. Randomize **execution** order independently in balanced blocks. A finite panel establishes behavior on that panel. A continuous optimization result requires executing the actual optimized commands.

### 4.2 Scripted demonstrations and regression baseline only

Preserve the table below to reproduce v1, collect **training demonstrations** in designated roles and measure a scripted reference. Its timings, slide, jaw schedule, wrist correction routine and release predicate **do not run inside the learned policies or their evaluation**. The task scheduler cannot call a teacher to finish a failure. The common simulation rates, sensor calibration, event measurements and post-withdrawal observation window apply to both tracks.

| Phase | Demonstrator or historical behavior |
|---|---|
| Reset | Preserve 120 Hz physics and 30 Hz control with four substeps per command. Save one synchronized start packet. Use that same localization for candidate selection and pickup execution. Keep the target sequence replay test distinct from a live reset test. |
| GRASP | Follow [execute_breakaway](outputs/mini-pilot-v2/breakaway.py). Approach at 110 mm, descend to the selected height, light close at **10.7 mm per finger**, slide 28 mm along the negative tab axis, clamp to **2 mm per finger**, lift toward 145 mm. Retain original interpolation, tolerances and early stops. |
| Lift | Measure lift success from gap in [18,30] mm and tip height ≥110 mm. After a valid lift estimate [held offset](outputs/mini-pilot-v2/held_offset.py) from the live wrist observation. A failed estimate can prevent carry. Record it. |
| CARRY | Follow [execute_carry](training/rack_skills.py#L320) using the measured correction, localized nest and rack direction. Retain 55 transit ticks, the closed jaw and 90 mm hover target. Arrival requires XY error ≤10 mm and measured gap in [18,30] mm. |
| PLACE | Only after arrival, call [execute_place](training/rack_skills.py#L360) with the same correction. Preserve descent, stall and deflection logic. The existing opening predicate requires tip height ≤24 mm, XY deflection ≤4.5 mm and gap ≥16 mm. Record the opening command and the measured response separately. |
| Withdraw | Use the correct release or hold branch. Skip PLACE after failed transport and preserve the defined safe withdrawal at actual XY. Settle for 45 control ticks with nine targets, seven arm targets and two jaw targets. Record final imagery after settlement. No retry. |

For matched v2 alternatives, use the same sealed localization and starting observation within each preparation. Each reset supplies its own subsequent feedback. Record incompatible resets and use the registered fault policy. The [legacy runner](training/fixture_b_zeroshot/scene_runner.py#L209) also localized a recaptured frame. Test legacy parity on identical streams. Report a comparison using recapture separately. Keep demonstration generation and execution in distinct processes.

### 4.3 Packet schema

Shapes below omit batch and candidate axes. `B` denotes batch, `N` candidates and `d` grip width. Store original lossless RGB at 1280 × 960, channel order RGB, `uint8`. For model crops, round fraction × dimension, take half-open bounds, resize by area to 128 × 128, convert to `float32` CHW in [0,1]. Record calibration, image and transform digests.

| Packet and timing | Fields and dimensions | Permitted consumer |
|---|---|---|
| `StartV2` before contact | Workspace pickup `[3,128,128]` from pixels `[260,260,620,620)`, start wrist from fractions `(0.15,0.30,0.85,0.90)`, nest crop of same shape, `q0[9]`, FK tip `[3]`, public carry goal `[3]` and synchronized past-only joint window | Pre-contact policy and planner. Rack-free A supplies no nest input to the upstream dynamics or G. |
| `ControlV2` each tick | Latest available workspace and wrist RGB, acquisition ticks, image ages, measured `q[9]` and five-row history, previous applied target, validity bits, active skill and legal goal. A stage-specific allowlist selects views. | Active actor and action-dynamics recorder. The planner can see this at reset only in the primary comparison. |
| `HandV2` at lift and arrival | Wrist crop `(0.30,0.32,0.70,0.56)`, `q_hist[5,9]`, `finger[4,5]`, FK tip and exposure tick. Separate validity for each checkpoint. | R, live actors after exposure, historical targets and permitted post-action diagnostics. |
| `MotionV2` during execution | Observation and availability times, raw proposed chunk, accepted prefix, applied nine-target vector, measured next joints, actor event and actual transition, limit/abort flags and provenance | Actuator, permitted target builder and replay. Never concatenate the future trajectory to `StartV2`. |
| `FeedbackV2` after events | Lift, carry started, arrival, PLACE started, opening event, observed jaw response, review status, settled visual outcome and availability times | Eligible training and revision roles only. |
| `GradeV2` after withdrawal and settlement | Independent terminal state, seat envelope, individual checks, grade, evaluator digest | Evaluator and post hoc diagnosis only. |

Each joint row contains seven arm angles in radians then left and right finger positions in metres. Retain the five consecutive rows ending **at** the wrist exposure. For rows 2 through 5, form `[left, right, left+right, left−previous_left, right−previous_right]`. Differences are metres per control tick. Reject discontinuities and future timestamps. A skipped stage has no target even if an image was captured for diagnosis.

The [old dataset](training/world_model/dataset.py) stored one lift row and four arrival rows in the original archive. Preserve its input convention for legacy comparisons. Either use a common single-snapshot comparison or prospectively collect the richer archive before exposing the downstream change. No repeated-row padding may masquerade as measured velocity.

For the nest, use [sensor localization](training/revision_sliding/sensors.py) and the [calibrated projection](training/fixture_b_zeroshot/scene_runner.py#L73) of a 160 × 104 mm region at 8.5 mm height, rectified to 384 × 256 pixels before resizing. Require a unique supported station within 35 mm. Reject ambiguous or unsupported starts. For each new fixture verify hand crops against background leakage and nest crops against pickup leakage. Use crossed holds, masked-background controls and shuffled evidence on development data.

<a id="policies"></a>

### 4.4 Required learned motor policies

**Execution contract.** A policy maps current sensor history and a permitted goal to actual commands. There are three independently testable actors, `πG`, `πC` and `πP`. Only one drives the joint interface at a time. The primary learned run contains no call to `execute_breakaway`, `execute_grasp`, `held_offset`, `execute_carry`, `execute_place`, a scripted waypoint queue or a teacher fallback. Keep the actuator position servo, hard joint bounds, sensor checks, emergency stop and a task-order supervisor. None may decide the normal path, speed, jaw schedule, release or withdrawal.

| Actor | Permitted conditioning | Behavior to learn | Handoff evidence |
|---|---|---|---|
| GRASP | Pickup workspace and wrist views, proprioception, calibrated tab frame inferred from RGB, normalized pickup goal | Approach, positioning, slide if useful, finger closure and lift | Actor terminates. Check measured lift and capture the real hand. |
| CARRY | Current wrist and joints, measured lift view and public destination. Keep upstream views comparable with rack-free A. | Maintain the grasp, transport, orient, compensate for a shifted hold and stop over the goal | Actor terminates. Check measured arrival and capture the real hand. |
| PLACE | Live wrist and workspace nest views, measured fingers, joints and calibrated destination | Align, descend, respond to obstruction, decide whether and when to open, then withdraw | Actor terminates. Record opening, withdrawal, settlement and separate visual and physical results. |

CARRY receives no hidden nest displacement or hand offset. The actor must infer compensation from observations. Use the same public goal transform for A and rack-present deployments. A fixture-dependent obstruction can change the outcome even with a common policy. Measure that transfer gap on separate development starts and report it. Never correct it with an assigned fixture label. The pre-contact planner has no access to the live lift or arrival packets in this table.

**Reference implementation.** Train a separate causal observation encoder and action head per skill. Share only explicitly frozen visual features. Use frozen DINOv2 patch context, a trainable spatial CNN for wrist detail, measured joints, forward kinematics (FK), frame ages and the last applied target. At reset, use the actual hold target of the robot. Encode the current and previous three control observations with a small temporal network into `b_t[64]`. Retain a valid-history mask and reset at a skill boundary. The new actor starts with a synchronized boundary image and measured joint history. No recurrent state from an unrelated episode survives. Supply the goal to the decoder separately so all candidate goals share the same reset embedding. GRASP receives the requested contact point and orientation from the public pickup frame. CARRY and PLACE receive the public destination. The action head uses a 128-unit hidden layer and predicts a short action sequence and an event distribution per step.

| Interface | Reference default |
|---|---|
| Control | Physics 120 Hz, targets at 30 Hz. Read joints each tick. Request RGB every third control tick and at each skill boundary. Reuse only the latest completed image, with age. Wait for the reset or boundary packet before the next action. Keep simulations paused during inference when needed and disclose any slowdown. |
| Policy output | `actions[B,8,8]` and `events[B,8,3]`. Each of eight future rows contains seven arm target deltas in radians relative to the measured joints at the start of the chunk, plus one absolute per-finger jaw target in metres. Events are continue, finish or abort. |
| Applied command | Decode the first row to `[q_t[:7] + Δq, jaw, jaw]`. Enforce the [Panda joint ranges and 0–0.040 m jaw range](training/rack_skills.py#L34) plus registered per-tick slew limits. Emit nine position targets. Record requested and applied values separately. |
| Feedback | Apply one row, observe the result, then predict again. Discard unused rows. The other seven supervise near-term intent and can be evaluated as a separate action-chunk execution ablation. Use identical update rates in all primary comparisons. |
| Timing faults | Declare maximum image age, target deadline, timeout per skill, admissible limit interventions and total episode horizon. On invalid, nonfinite, stale or persistently saturated output, stop and record the failure. Never switch to a script to complete the motion. |

The selected GRASP goal can affect every subsequent motor action. Neither an elapsed-time index nor a replayed trajectory may substitute for current evidence. Require a fresh observation after every issued command. A fixed clock may enforce a timeout. It cannot close the gripper or initiate descent.

**Handoffs.** Read the event for the first predicted row. Choose the largest event logit, breaking ties in the order abort, finish, continue. An abort prevents dispatch. Finish requests a transition after the row has executed. Require a confirmed lift before CARRY and a confirmed arrival before PLACE. A failed check ends that attempt. Reuse the lift gap and tip-height test in Section 4.2 for L. For A use the measured gap in [18,30] mm, hover height within the declared band around 90 mm and the estimated held-tab centre within 10 mm of the public goal. Use a separately pinned wrist/FK measurement on the boundary image for that centre. This changes the historical arrival definition, which compares the tip to a scripted target. Report both definitions on a disjoint calibration panel. Use the same new event definition in every learned comparison. Validate its availability and repeatability on held-out sensor records. Route its output only to the event checker after finish. It supplies no motion correction. A missing measurement is unknown and blocks handoff. Report the sensor proxy and its audit separately from actual seating.

In learned PLACE record the first opening request after entry from the actor’s jaw trace using a preregistered crossing of the opening threshold. The reference crossing is from a closed measured gap to a requested total gap ≥45 mm after arrival. An early opening is logged even if badly aligned. The measured response determines the release label in Section 5.3. Require withdrawal by the actor before crediting a completed placement. After termination, hold the last applied nine-target vector for the 45-tick evaluation window. This hold supplies no new motion plan. A timeout, assistance or reset cannot earn success. Preserve raw grader results and termination status separately. Emergency handling is logged outside the task trajectory.

### 4.5 How the policies learn

1. **Record demonstrations on old tasks.** Run the sensor-driven demonstrators on designated training resets, varying starts, public goals and supported pickup intents. Expose the same camera schedule and action bounds as the learners. For every tick save the packet available before movement, the exact target sent, next measured packet, skill, event, intervention source and time. The [historical tap](training/revision_confirmation/record.py) shows how targets differ from measured joints. Its closed records are excluded. A target trace without the matching live observations is insufficient for visual imitation.
2. **Train by supervised imitation.** Use observed expert-issued targets as labels. For a chunk beginning at t, subtract the same measured `q_t[:7]` from each future arm target. Encode jaw targets once. Build finish labels at actual skill endings and abort labels only for explicitly logged abort decisions. A drop alone is no expert instruction to abort earlier. Mask padding, missing targets and every row beyond the current skill. Fit scales on the policy training groups only.
3. **Collect learner-induced states.** Execute without teacher intervention on fresh training resets. Practice CARRY from actual learned GRASP outcomes and PLACE from learned arrivals as well as deliberately prepared valid holds. Request a sensor-only correction on training states only if the demonstrator has a valid continuation from that observation. Store its proposed action separately from the action that actually ran. Never splice an imagined recovery into the dynamics labels. If a scripted routine cannot resume there, record the gap or acquire a new valid recovery demonstration. Do not restart it from the beginning inside that state.
4. **Refit within a fixed allocation.** Aggregate valid corrections and original demonstrations, stratify by skill and failure mode and refit within the registered round and interaction caps. A one-step correction labels only one row. Retain valid prefix examples even if a later skill fails. Exclude known erroneous teacher actions from positive imitation using a prespecified observable rubric. Keep every physical attempt and its provenance. Learner actions cannot become expert labels by default.
5. **Select, qualify and freeze.** Select each checkpoint on disjoint validation data and then test the combined bundle once on fresh qualification draws. Use a sealed, balanced schedule of assigned pickup goals so this test needs no trained planner. Count assisted starts separately and exclude them from the unaided arm. Demonstrate the complete sequence without the teacher being loadable. Freeze preprocessing, image cadence, event decoders, action ranges, skill weights and actuator interface. Only then generate the old policy’s A and B experience for the primary revision experiment.

For skill j, let `m` denote valid demonstrated action rows, `e` valid event rows and `ρ` the elementwise smooth L1 loss on scaled targets. Each mean uses its own mask.

$$
\mathcal L_{\pi_j} =
\operatorname{mean}_{m}\!\left[
  \operatorname{mean}_{1:7}\rho(\hat u^{arm}-u^{arm})
  +\lambda_g \rho(\hat u^{jaw}-u^{jaw})\right]
+\lambda_e\operatorname{mean}_{e}\mathrm{CE}(\hat d,d).
$$

Balance chunks across episodes so long stalls do not dominate. Specify event weighting, loss weights, optimizer, update caps and selection metric in the run manifest. Compare an observation-conditioned single-step policy, the chunk-trained policy and the policy after corrective data at equal interaction cost. This acquisition stage learns control by imitation. Claims of autonomous improvement beyond the demonstrator require measured gains from the separate execution study.

### 4.6 When a skill counts as learned

Use independent old-task draws with actual observations. For each actor report task completion, tracking, unintended openings, timeouts, limit interventions, held-out imitation error and response to paired sensor perturbations. Compare the learned actor against the scripted reference, an observation-blind time-indexed replay and a comparator with its relevant sensory input removed. Perturb starts or holds physically while keeping the goal fixed. Examine the resulting action change and physical effect. Merely reacting to shuffled pixels cannot establish useful feedback.

| Qualification | Required evidence before admitting the learned bundle |
|---|---|
| GRASP | Vary pickup intents on matched starts. Verify commanded differences produce correctly directed differences in measured contact position and hold, with sufficient lift success. A policy that ignores the goal cannot support candidate planning. |
| CARRY | Vary observed starting holds at a common goal. Report arrivals given a lift, losses, drift, hover error and transport time. Include holds produced by the learned predecessor. |
| PLACE | Use matched prepared holds and naturally reached arrivals. Report openings, withheld releases, first-attempt seats and withdrawal. A scripted release decision disqualifies this row. |
| Chained execution | Run reset through settlement with all three learned actors. Require a registered lower bound on old-task visual success, eligible handoffs, sensor coverage and nontrivial variation across candidate effects. Log zero scripted task actions, including recoveries. Report independent physical scores after sealing. |

Set per-skill thresholds, minimum eligible counts, protected margins, paired comparison rules and confidence method before opening qualification. Gate only on permitted sensor evidence. A failed actor blocks the learned-system claim. No scripted substitution can pass that gate. This also defines the baseline that revision must improve.

<a id="data"></a>

## 5. Data, supervision and isolation

### 5.1 The two archives

**Skill acquisition comes first.** The training demonstrations and corrective rollouts are their own dataset, restricted to old-task conditions. They cannot be mixed with the primary archives, policy qualification or final tests. Software, role and payload hashes separate `teacher`, `learner` and `assisted` actions. Preserve the physical source even for identical target vectors.

**Pool A holds earlier pickup experience.** Run the qualified GRASP and CARRY actors rack-free under a registered distribution of pickup and carry goals, including repeated interventions from matched starts. Preserve start images, issued and applied commands, continuous control packets, full wrist evidence, histories, outcomes and masks, including failures. Record enough raw evidence for a future reader. Seal the archive, acquisition policy bundle, preprocessing, membership and cutoff before introducing the new requirement to the learner. Report support for both goal and actual action. No placement label is available in A.

**Pool B teaches what matters at placement.** Prepare varied holds independently of the pre-contact predictor. Execute the same frozen learned PLACE actor used in the full chain. Record arrival hand, legal nest view, live actor inputs, applied actions, opening and withdrawal evidence and blind settled visual grade. Cross holds with fixtures. Include naturally reached holds from a disjoint preparation allocation to check coverage. Charge every preparation and review. A preparatory script is allowed only outside the scored skill interval in a declared prepared-hold study. Record that assistance, exclude preparation motion from the learned control claim and never count such a placement as an autonomous end-to-end seat. No B preparation label or upstream trajectory enters G.

Split B into previously available `B_old` and later constraint `B_new`. After the new constraint appears, the primary RQ1 arm may train on new **placement** examples and reread old A sensors. It gets **zero new upstream pickup training examples**. Count new prepared placements, new test executions and old archived pickups separately. Later practice belongs to a different comparison.

The sole learned transfer from B into the primary A forecast fit is a versioned **frozen R** applied to A hand evidence. Q and V are used at planning time. No fixture bank, placement gradients, teacher utility, current rack outcomes or selection by scores crosses into that fit. Changing R invalidates dependent code caches, memory values, residuals and normalizers. Rebuild affected artifacts from eligible raw records.

### 5.2 Visibility and feedback

| Boundary | Allowed | Isolated |
|---|---|---|
| Setup and scheduling | Assigned geometry, seeds, guide and support placement, materials, randomized ordering | No path from those values or identifying filenames into the policy, calibration, memory or revision selector. |
| Pre-contact | Current `StartV2`, candidate action, past authorized context, frozen weights, camera calibration and robot kinematics | No current hand observations, hidden fixture parameters, true stop clearance, friction, IDs or later images. |
| Execution | Present and past permitted RGB and joints, published goal, active actor outputs, bounded actuator response and skill events | No teacher, hidden pose, collision pair, impulse, hidden contact state, success flag or future action trace. |
| Learning and revision | Eligible timestamped sensor packets, derived labels, permitted blind visual outcomes and immutable historical reader targets | No PhysX verdict in training, filtering, reward, model choice, stopping thresholds, practice selection, repair selection or promotion. |
| Independent scoring and diagnosis | Post-run geometry, dynamics, contact diagnostics, hidden shift tags, settled state and sealed decisions | No reverse channel to active learning. Diagnostics may invalidate an experiment or identify a fault. They cannot choose a better action or model. |

The historical three-second PLACE tracking signal stays **diagnostic only**. Exclude it as a feature, target, alarm, gate or reward. In the [24-run trace](reports/revision-io-step90-20261213/primary.csv) even the largest error was 1.005 mm, below the proposed 1.5 mm cutoff. Contemporaneous RGB and joint readings remain valid throughout the trajectory. Never expose a special tick-90 flag, computed diagnostic series or historical threshold to a learned component. [Cube contact logging](sim/contacts.py) cannot supply a measured six-axis wrist wrench for this task.

Enforce isolation by process and schema. The simulator produces minimal sensor packets. A separate broker assigns opaque join keys outside tensors. The policy receives typed arrays and a read-only bundle. It cannot open raw trial directories. Fitters receive allowlisted role views. The grader alone reads terminal state. Deny unknown fields, wrong shapes, nonfinite values, out-of-order timestamps, future rows and inconsistent hashes. Change hidden metadata and evaluator files while holding legal sensors fixed in boundary tests. Predictions, training inputs, support selection and repair decisions must replay unchanged.

### 5.3 Events and labels

Use the chain `L → C → A → U → S` for sensor-observed lift, carry started, arrival, release and successful visual completion. `A` as an event means arrival. Pool A always denotes the archive. Log PLACE start separately. The release head conditions on arrival and includes a known refusal, abort without opening or skipped PLACE after valid arrival as a zero. Record a missing observation or infrastructure interruption as unknown. Preserve stage events even when the overall task fails.

* Keep `open_commanded` and `jaw_open_observed`. For a learned policy derive the command from the issued jaw targets under Section 4.4. For the baseline keep the explicit controller event. Require corroboration from the measured total gap ≥45 mm after the opening command. Log whether the jaws remained open through withdrawal. A known completed hold branch with closed jaws is zero. Contradictory or missing evidence is unknown for fitting and triggers a sensor audit. The event is a release proxy.
* Estimate `S` on corroborated releases. A known task abort or failure to withdraw after release is a completion failure. For a completed withdrawal use a blind judgment on settled RGB views, with no policy identity, metadata, scores or physical grades. Use `seated`, `missed` or `unknown`. Map confirmed partial seats to a miss. Preserve the raw visual grade separately from the completion label. An unavailable review cannot erase a known failure or manufacture a success.
* The unconditional placement target `Y` is zero for a known withheld release, or the visual seat label after a known release. The conditional seat target is **missing** for withheld release. Known earlier task failures count as zero for end-to-end success. Unknown labels receive no fabricated target. Publish unknowns, exclusions, denominators and worst/best-case bounds. If missing evidence could determine a gate, return insufficient evidence.
* Distinguish missed lift, suspected slip or loss, correction failure, carry failure, descent stall, withheld opening, released miss, partial seat, sensor error and infrastructure interruption. Keep raw events alongside any inferred cause. Encoder criteria alone cannot identify a true drop.

<a id="feedback"></a>

### 5.4 Automated feedback without a human in the loop

The [existing review utility](outputs/full-pool-collection-v2/review.py) builds panels and imports decisions. The [48-example placement study](reports/revision-placement-20261212/README.md#L58) used a single assistant to grade anonymous images. That establishes a precedent for external visual judgments. It does not establish reliability on new fixtures. **No person must label episodes or approve each revision.**

Implement a separate `SettledRGBJudge` interface. Its only inputs are anonymized, post-withdrawal RGB views from the fixed review cameras. Its outputs are `seated | missed | unknown`, a reason, version and image digests. An automated visual reviewer or a local classifier can implement this interface. Pin the model, view geometry, preprocessing, rubric, decoding and calibration. Log immutable responses for replay. Keep the judge independent of R, V, Q, G and policy identity. It cannot inspect trial metadata, physical grades or candidate scores. No new images leave the local system by default.

Qualify the judge on disjoint blind visual reviews before admitting a live feedback run. Report confusion, false seats, missed seats, unknown rate and coverage by fixture and failure mode. Include perches, occlusions and unseen layouts. Freeze acceptance limits before opening judge validation. Use sealed reviews directly for already labeled offline records. A declared `unknown` masks that target and the run continues within budget. Missing required coverage closes the affected claim. A missing judge or corrupted receipt is an infrastructure fault. A resumable offline import may enter `WAIT_LABELS`. Unattended mode refuses a plan requiring an unavailable reviewer before spending trials. The final physical grade remains separate.

### 5.5 Roles and chronology

Assign roles before acquisition. The split unit contains a physical parent reset and its descendants, repeated commands, paired layouts, rerenders and reused localization. Keep correlated sessions in one partition. Audit overlapping jitter vectors, parent IDs, scene lineage, raw image and crop digests against v1 and across v2. Resolve accidental duplicates before admitting a split. Identical public calibration constants are shared. An opaque ID is for joining only.

| Role family | Permitted use |
|---|---|
| `demo_fit`, `actor_rollin_fit`, `actor_valid`, `actor_qualify` | Old-task expert examples, learner states with permissible corrections, checkpoint selection and a separate one-time full-policy qualification. Group all windows and interventions from one physical lineage. |
| `dev_action`, `dev_hand` | Two one-time development probes under the qualified actors. Never confirmation. |
| `dynamics_intervene` | Separate randomized sensor-only action contrasts for testing dynamics. Seal before use. Keep all branches of a start together. |
| `judge_fit`, `judge_valid` | Fit and qualify the independent visual judge for unattended feedback. |
| `A_fit`, `A_valid`, `B_old_fit`, `B_old_valid`, `B_new_fit`, `B_new_valid` | Within-pool fits and held-out validation. Fit preprocessing on training groups only. |
| `select` | Compare eligible offline models and freeze the study candidates under the registered selection rule. |
| `practice`, `monitor` | Additional rack-free practice only where budgeted, then chronological predictions and alarms. Never insert monitoring records into a fixed evaluation bank. |
| `repair_fit[r]`, `repair_select[r]`, `repair_verify[r]` | New, disjoint allocations for round r. Separate new-condition and protected checks. Only fit may change weights. Reserve disjoint correction and dependent-model refit subsets inside fit for execution repairs. |
| `confirm_new`, `confirm_protected` | One final paired evaluation for each registered suite. No tuning, memory writes or subsequent training. |
| `audit_only` | Historical closures, hidden scoring and fault investigation. No admission as learning data. |

Use different draws across suites unless a single joint comparison and its dependence were registered. Memory is read from explicitly authorized **prior** fit or practice groups. A held-out query cannot retrieve itself, siblings, its session, a future trial or another evaluation query. The sealed learning program can carry past model versions forward. Verification examples never become support examples.

<a id="model"></a>

## 6. Model architecture and losses

### 6.1 Tensors and encoders

The required public interfaces below use `float32` for network tensors and Boolean masks. Leading axes are `[B]` for observations and `[B,N]` for candidate-specific outputs. Broadcast a start once across candidates. Keep a separate axis for repeated physical runs.

| Module | Input | Output |
|---|---|---|
| `SkillActor[j]` | Causal control history and legal goal | Live embedding `b[64]`, chunk `[8,8]` and event logits `[8,3]` |
| `ActionDynamics[j]` | Actor embedding, measured or predicted joints, previous target, applied nine-target command and public goal | Predicted next embedding, joints, FK tip, gap, event and validity predictions |
| `BaseWorldModelV2` | Pickup observation, goal `a[2]`, carry goal `g[3]` and imagined GRASP and CARRY command sequences | `z0, zL, zA` each 64, lift, carry-start and arrival logits, per-stage tip `[3]` and gap `[1]` |
| `ExpandableGripReader` | Hand RGB, finger history and hand patch features | `c = [c0]` or `[c0,c1]`, width `d = 4 + 4K` for `K ∈ {0,1}` |
| `FixtureEncoderV2` | Rectified nest RGB only | `v[32]` in Core |
| `PlacementDynamics` and `FactoredScorer` | `c[d], v[32]` and the frozen PLACE actor with its dynamics | Predicted PLACE start state, rollout features, opening and conditional completion logits, calibrated probabilities and product |
| `EpisodicMemoryBank` | Frozen start key, action, goal, authorized support versions | Stage-specific context, support distance, validity and donor receipt |
| `GripForecasterV2` | Predicted Base states, permitted start features, action, goal and context | `cL_hat[d], delta_hat[d], cA_hat[d]` per action |
| `CorePlanner` | Candidate goals, learned motor predictions, survival and placement outputs | Per-candidate trace, selected index and committed pickup goal |

**Vision.** Retain frozen DINOv2 ViT-S/14 for start features and memory. Match [the pinned extractor](training/revision_encoders/features.py) including the checkpoint digest, 224 px bicubic resizing, clipping, ImageNet normalization and normalized patch tokens. Reshape 256 tokens × 384 to a 16 × 16 grid and average each 4 × 4 tile to produce 16 tokens × 384 per view. For retrieval, flatten in the [reference channel-first order](training/revision_adaptation/adapters.py), L2-normalize each view in float64, concatenate workspace and start wrist, then divide by √2. Reject a zero norm. The result is a **12,288-dimensional unit key**. A change of precision or pooling creates a new metric requiring calibration. Core has no trainable dense projection of this key.

Preserve the spatial CNN, coordinate channels and spatial soft-argmax for fine wrist and fixture detail. DINOv2 supplements these features. Reference default for a new reader path is 48 spatial features, a 20→24 finger projection and 32 projected features from a spatially weighted mean of the frozen hand tokens. Concatenate 104 features and map through a 128-unit SiLU layer to four coordinates. Give the extension its own parameters back to the measured inputs. The frozen patch extractor can be shared. Preserve archived raw RGB even when tokens are cached.

<a id="dynamics"></a>

### 6.2 Learned dynamics at two time scales

The decision must depend on predicted effects of **commands the learned policies would issue**. Train one short-step dynamics model `D_j` per skill and longer-horizon models for handoffs. Short steps expose how the scene and robot respond to an arm or jaw command. The longer models cover the rest of a feedback-controlled skill without hundreds of imagined camera frames. Both are required in the primary planner. A direct endpoint model remains a control.

**State and action.** Let `b_t = E_j(history)` be the 64-dimensional output of the frozen observation encoder used by actor j. The actor decoder `H_j` reads this vector and its goal `g_j`. The rollout state `x_t` also contains measured or predicted joints `q_t[9]`, previous applied target `[9]` and current frame age. Supply all required past context inside the causal embedding or these explicit fields. No decoder may read a future frame, hidden teacher state or undeclared side input. Use the same decoder weights, deterministic event rule and actuator transform `B` for imagination and execution. Denote the complete public GRASP goal, including the fixed sensor-derived frame, by `a` when the frame is implicit. Set the first simulated control packet equal to the sealed reset packet.

$$
(\Delta_t,d_t)=H_j(b_t,g_j)_{1},\qquad
u_t=B(q_t,u_{t-1},\Delta_t),\qquad
\hat x_{t+1}=D_j(x_t,u_t,g_j).
$$

Here `Δ_t` names the first row of the eight-row prediction, including the absolute jaw target. The transform produces the **applied** nine-target vector. At execution replace the prediction with the next measured packet and re-encode it. No predicted sensor can overwrite a real observation. At planning time iterate on predicted states. Enforce frame-age progression from the declared sampling schedule. Abort branches are absorbing. A proposed finish closes the short rollout after its issued command. Record predicted completion separately from the sensor checks used during execution.

**How long to imagine.** Reference default `Roll_j` unrolls three 30 Hz commands, re-decoding after each predicted step. For each branch keep the entered states, commands, events, valid prefix and last state. Use zero padding with masks after termination. A learned endpoint network `F_j` consumes the initial state, goal and this prefix to predict the remaining closed-loop effect under the registered actor. Train it on actual complete skill executions, including short and failed ones. At inference its input is always the imagined prefix. Never substitute the true duration, command sequence or contact point. Report precisely how many commands are simulated and what remainder is summarized. Measure when alternative goals first lead to distinguishable issued commands. If the short prefixes are identical, the longer goal-conditioned model may still help. Attribute no advantage to local imagination without an independent removal test. Freeze rollout depth before testing.

**GRASP and CARRY.** Let `o` denote legal start evidence, `a` the normalized pickup goal, and `g` the public carry goal. The GRASP decoder can use the same calibrated pickup frame held at reset. The actual CARRY decoder begins from fresh lift evidence. Its imagined counterpart begins from the predicted handoff.

$$
\begin{aligned}
x_0 &= E_{\rm start}(o), & W_G &= \operatorname{Roll}_G(x_0,a),\\
(\hat x_L,\ p_L,\ p_C)&=F_G(x_0,a,W_G,g), &
W_C &= \operatorname{Roll}_C(\hat x_L,g),\\
(\hat z_A,\ p_A)&=F_C(\hat x_L,g,W_C).
\end{aligned}
$$

`xL_hat` predicts the initial CARRY embedding and joint/target context after reset of the actor history. Match it against the **CARRY** encoder at the true lift boundary. Define `z0` and `zL_hat` as learned 64-dimensional readouts of the start and predicted lift, and `zA_hat` as the predicted 64-dimensional arrival feature. Use eight groups of eight softmax-normalized entries for these Base readouts as in [the parent](training/world_model/models.py#L116). Train the arrival feature against a separate sensor encoding of the A hand, proprioception and FK. No nest input is needed for this target. Preserve a gradient path through measured tip and gap reconstruction or inverse losses and stop gradients on the comparison target. Keep the actuator embedding distinct from a normalized Base readout. The forecast in Section 6.4 consumes these predicted Base features.

Estimate `pL = P(L given o,a)`, `pC = P(C given L,o,a,g)` and `pA = P(A given C,L,o,a,g)`. Use a constant carry-start factor only under a guaranteed handoff contract. Flag single-class training folds, use a declared constant for unsupported heads and withhold any discrimination claim there. Reference default for step and endpoint networks is a two-layer 128-unit SiLU MLP with separate output heads. The ordered prefix is flattened with event masks. No correct transition is inferred solely from latent dimension or command sensitivity.

**PLACE.** On B, fit an initializer `I_P` from hand and nest codes to the entry state of the actual PLACE actor, including predicted joints and previous command. Use the frozen PLACE encoder and observed boundary state as stopped training targets. Reconstruct them from `(c,v)` for scoring even when evaluating a measured hand. The true PLACE entry packet is available to the executing actor only. For the fixed destination include the public goal as a constant. A changed goal must be explicit in all matched arms.

$$
\hat x_P=I_P(c_A,v),\qquad
W_P=\operatorname{Roll}_P(\hat x_P,g),\qquad
\hat z_P=F_P(\hat x_P,W_P,g),\qquad
(u,s)=Q_{\rm heads}(c_A,v,\hat z_P).
$$

Here `F_P` predicts a 64-dimensional summary of the descent, opening and withdrawal under the frozen policy. Train with measured endpoint wrist features, FK tip displacement, finger gap and withdrawal status wherever valid, plus the two outcome losses below. Preserve distinct withheld, released and interrupted branches. Use a measured entry state only in a separately labeled diagnostic. The composite `Q(c,v)` denotes this entire placement computation. Decode `D_P` and the endpoint using the predicted PLACE entry state during scoring. At training time block auxiliary joint, sensor and entry reconstruction gradients into R and V for the primary target-discovery comparison. Only permitted outcome losses and the declared representation regularizers shape the reader. Keep an equal-budget old-code control with the identical auxiliary targets. It cannot inspect pickup identity or raw arrival pixels outside R. A direct factored Q without `I_P, D_P, F_P` is the essential simpler control. If the compact hand state cannot predict useful PLACE effects, report that limit.

**Losses and rollout training.** Train `D_G,D_C` and the upstream summaries on A, and `D_P,I_P,F_P` and Q on B. Keep all actor parameters frozen. Fit one-step losses on the command that actually drove the servo. Train multi-step state prediction first by replaying recorded actions and then by unrolling the frozen actor on eligible on-policy starts. Use the recorded future as a per-step target only while applied actions agree under the declared tolerance. Once commands diverge, retain the on-policy endpoint objective for the **same initial condition, actor and goal**. Never treat an unexecuted alternative as observed. A correction from the teacher is an imitation target, never a transition unless executed. Keep acts of intervention separate from actor-only endpoints.

$$
\mathcal L_{\rm dyn}=\sum_j\sum_{h=1}^{H}\omega_h
\left[\lambda_b\,\overline{\ell}_{b,j,h}+
\lambda_q\,\overline{\ell}_{q,j,h}+
\lambda_f\,\overline{\ell}_{{\rm tip,gap},j,h}+
\lambda_d\,\overline{\ell}_{{\rm event},j,h}\right]
+\mathcal L_{\rm handoff}+\mathcal L_{\rm outcome}.
$$

Each bar is a separately masked mean. Use normalized regression for measured changes, cross-entropy for observed events, handoff-state regression and the event losses below. A latent or joint target at the next tick requires that a command was issued and a valid successor was actually observed. No loss crosses an abort, reset or unrelated stage. Train the next actor’s entry state at a successful handoff as its own boundary target. Optionally recover actions from observed before/after states to check sensitivity. Exclude commands from inverse inputs and compare with a prior. A constant carry goal supplies no inverse-goal contrast.

**Intervention check.** On reserved sensor-only development draws, branch at matched legal observations. Vary a bounded arm or jaw target within registered support and record the actual resulting trajectory under the same continuation policy. Compare signs and magnitudes of joint, wrist, gap and endpoint differences against predictions, a persistence model and a model that ignores actions. Include interventions within each skill, not just different pickup goals. Log any divergence in reset or observation matching. Unsupported alternatives are unknown. A commanded target being recoverable from the code is insufficient without measured predictive value.

| Loss | Eligibility |
|---|---|
| Lift BCE | Attempted grasp with known L, including failed grasps. |
| Carry-start BCE | Confirmed lift with known start status. An observed failure to begin carry is a negative. |
| Arrival BCE | Executed carry with known arrival status, **including failed carries as negatives**. An unexecuted carry has no arrival target. |
| Latent, FK tip, gap and inverse losses | Stage actually executed and each required measurement valid. A measured failed endpoint may teach dynamics. No missing endpoint may enter a loss. |
| Lift and arrival grip losses | Lift target requires successful lift and valid hand evidence. Arrival target requires successful arrival and valid hand evidence. A carry difference requires both. |
| PLACE dynamics | PLACE executed, measured successor or endpoint valid for that term. For `I_P` use a valid entry packet. Never condition planning on a measured future start. |
| Release and seat BCE | Known release status after arrival under the defined policy. Conditional completion requires release and either known downstream task failure or a valid blind grade. |

For each term compute the mean over its own eligible examples, then apply its declared weight. Empty terms are skipped and counted. Report empty support at both batch and split level. Never silently train a required head on zero examples. Use BCE with logits for binary events and mean squared error on training-standardized continuous targets as the reference default. Freeze scales, loss weights, optimizer, learning rates, schedules, update caps, checkpoint criterion and calibration split in the training manifest. Test flat state collapse, command-prior inverse performance and predicted versus measured changes under paired interventions. A latent that encodes the command without predicting the physical consequence fails the latter test.

### 6.3 R, V and Q learn what matters

1. Fit `R0, V0, Q0` on `B_old_fit` at **K=0**. Train on measured arrival hands. The code is continuous. There is no vector quantizer. Freeze the four coordinates, all upstream layers, running statistics and preprocessing. Check both old outputs and parameter digests.
2. On `B_new_fit` compare a recalibrated or refitted scorer on frozen codes, a fixture-plus-scorer update, and **K=1**. Append `c1 = R_ext(hand)` using its independent sensor path. Supply the same fixture training, regularization search and update budget to matched controls. Keep V fixed when isolating the hand extension. Check whether lift images fall within the reader’s usable domain before supervising lift predictions.
3. Initialize the wider scorer to preserve old logits by zeroing every new input path and copying the old computation. Test this equality before updates. Penalize cross-covariance of standardized old and new codes and discourage constant new features. Report rank, variance, repeat stability and conditional predictive value. Such penalties encourage complementary features without proving independence. If using HSIC, freeze a separately validated, nonconstant background encoder and test genuine hand evidence across crossed backgrounds.
4. Use the composite placement predictor in Section 6.2, with a 128-unit joint trunk and two scalar heads. Freeze the PLACE motor network and step model for primary reader comparisons. Match the initializer and endpoint fitting budget for old-code and extension arms. Zero new columns in the initializer as well as the head when widening. Freeze the whole selected downstream bundle before applying R to A. Never backpropagate a placement loss through a motor-policy update in this comparison.

With `u` and `s` the two Q outputs after sigmoid and any separately held-out calibration,

$$
u=P(U=1\mid A,c_A,v),\qquad s=P(S=1\mid U=1,A,c_A,v),\qquad q=u\,s.
$$

Minimize masked release BCE plus masked conditional seat BCE. A preference ablation may compare comparable holds using `log u + log s` with stable log-sigmoid arithmetic and the known unconditional outcome `Y`. Never sum logits. For example, probabilities (0.99, 0.10) give 0.099 joint success, below 0.49 for (0.70, 0.70). Report release, conditional seat and joint calibration separately. An unobserved counterfactual seat following a withheld release supplies no conditional target.

### 6.4 G forecasts hand state from old experience

With R frozen, assign observed codes to valid archive checkpoints. Use the same reader and coordinate convention for lift and arrival. For each valid pair set `Δ* = R(hA) − R(hL)`. Predict

$$
\hat c_L=G_L(z_0,\hat z_L,f(o),a,g,\eta_L),\quad
\widehat{\Delta}=G_C(\hat z_L,\hat z_A,\hat c_L,a,g,\eta_C),\quad
\hat c_A=\hat c_L+\widehat{\Delta}.
$$

Here `f(o)` is a compact start feature from the two frozen visual views. The reference default concatenates two 384-dimensional spatial means and projects them to 64 features. Use a separate 128-unit hidden layer for each G stage. Optimize masked standardized errors for lift code, carry difference and reconstructed arrival code. The inputs to the second stage during primary training and inference use **predicted** lift state. A measured-lift substitution is a separately named diagnostic. The forecaster must remain executable when all current post-contact files are absent.

For K=1 freeze the existing four-coordinate forecast path. Append parallel outputs for the four new coordinates. Recompute their targets on the very same A records. Compare against capacity-matched and shuffled controls. Keep coordinate scaling consistent across both checkpoints when taking differences, then invert scaling before Q. Report arrival errors on successful carries and transport errors over all attempts. A lower code loss alone cannot promote the model.

### 6.5 Memory conditions the forecast

Maintain an immutable, typed support bank per version. Each entry stores the start key, normalized command, public goal, valid observed codes, stage masks, prior predictions, reader and prior digests, time and lineage. Exclude outcomes and hidden regime identities. Compute residuals against a frozen prior trained on disjoint records or out-of-fold predictions. Never measure a support surprise using a model fitted to that same target.

Reference default for authorized entries sharing the goal uses a Gaussian kernel. For query key `k` and normalized command `a`,

$$
d_i^2=\frac{\lVert k-k_i\rVert^2}{b_k^2}+
      \frac{\lVert a-a_i\rVert^2}{b_a^2},\qquad
w_i=\frac{\exp(-d_i^2/2)}{\sum_j\exp(-d_j^2/2)} .
$$

Use positive, fit-only bandwidths. Compute weights stably within each eligible stage. Supply weighted residuals, nearest distance, effective count `1 / sum(w²)` and a validity bit to G. Empty memory returns zeros and a false bit. Fit a context correction on top of the frozen empty-context prior. Multiply that correction by the validity bit, so an empty bank reproduces the prior exactly. The prior retains its own predicted lift when computing its uncorrected carry baseline. Never replace `cA_hat` with a donor or a fixed cluster average in the primary arm. Run direct substitution, mean, empty-bank and shuffled-bank controls. Align residual coordinate systems across folds by using the identical frozen reader. Separate training-time support sessions from queries chronologically even during cross-fitting.

<a id="training"></a>

## 7. Training sequence and the decision algorithm

### 7.1 Fit order and freeze points

| Step | Data and operation | Immutable output |
|---|---|---|
| 0 · Acquire skills | Collect designated demonstrations on familiar tasks. Train the three actors, add learner-state corrections, select and qualify the chain in isolation. Freeze it. | Actor bundle `Π0`, calibration and gate receipts, independent training and qualification ledgers. |
| 1 · Archive | Collect eligible A and old B under `Π0` before exposing the learner to the new constraint. Verify cadence, valid branches, goals, coverage and linkage to actual actions. | Two raw archives, separate memberships and cutoffs, masks, command transforms and actor digests. |
| 2 · Original world model | Fit GRASP and CARRY step and endpoint dynamics on A. Fit PLACE step and endpoint dynamics, K=0 R, V, initializer and factored Q on old B. Check action interventions. | Dynamics under `Π0`, original downstream bundle, teacher and calibration digests. |
| 3 · Original forecast | Read A with R0. Fit an empty-context prior, build disjoint residual context, fit G0. Validate without new placement evidence. | Four-coordinate planning model and protected reference predictions. |
| 4 · New placement evidence | Expose only new B training evidence. Fit frozen-code scorer controls and test extra legal hand evidence. Fit the independent extension where the test supports it. | Frozen R1, versioned V/Q variants, readout comparisons, accepted target schema. |
| 5 · Retrospective fit | Apply the new reader to the original A snapshot. Fit the forecast extension using the same action records. Rebuild authorized memory and matched controls. | Full policy and controls with traceable target provenance. |
| 6 · Select and seal | Compare on selection groups. Fix algorithms, calibration, candidate generation and model versions. Share the same `Π0` across all model arms. | Decision bundles for the matched comparison. No scope expansion after an unfavorable result. |
| 7 · Autonomous study | Restore the registered pre-change snapshot independently. Test model-only repair and separately allow competing execution repairs. | Version chains with selection, verification, rejected repairs, resource use and rollback. |

Step 7 must not inherit advance knowledge of a surprise from steps 4–6. Fork study branches from explicit snapshots. For a genuine new-target test, the robot begins with K=0 and receives no cue that a particular branch will need widening. If a previous study exposed a fixture, describe that exposure and use an independent unseen condition for any stronger claim.

**How experience is reused.** During acquisition an expert trajectory teaches the gripper how to close. Later, a rack-free execution by the learned policy shows how its actual commands changed the hold. That record trains dynamics. A subsequent placement problem may make a previously ignored wrist feature useful. The new reader supplies a new target for that same archived execution. G can learn to anticipate it without another pickup or invented rack reward. At the next start, the planner can select a different goal while the exact same trained actors generate motion.

### 7.2 Planning before contact

For each candidate, evaluate the complete chain under the same policy and calibration.

$$
P_{\rm transport}(a)=p_L(a)\,p_C(a)\,p_A(a),\qquad
J(a)=P_{\rm transport}(a)\ u(\hat c_A(a),v)\ s(\hat c_A(a),v).
$$

This is a deterministic estimate using a point forecast of the hand. Calibrate the resulting end-to-end score separately in reporting. Nonlinear scoring at a mean grip need not equal the expected score over varied grips. The primary objective is risk-neutral. One forecast per action supplies no within-action tail distribution.

```text
decide(start, candidates, frozen_bundle, authorized_history)
    verify actor, dynamics, reader, scoring, memory and goal-transform versions
    seal the legal start packet, candidate order and history cutoff
    encode the initial GRASP state and fixture once
    for each normalized pickup goal in the common candidate set
        imagine GRASP commands with πG and DG, then predict the lift handoff
        imagine CARRY from that predicted handoff with πC and DC
        predict arrival, pL, pC and pA from the learned skill effects
        retrieve prior context for this start and candidate
        forecast lift code, carry change and arrival code with G
        initialize PLACE from the predicted code and current nest
        imagine πP and DP, then estimate release and completion with Q
        record predicted commands, transitions, probabilities and J
    validate outputs and seal the first maximizing goal and traces

execute(committed_goal, actors)
    for skill in GRASP, CARRY, PLACE
        enter from the current synchronized packet, never an imagined state
        until skill finish, abort or timeout
            predict a chunk from permitted history and the skill goal
            check events and limits, seal the selected row before movement
            send one nine-target command, observe and log the real next packet
        on fault, abort or failed handoff end the attempt and preserve its cost
        otherwise capture the boundary and initialize the next learned actor
    after withdrawal hold the last target for the fixed settlement window
    publish only permitted feedback and seal the record for independent grading
```

The first live GRASP command must replay the selected candidate’s first imagined command on the identical packet. Thereafter real feedback may change the commands. Compare predicted and actual sequences without forcing them to match. The planner never invokes future actors on actual post-contact data to revise the sealed first choice. CARRY and PLACE can react to what their own sensors reveal. This is closed-loop motor control under one pre-contact planning decision.

Tie breaking uses the first exact maximum under the pinned numeric implementation. No seed may be picked using evaluation results. Reject unsupported starts or nonfinite scores with a recorded no-action outcome. Count those in task coverage and first-attempt results. A device fault is a separate infrastructure event. No fallback can quietly add an attempt.

For continuous search, the reference implementation uses a seeded common low-discrepancy set over the normalized rectangle plus the three legacy anchors. Freeze count, generator, seed, mapping, duplicate handling and order. Select the actual maximizing physical command. A deployment search that uses different candidates per method requires a separate equal-compute comparison. A decision evaluated by looking up the nearest archived offset is insufficient.

<a id="pilot"></a>

## 8. Development probes after policy qualification

**Maximum 176 scheduled simulated attempts across these two probes, once.** These screens were the original first milestone. They now follow learned-policy qualification so their results describe the policies that will actually execute. Keep the exact panel sizes and separate outcomes. The 176 cap excludes demonstrations, corrective trials, policy validation, qualification, action interventions, judge qualification, archive collection and confirmation. Each needs its own finite declared allocation and all contribute to total cost. Never repeat the screens for a second set of actors within a run.

### 8.1 Admission before the two probes

* Reproduce legacy target sequences for `(−12,13), (+12,13), (+32,13)` on identical recorded sensor streams. Check branch flags, correction, target count, action scale, withdrawal and settlement. Exercise failures with fixtures or mocks. Exact controller replay gives no guarantee of bitwise identical contact dynamics.
* Validate hashes, camera timing, 5-row windows, signed-axis and normalization round trips, split ownership, label source, ledger, crash recovery, resource lease and the two registered schedules. Preserve the legacy solver.
* Require the learned policy bundle and all three qualification receipts. The two probes run with the learned execution path only. No teacher or script may finish a pickup or a placement. Use the historical four-coordinate reader with its original input conversion for the initial hand screen. Use a common sensor subset across readouts. Repeat the **comparison**, on disjoint later B records, against the actual v2 K=0 reader before claiming a benefit from widening.
* Keep probe draws disjoint from policy training, A, B and every later suite. Lock old-task collection distributions and programs before seeing probe outcomes. Only the allowed branch decision may pass to the scheduler. No probe record enters a fit, memory, teacher or policy checkpoint. A new constraint used for development is disclosed as such.

### 8.2 Probe A · Is a wider menu physically useful?

Use four fresh independent jitter draws, two right-station IO preparations with level supports at 4 and 16 mm gap, the seven commands in [Section 4.1](#execution) and two reset repeats. The cap is **4 × 2 × 7 × 2 = 112**. Each draw crosses both gaps. Randomize the physical order and match initial localization within preparation. Keep each attempt even when transport fails.

A qualifying rescue requires the **same** additional command to seat on both repeats for a draw and preparation where **all three** legacy commands miss on both repeats. Require a rescue on at least **two distinct draws**. Unknown outcomes cannot certify a rescue. Report the old and expanded menu ceilings, added wins, unchanged failures and which coordinate changed. An expanded ceiling establishes opportunity. No policy gets credit for an unchosen winner.

### 8.3 Probe B · Does the old hand code omit useful evidence?

Use eight separate draws, two right-station guide layouts IO and OI, two preparations and two repeats. The cap is **8 × 2 × 2 × 2 = 64** prepared placements. Use +12 mm at 13 mm height and 16 mm gap. Compare the single 3 mm support against the pair of 2 mm level supports from the [prior depth-matched isolation](plans/revision-isolation.md). Recheck observable depth matching and pose comparability. A known visible tilt need not be a missing representation.

Hold out an entire draw with both layouts, preparations and repeats. Fit eight folds. Common predictors receive the frozen four-coordinate code, identical fixture representation and execution information. The nested predictor adds a prespecified frozen hand feature. Reference default is the first four principal components of the flattened hand patch grid fitted only on the seven training draws. Use identical regularized logistic readouts, a size-matched transformation of the existing code, and a shuffled extra-feature control. Seal feature extraction, regularization grid, inner group splits and permutation seed before seeing outcomes. Shuffle independent preparation groups within compatible layouts and action strata, keeping repeats together. Avoid using test labels in transformations.

Compute out-of-fold Brier loss on the known unconditional placement target, averaged first within draw. Require lower aggregate loss than the old-code and matched controls, including shuffle, and improvement over the old-code readout in at least **six of eight draws**. Require usable release examples, outcome variation, a valid matched design and sufficient visual coverage. Return insufficient evidence if these fail. Report separate release and seat errors where estimable. This is a screen for additional information, with no proof of a unique physical cause.

### 8.4 Fixed exits

| Wider menu | Extra evidence | Allowed next comparison |
|---|---|---|
| Pass | Pass | Test both mechanisms separately on new material, then the combined planner with frozen learned actors. |
| Pass | Absent or inconclusive | Test action coverage, K=0 forecasting and scorer repair. No discovery claim on this preparation. |
| Absent or inconclusive | Pass | Test retrospective prediction on the old menu if a repeatable solvable contrast exists. No wider-menu rescue claim. |
| Absent or inconclusive | Absent or inconclusive | Run only a previously registered identifiable K=0 comparison if available. Otherwise close with a negative or inconclusive result and keep future splits sealed. |

No repeating a failed panel until it passes. No automatically generated Fixture D, wider sweep or extra collection. The original 600-pickup and 320-placement estimates are capacity scenarios. Determine actual allocations from effect size, support, power and resources in a separate registered study.

<a id="revision"></a>

## 9. Autonomous revision and continual operation

### 9.1 Detect a discrepancy before attempting attribution

Seal the goal and forecasts before motion. Seal each motor command before it reaches the servo. Compare only the executed goal, actor version and eligible command prefix to the corresponding forecast. For one-step monitoring, predict from the live pre-command packet and its accepted action. Compare against the next measurement. Keep this distinct from the pre-contact rollout error, which includes later policy responses. Process labels in availability order. Score before updating. Rejected alternatives have no observed outcome.

| Channel | Prospective measurement | What it can motivate |
|---|---|---|
| Dynamics and transport | One-step normalized prediction errors for observed successors, predicted versus measured handoff states, stage-wise Brier losses for L, C and A and errors at PLACE under the current actor bundle | Test a local transition repair or a longer-horizon summary repair. Distinguish incorrect effects from real policy failures. |
| Forecast | Training-standardized grip error at valid lift and arrival, bounded by a prespecified scale for monitoring | Test whether G has lost accuracy with a still-useful reader. |
| Placement | Release, conditional seat and joint Brier errors using **measured** arrival hand and legal visual labels | Test Q or V+Q reinterpretation. Distinguish release failures from bad seats. |
| Representation | Signed advantage of a nested predictor with extra hand evidence, evaluated on a future block | Test whether retaining a new target adds useful information. |
| Execution and coverage | Goal tracking, premature openings, missed handoffs, saturation, timeouts, stalls, withholding, invalid sensors and inadequate support | Separate a possible policy failure from uncertain coverage. A high predicted chance of failure followed by failure can mean the model was right. |

For representation, train both predictors on past blocks using the same code, fixture, command, controller and history. Supply extra hand evidence only to the nested predictor. For a known binary outcome `y` define

$$
D_t=(p_{{\rm old},t}-y_t)^2-(p_{{\rm nested},t}-y_t)^2,\qquad
r_t=(1+D_t)/2,\qquad \theta=(1+\delta)/2.
$$

Here `δ` is the permitted advantage in **raw Brier units**. The signed difference lies in [−1,1]. Using its positive part would bias the evidence. Filter eligibility by prespecified rules, record both signs and require prior support. Calibrate each channel on an independent clean reference under the same policy and action selection. A changed action distribution or missing outcomes can change the monitored loss without a new physical mechanism.

**Monitoring default.** Use disjoint chronological blocks, a registered minimum eligible count, per-channel margins and a finite alarm budget. In each completed block trigger an investigation if any eligible channel’s mean exceeds its frozen limit. Record simultaneous signals. Insufficient counts produce a missing test. This empirical rule makes no anytime guarantee. For the optional betting process see [Section 13.3](#extensions).

### 9.2 Competing repairs from one parent

At an eligible alarm pin the version that produced the triggering decisions, including pre-update memory. Run all authorized competing repairs from the same immutable snapshot. No hidden regime tag or scripted priority selects a repair. Assign the same available evidence, action and compute limits, practice allowance and selection draws. A repair may decline data it cannot use. Report its actual cost. More interaction requires a separate budget-matched track.

| Candidate | Writable state | Required evidence |
|---|---|---|
| `KEEP` | None | Default when no eligible repair clears the selection and retention rules. |
| `SCORE` | Q probability heads only, with a separate fixture V plus placement initializer and Q variant | Measured holds remain useful and conditional placement prediction improves. Keep PLACE actor and dynamics fixed. |
| `FORECAST` | G and eligible prior context only | Existing hand targets are readable. Pre-contact forecasts and choices improve. |
| `EXTEND` | Independent R extension, compatible scorer inputs, newly relabeled A targets and G extension | Added measured evidence, archived recoverability, held-out forecast value and fresh action benefit. Core permits one 4→8 expansion. |
| `DYNAMICS[j]` | The affected step or endpoint model for skill j and a declared compatibility refit of dependent prediction heads. No motor changes. | A recurrent observable prediction error is reduced on new transitions and first choices improve. Compare a matched head-only refit. |
| `POLICY[j]` | One actor plus necessary dependent model refresh in the **separate execution study only** | Under matched goals the actor’s execution improves. Test the whole refreshed bundle against KEEP and an equally funded dynamics-only repair. |
| `INSUFFICIENT` | No weight change | Missing sensor support, weak contrast, unavailable data or a likely execution limitation. Preserve the reason and stop or continue according to the budget. |

**Selection rule.** Compare frozen candidates on `repair_select[r]` using paired first-attempt **visual** successes and a separate protected subset. Count known failures. Bound the impact of unknown labels. Disqualify unsupported candidates and any exceeding the protected-loss or resource limit. Choose the highest registered conservative improvement over KEEP above the minimum worthwhile effect. For ties prefer fewer changed parameters, then lower interaction cost, then fixed manifest order. If none qualify, retain the parent. Report repair-specific intermediate checks. An alarm by itself confers no improvement.

**Verification rule.** Seal the single chosen intervention. On fresh `repair_verify[r]` compare it to the parent on new and protected draws using permitted feedback, the prespecified paired bound, retention tolerance, coverage and cost. Only a passing change becomes the next parent. A failure restores model, feature versions, optimizer, context, normalizers, calibration and relevant random state. Never try a runner-up on the same verification draws. The append-only ledger, consumed draws, alarm allowance and spent budget always advance. A verification test cannot be replayed by restoring a checkpoint.

**Independent audit.** With decisions sealed, the evaluator can score the alternatives on separately reserved draws and compare the chosen action with the best eligible repair in hindsight. Keep these counterfactual scores invisible to the robot. Report selection regret, unnecessary updates, missed useful changes, recovery, retention and cost. Multiple repairs may tie or help. A shift label alone never defines the uniquely correct repair.

### 9.3 Separate model revision from behavior change

**Model-only stream.** The automatic monitor and selector are mandatory. Enable KEEP, SCORE, FORECAST, EXTEND, DYNAMICS and INSUFFICIENT with the learned actors sealed. Each candidate gets the same available data and compute allowance. Fit on past permitted data and the allocated repair-fit subset. Predictors never see the hidden cause. Leave a repair unavailable when its evidence or data budget is absent. No new measurement beyond the archived sensors can be invented. Expansion adds a way to read an existing measurement.

**Execution study.** Fork an independent stream from the same pre-change bundle. Include the model-only alternatives and one eligible `POLICY[j]` candidate per skill with demonstrated execution difficulty. Preserve the same predeclared opportunities for a motor repair and its matched controls. A correct prediction of a grip loss or stall with no viable candidate is grounds to investigate execution, not proof of the cause. An independently selected policy repair can be useful even if the representation never changes.

Use only the round’s designated fit subset. Collect legal corrections or fresh successful action examples from bounded interventions. Train the single actor using the masked loss in Section 4.5 with retained old-task examples. For autonomous correction, the broker can query only the registered sensor-based teacher in the assigned fit role. No human patching is permitted. If the teacher cannot resume or interventions yield no eligible improvements, this candidate is unavailable. A terminal pass/fail alone cannot specify a new joint trajectory. Keep the other actors fixed. No teacher action is permitted in selection, verification or deployment. Charge correction attempts and recollection against the round. This study is outside the zero-new-upstream-data RQ1 comparison.

| Changed component | Dependencies to refresh or demonstrate compatible on disjoint fit data |
|---|---|
| GRASP actor | GRASP step and lift distributions, CARRY entry support, transport calibration, G and memory residuals under the new acquisition behavior. Check downstream handoff coverage. |
| CARRY actor | CARRY step and arrival distributions, lift-to-CARRY initialization, arrival calibration, G carry targets and coverage of PLACE inputs. |
| PLACE actor | PLACE initialization, step and terminal predictions, withdrawal and release probabilities, conditional completion calibration on new authorized B examples. |
| R, V or dynamics only | Recompute affected feature, forecast and support caches. An R change requires rereading the eligible raw hand archive. A V change requires a compatible PLACE initializer and scoring check. |

Use a disjoint refresh subset after the actor update. Old trajectories describe the policy that produced them. They may support action-conditioned step learning where overlap is demonstrated. They cannot certify new closed-loop outcomes by simply changing the version tag. Bind all affected weights, transforms, eligible bank and calibration in one compatibility manifest. Reject missing dependencies before selection. Report a combined policy-plus-refresh improvement as such. Isolate direct motor benefit on fixed assigned goals with the planner held constant.

### 9.4 Bounded iteration

```text
parent = verified initial bundle
for each scheduled monitor block
    execute and score observations in time order under parent
    if no eligible alarm or no revision budget remains, keep parent
    otherwise
        freeze parent, allocate the next unused round and charge the attempt
        fit eligible alternative bundles on repair_fit only
        choose one intervention or KEEP using repair_select
        if a change is selected, verify it once against parent on repair_verify
        atomically install a passing version or restore parent
        advance the ledger and remaining budgets regardless of acceptance
freeze the resulting version, then open confirmation exactly once
```

A committed version becomes the next parent. Never mutate it in place or reset the spent budget. After a change, invalidate obsolete residuals and allocate a fresh monitoring reference and restart allowance. If there is no qualified reference, stop making changes. End at the earliest registered horizon, resource cap, revision cap or fault rule. A clean stream may finish unchanged. The final grade cannot restart learning.

<a id="experiments"></a>

## 10. Experiments that can support the paper

### 10.1 Matched comparison contract

In every model comparison, start each pair from the same permitted sensor packet and candidate set, sharing **one byte-identical learned actor bundle** including event processing, bounds, camera cadence and observation transforms. Permit the same actor queries, forecast inputs, preparation opportunities, practice quota, labels, search evaluations, tuning effort, resets and attempts. All planners can evaluate the same proposed first motor actions. Count actor and dynamics calls separately. Publish allocated and consumed cost. Never compare a new planner using learned actors against an old planner using scripts and assign the whole difference to revision.

**Attribution matrix.** Run the first two comparisons to qualify control and the next two to establish model value. Keep the final comparison on a separate revision stream.

| Comparison | Hold constant | Vary | Evidence |
|---|---|---|---|
| Scripted reference versus learned actors | Matched old-task starts, assigned pickup goals, fixtures and grading | Execution source | Demonstrate unaided learned behavior. Report gaps to the teacher and count all script interventions. |
| Actor acquisition | Same sensor and interaction budget, assigned goals | Observation-blind replay, single-step imitation, chunk training, corrective data, sensory ablations | Report per-skill and chained effects. Any single-skill substitution is an isolated diagnostic. |
| Dynamics contribution | Same learned actors, goals, observed inputs and data | Full rollouts, endpoint-only models, action-insensitive or permuted transitions, strong direct models | Predict the effect of actual commands and improve paired first decisions. |
| Retrospective revision | Same learned actors, original A, downstream evidence and candidates | Old targets, refit scorer, no relabel, shuffled targets and true relabel | Isolate the value of the new target on new and protected draws. |
| Autonomous repair | Same parent, blind shift distribution and counted opportunities | No change, fixed repair, autonomous model-only selection and separate competition with policy repairs | Test whether decisions to change improve results, including cases where KEEP is correct. |

| Arm | Construction | Question answered |
|---|---|---|
| Legacy regression | Exact v1 endpoint and scripts on historical commands and packet convention | Regression and context only. Report its narrower authority. |
| Learned execution without lookahead | Same three learned actors, fixed goal or validation-selected direct goal rule | What can trained motor behavior achieve without predicted transitions? |
| Endpoint-only and step-model ablations | Fit direct endpoint effects without local action rollouts. Remove `D_G`, `D_C` and `D_P` individually with retrained input-matched heads. | Which learned transition changes actual decisions? |
| Frozen code plus scorer | Fit the strongest allowed Q and separately V+Q using R0. Keep the forecast fixed. | Does simple reinterpretation suffice? |
| Width-matched no-relabel | Match the eight-dimensional interface and update count. Learn four extra coordinates from the old four alone, append that deterministic transform of the old forecast, and fit its scorer on the same B. No new target from A images. | Does extra capacity explain the gain? |
| Shuffled retrospective targets | Keep the widened measured reader and scorer. Permute added A targets in matched command and goal groups across independent sessions, moving paired lift/arrival targets together. | Does the correct old-example-to-new-target correspondence matter? |
| Direct grip and direct utility | Regress the same new codes directly from start, action and prior context without Base transitions. Also test a direct action scorer with the permitted common surrogate described below. | Is an explicit transition sequence useful beyond direct prediction? |
| Memory and simple priors | Use action-aware retrieval, weighted mean, simple regression and empty context. Provide the same archive, practice and R targets. | Is a local average or support detector sufficient? |
| Fixed-target composition and hindsight | Compose the original skill effects with the new downstream scorer, or replay the same records with fixed hand targets and the same fit budget. | Does the benefit require revising what past experience predicts? |
| Full deterministic Core | Frozen learned actors, action and endpoint dynamics, expanding R, V, factored Q, retrospective G and matched planning | Does the integrated learned system improve first-choice seating? |

**Fair direct supervision.** Disjoint A and B supply no physical reward for an arbitrary pickup–fixture combination. A primary direct-grip control can use identical labels and Q at decision time. For the direct-utility comparison, build a separately declared teacher table on authorized training folds only. Pair an archived measured hand with training nests under a defined support rule and compute frozen `Q(R(hand),V(nest))`. Give both sides the identical surrogate table, training budget and privilege boundary. Train the direct arm to predict this score from start, candidate and nest, with the same auxiliary supervision available. Label this a synthetic teacher comparison. No inferred utility counts as an executed seat. A comparison requiring true end-to-end rewards needs a separate, equally funded joined-data track. Never advertise a local proxy as a reproduction of another paper.

**Decisive interventions.** Keep the observed action experiment separate from corrupting internal features. For the former, execute the registered action perturbations from Section 6.2. For the latter, leave the real actor intact and permute only the imagined commands or replace only one stage’s predicted state within a matched start. Include command-conditioned controls retrained without the relevant transition so that a damaged input alone cannot establish value. Separately remove the terminal transport multiplier, bypass G with memory, disable context and compare factored Q with a single joint head. Hold the candidate set, downstream data and execution authority fixed. Report directional and magnitude errors, predicted-to-actual differences, choices changed, wins gained and old wins lost.

### 10.2 Four evaluation suites

| Suite | Fixed design | Required readout |
|---|---|---|
| **A · RQ1** | Old A sealed before the downstream change. Fit old and new B on disjoint groups. No new upstream examples. Compare matched actions after each intervention. | Measured-hand advantage, held-out forecast value, first-choice gain over scorer-only and no-relabel, shuffled control and protected losses. |
| **B · RQ2** | Cross held-out parameter ranges and fixtures under identical trained actors. Fix candidates before testing continuous search. Charge extra practice equally. | Paired advantage over strong direct and retrieval controls, dependence on action dynamics and handoffs, transport contribution, interpolation and separate coverage gain. |
| **C · RQ3** | Randomize independent clean, isolated and mixed streams. Blind order, boundaries and cause. Run C1 with only world-model repairs and C2 with motor repairs also eligible. Include a no-update and a fixed repair heuristic. | False alarms per clean stream, detection delay with censoring, eligible opportunities, selected repairs, regret, new and lost seats and cost. Report C1 and C2 separately. |
| **D · Operational audit** | Freeze versions, outcome definitions, support strata, calibration bins, reference actions and timing boundaries. | Prediction quality, plan quality, physical behavior and runtime/replay evidence reported separately. This is simulation evidence. |

Do not describe an old 10 mm condition or a fixture previously used for training as wholly novel. For hidden changes such as friction, specify persistence across practice and evaluation. If the value is redrawn independently and invisible before contact, only distributional risk is predictable. Use matched within-fixture comparisons for uncertainty to avoid testing fixture recognition.

### 10.3 Success, denominators and inference

The final success endpoint is scored by an independent evaluator after withdrawal and settlement. For the current compatible seat geometry, follow [the terminal checker](training/fixture_seat_evaluation/terminal.py#L34). Require all eight bottom outline vertices to fit the seat footprint with 0.5 mm lateral tolerance, correct keyed orientation, bottom height within ±1.5 mm of the floor and spread ≤1.5 mm, linear speed ≤0.010 m/s, angular speed ≤0.20 rad/s, fingertip height ≥90 mm and jaw gap ≥45 mm. Revalidate the checker and coordinate frame for each new fixture. Preserve independent visual and physical verdicts even when they disagree.

* **Primary denominator** includes all scheduled eligible starts. Success requires unaided execution of the selected policy through withdrawal and a valid settled physical seat. Grasp failures, drops, withheld releases, abstentions, timeouts, assisted completions, misses and partial seats earn zero. Retain all no-winner menus. Label missing or corrupt infrastructure evidence separately with bounds and a declared invalidation rule. Publish the raw grade and the unassisted outcome side by side. A teacher intervention in a learned-only run also fails the integrity check.
* **Selection quality** reports paired first-attempt seats, gain/loss/tie counts, coverage, avoidable misses and no-winner menus. Compute a menu ceiling only for physically executed alternatives with stated repeat counts. For free continuous choices compare actual executions on matched resets. There is no exhaustive continuous oracle.
* **Control and model quality** report actor assistance and completion by stage, response to real perturbations, goal tracking, step and multi-step error by horizon, endpoint error, event loss, grip error, release and conditional-seat calibration, measured-hand versus forecast decisions and code stability. Show both chained results per start and conditional results per eligible stage. Report error for observed commands separately from errors during imagined closed-loop rollout.
* **Retention** reports old wins lost divided by the parent’s wins on the paired protected cohort, alongside absolute seat-rate change and intervals. Net success can hide lost old wins. Separate exact parameter retention, identical old outputs and physical retention.
* **Independent units** are sampled reset draws for fixed-policy studies and independent streams for longitudinal claims. Average repeats, crossed layouts and training seeds within the declared unit. Report seed-wise results as sensitivity. Never multiply sample size by sharing resets across methods or seeds.

Reference analysis uses equal-weight paired draw differences, a 95% interval resampling whole draws and prespecified simultaneous inference across primary controls. For sequential streams resample whole streams. Set weighting, resampling seed and count, multiplicity method, minimally meaningful improvement, protected-loss tolerance, power analysis and missing-data policy before confirmation. Establish sample size from independent development variability and the exact factorial assignment. Five clean streams with zero alarms give a one-sided 95% upper binomial bound of about 45.1%. Absence of observed loss alone cannot certify population-level zero forgetting.

The original PDF’s effect targets, 36-draw and 72-start schedules, 160-episode stream, 12-episode delay and sub-percent claims remain planning scenarios. They are not inherited acceptance thresholds. Publish negative results and eligible denominators for every registered comparison.

<a id="runner"></a>

## 11. Single-launch runner, recovery and stopping

### 11.1 Two launch profiles

**Development** validates instrumentation and the independent judge, obtains a qualified learned actor bundle and runs only the two capped probes before publishing their decision. **Registered** can run all stages from the start, or consume sealed compatible receipts. It cannot recycle a completed probe or reselect on qualification. In both profiles declare the old-task acquisition program and all requested allocations up front. A partly specified plan may execute only its explicitly complete profile. A fully unattended launch requires the qualified automatic visual feedback route.

The implementation order below keeps a modest acquisition budget separate from a potentially larger A/B collection. Operators must specify both in advance. The restriction to zero new upstream examples starts at the RQ1 downstream reveal, after the fixed learned-policy archive is sealed. Development results may disable branches. They cannot adjust which A examples, goals or actor versions are collected.

| State | Automatic transition | Failure or inconclusive exit |
|---|---|---|
| `PREFLIGHT` | Verify source, environment, hashes, registry, budgets, label capability and required tests. Acquire a shared lease. | `BLOCKED` before motion with missing dependencies. |
| `INSTRUMENT` | Replay the legacy reference, validate target recording, sensors, masks, independent feedback and a deliberately disabled teacher path. | Stop before first training motion on any boundary failure. |
| `ACQUIRE → QUALIFY` | Record eligible demonstrations, fit all three actors, run the bounded correction schedule, select and test unaided execution. Alternatively verify the exact sealed policy receipts. | `CLOSE_LIMITED` if any actor or the chained execution fails. No substitution, repeated qualification or expansion of the budget. |
| `DEVELOP` | Consume compatible receipts or run the two capped probes with the qualified bundle and resolve the allowed comparisons. Development profile closes here. | `CLOSE_LIMITED` if no identifiable comparison remains. |
| `ARCHIVE → FIT_DYNAMICS` | Collect or verify A and old B under the same policy hashes. Seal the archives. Fit step models, handoffs, R0, V, Q and G0. Test action contrasts on dedicated draws. | Stop the affected claim for unsupported effects, invalid versions or missing evidence. Never promote an unrelated scripted result. |
| `DISCOVER` | Admit new B. Fit competing readouts. Relabel old A only for eligible branches. | Preserve K=0 where evidence does not support expansion. |
| `COMPARE` | Seal the fixed-actor controls and fork the autonomous studies from a separate pre-change snapshot. | Record negative controls and limit claims. Never use physical grades to select a candidate. |
| `MONITOR` | Seal a goal before motion and each motor row before issue. Evaluate eligible signals as feedback arrives. On alarm go to `FORK`. At the cap go to `FREEZE`. | A missing channel is recorded. Broken isolation is a hard stop. |
| `FORK → SELECT` | Fit alternatives on the authorized round, select with legal feedback and freeze the choice. | KEEP consumes the round and continues at the next unused monitor slot. |
| `VERIFY → COMMIT / RESTORE` | Compare on fresh draws. Atomically install a passing version or restore the previous one. Return to `MONITOR` within budget. | A rejected change cannot trigger another try on those draws. |
| `FREEZE → CONFIRM` | Close learning, freeze each candidate and comparison version, execute untouched confirmation once. | Interrupted confirmation is audited under the registered fault policy. Never reselect. |
| `REPORT → CLOSED` | Join sealed decisions to independent grades, publish complete denominators, statistical results, artifacts and incidents. | A failed integrity check marks the report invalid and prevents promotion. |

The loop has no edge from `CONFIRM` or `CLOSED` to learning. Development can close without touching confirmation. Continuous operation refers to autonomous advancement within a finite registered run. It never means searching indefinitely for a favorable model.

### 11.2 Manifest and receipts

A schema-validated `run.json` binds the following groups. Every selected branch must have concrete values or an explicit disabled flag. No trial may fill in a missing number from the latest scores.

| Group | Required fields |
|---|---|
| Identity | Run ID, schema and spec digest, parent commit and file hashes, v2 code digest, environment, libraries, solver, hardware, camera and controller settings. |
| Roles | Fixture definitions, assignment algorithm, independent group counts, seeds and resets, authorized record and support graph, past exposure, cutoff, access capabilities. |
| Actors and dynamics | Skill checkpoint hashes, trainable masks, encoder histories, joint scales, jaw convention, goal transform, cadence, horizon, decoder, event thresholds, slew and abort rules, teacher access per role, intervention bounds, state shapes, rollout depth and compatibility graph. |
| Learning | Expert and teacher provenance, correction procedure, fit settings, normalization, memory rules, candidate generator, tie break, calibration and automatic feedback availability. |
| Feedback | Review source and version, availability times, release/visual rubric, qualification receipt, unknown handling, minimum coverage, fault and invalidation policies. |
| Limits | Demonstration ticks, learner roll-ins, correction queries, policy qualification, probes, validation, interventions, A/B acquisition, preparation, practice, repair recollection, confirmation, compute, wall time, workers, storage, stream length and revision cap. All have explicit finite charges. |
| Evidence | Primary controls, effect and retention thresholds, monitor blocks and limits, conditional branches, selection, verification, error allocation, statistical plan, terminal checker and release criteria. |

Use an append-only record per event with `run_id, slot_id, parent_version, stage, logical_tick, event_type, payload_digest, previous_digest`. Keep the join keys outside model tensors. Save hashes of raw observations, preprocessing, RNG, all candidates and scores, actual requests, executed targets, observed events, feedback provenance, repair branches, update masks, version changes and evaluation decisions. Sign or hash the manifest before collection. Hashes establish integrity relative to a trusted root. They do not establish honest inputs. Each command receipt binds the actor digest, skill, observed packet and available timestamps, candidate goal, proposed action chunk and event, applied prefix, actual servo target, any limit action and the corresponding next observation. A hash of an action sequence alone cannot establish that the actor issued it.

**Recovery.** Materialize a unique slot before work. Atomically write and verify the decision before issuing a command. Preserve `planned → sealed → started → observed → settled → closed` and explicit fault states. Resume only untouched physical slots. If motion may have started, quarantine the slot and preserve the charge. Never replay an ambiguous physical action. Retry idempotent offline work only from verified inputs. Save checkpoints using atomic rename and a digest check. Restore the full parent bundle on rejected revision while preserving ledger and budget progression.

**Precommitment.** For a frozen policy, seal the bundle, candidate scores and selected goal before the attempt. Commit each sensor-dependent command before actuation. For an adaptive stream seal the program, budgets and all branch rules first, then chain decisions, feedback and model updates in time. No program can precommit later live commands that depend on unseen measurements.

<a id="implementation"></a>

## 12. Implementation map and acceptance tests

All paths in the **new code** column are planned. Create new modules alongside the frozen parent. No patch to hash-bound files, including seemingly optional arguments. Read [the parent protocol](training/revision_confirmation/protocol.py#L90) before enabling collection. Keep the published master and its PDF unchanged.

| Work package | New code | Existing reference or acceptance |
|---|---|---|
| M1 · Contracts | `training/revision_v2/{contracts,registry,protocol,receipts}.py` | Strict schemas, exclusion graph, immutable role ledger and replay. Compare [start contract](training/revision_study/contracts.py). |
| M1 · Demonstrations and sensing | `sim/revisewam_v2/scene.py`, `training/revision_v2/{demonstrator,sensors,collect,actuator}.py` | Isolate scripts behind a training-only interface. Preserve legacy parity, five ticks of evidence and [settlement shape](training/revision_confirmation/demo.py#L11). |
| M1 · Feedback and grade | `training/revision_v2/{visual_judge,feedback,evaluate}.py` | Independent feedback and physical grading processes, visual qualification and sealed review import. |
| M2 · Learn control | `training/revision_v2/{control_data,actors,imitate,rollin,executor,qualify,probes}.py` | Record actor targets, masked imitation, learner corrections, separate handoffs, teacher-free qualification, then the two capped probes. |
| M3 · Learn effects | `training/world_model/models_v2.py`, `training/revision_v2/{dataset,targets,dynamics,rollout,fit,calibrate}.py` | Fit three step models, transfer between actor states, Base, reader extension, V, placement initializer and factored Q, deterministic G and intervention checks. |
| M3 · Decisions | `training/revision_v2/{memory,planner,policy,controls}.py` | Shared actor heads for simulated and live commands, prior-only context, matched candidate sets, sealed decisions, trajectory replay and causal controls. |
| M4 · Autonomous revision | `training/revision_v2/{monitor,repairs,compatibility,select,verify,stream}.py` | Independent forks, model-only and policy-eligible streams, dependent refits, verification, bounded commit and rollback. |
| M5 · Release | `training/revision_v2/{run,report,replay,demo}.py`, `handoff/check_v2.py`, `handoff/V2_00.md` | Single-launch execution, scripts-absent smoke test, raw and portable checks, graded videos and sealed reports. |

Build the state machine and recovery skeleton in M1. Extend it with each milestone. Keep all tests under new versioned paths. The planned command surface below defines the CLI contract. These commands become available only after implementation.

```bash
python -m training.revision_v2.run preflight --manifest run.json
python -m training.revision_v2.run start --manifest run.json
python -m training.revision_v2.run resume --run-dir RUN_DIR
python -m training.revision_v2.run replay --run-dir RUN_DIR
python -B handoff/check_v2.py --run-dir RUN_DIR
```

`start` always performs its own preflight. It takes no interactive decisions once admitted in unattended mode. Use a run-local output directory and a separate report directory. Protect the shared simulator worker limit across all entry points. The reference maximum is two simultaneous Isaac workers subject to a measured resource check. Training and rendering must respect the same resource ledger.

### 12.1 Required tests before each release

| Test | Injection or replay | Required invariant |
|---|---|---|
| Teacher separation | Run the learned system with demonstrator imports, scripted trajectories and expert processes unavailable. Inject a forbidden helper call. | Normal unaided execution works, the injected call fails, and every skill action is reproduced by its trained checkpoint. |
| Action alignment | Shift an observation by one tick, replace an issued target with a measured next joint, inject a time-crossing chunk or mix actor versions. | Reject mismatches. Correctly decode the eight outputs into seven arm and two identical finger commands. |
| Closed-loop response | Replay varied initial goals, displaced holds and delayed imagery, then terminate a skill early. | Actor sees only available sensors, reacts to feedback, discards obsolete actions and never steps across a terminal mask. |
| Imagined rollout | Delete all current future files. Change an imagined command for one candidate, then replay the live first row for the actual goal. | Planner still runs, action enters dynamics, selected first motor row reproduces its commitment and no imagined packet drives live motion. |
| Dynamics provenance | Insert a teacher suggestion that was never applied, shuffle previous commands, or substitute a later actor checkpoint. | Training joins applied actions to true successors. Incompatible transition and scorer versions cannot ship. |
| Revision isolation | Attempt a policy write in C1, accept a C2 actor with stale effect models, or restore after a failed refresh. | Reject both invalid updates. Restore the old actors, dynamics, teacher caches, bank and calibration without refunding trials. |
| Historical integrity | Run both old handoff checks and verify all available source and report receipts before and after. | Parent hashes, target sequences and decisions unchanged. |
| Units and timing | Boundary commands, reversed axis, nonfinite values, off-by-one hand frames, skipped frames and duplicate exposures. | Valid round trips, rejected invalid packets, no synthetic deltas. |
| Branch masks | Missed lift, successful lift with no carry, executed failed carry, unobserved endpoint, stall, opening disagreement, missing visual label. | Correct observed negatives, zero gradients from missing targets, complete attempt counts. |
| Leakage | Deny all file access after bundle loading, permute hidden fields, plant a future frame, inject an evaluation donor and duplicate a reset. | Unchanged permitted predictions and losses, rejected bad data and role collisions. |
| Learning | Freeze R0 and old predictions, append four coordinates, recompute old targets, permute extension labels, inspect gradient ownership. | Bitwise old-path equality under the pinned replay environment, correct cache invalidation, no forbidden gradient path. |
| Planner | Empty and undersized banks, probability ties, all-zero survival, invalid support, unequal action sets and a negative uncertainty term. | One declared decision, reproducible tie break, no hidden fallback, sign-safe ranking, budget parity. |
| Revision | Simulate no alarm, concurrent alarms, no eligible repair, failed verification, successful promotion, cap exhaustion and interrupted writes. | Closed loop terminates, restores all relevant state, never reuses selection or verification draws. |
| Scoring | Synthetic flush, perched, wrong orientation, moving, unreleased and unwithdrawn states. Corrupt the visual verdict independently. | Only a valid settled seat succeeds. Grader changes never affect policy or repair. |
| Crash recovery | Interrupt before and after the first motor command, after feedback and during commit. | No duplicate motion, missing evidence identified and no overrun of the authorized budget. |

<a id="extensions"></a>

## 13. Method lineage, innovations and conditional extensions

### 13.1 What survives from the initial design

The corrected design keeps the six original research mechanisms and adds mandatory acquisition of the motor policies on which those mechanisms operate. The expert’s fixed-skill comparison now freezes learned controllers. The original optional PLACE residual remains a separate ablation. **Existing** means identifiable code in the parent. **Core** means required new v2 work. **Conditional** means a separate version and experiment. **Comparison** names a competing explanation or diagnostic precedent. Citations identify borrowed ideas. They do not establish local implementation or performance.

| Method or original design family | Status and precise use | Evidence needed in ReviseWAM |
|---|---|---|
| [Action Chunking with Transformers](https://arxiv.org/abs/2304.13705) | **Core adaptation.** Learn short sequences from demonstrations. The reference model uses a deterministic temporal encoder and first-row feedback. It does not reproduce the full ACT architecture. | Compare single-step imitation, chunk supervision and actual closed-loop completion at the same cadence. |
| [DAgger](https://proceedings.mlr.press/v15/ross11a.html) | **Core adaptation.** Aggregate legal corrections on states visited by the learner. Restrict queries to states with a valid continuation. | Measure correction coverage, cost and independent recovery. No assumption of an expert label for every state. |
| [STAP](https://arxiv.org/abs/2210.12250) | **Comparison and design precedent.** Learn separate skills and plan with their predicted effects. The new test varies what earlier experience teaches after the downstream constraint changes. | Compare learned skill composition with fixed targets to retrospective revision under the same policies. |
| [Sequential Dexterity](https://proceedings.mlr.press/v229/chen23e.html) | **Comparison.** Downstream feasibility can motivate changes to earlier policies. The execution study makes that remedy compete with changing a forecast. | Isolate gains from changing behavior versus updating the representation with behavior held fixed. |
| [DINOv2](https://arxiv.org/abs/2304.07193) | **Existing → Core.** Retain the [frozen features](training/revision_encoders/features.py). Use patch structure for pickup context and a supplementary hand branch. | Compare held-out grip effects and choices against spatial-only and pooled-feature controls. |
| [CoordConv](https://arxiv.org/abs/1807.03247) and [spatial soft-argmax](https://arxiv.org/abs/1504.00702) | **Existing → Core.** Preserve the [coordinate and keypoint paths](training/world_model/models.py#L38) for fine image geometry. | Show hand information survives crop changes and fixture crossings. |
| [TD-MPC2](https://arxiv.org/abs/2310.16828) and the original Base proposal, pp. 20–22 | **Existing → Core.** Keep grouped normalization and latent rollout. Introduce actor-conditioned step dynamics, longer skill effects, stage masks and inverse diagnostics. The local implementation uses imitation and supervised dynamics without a TD critic. | Test command interventions, realized sensor effects and removal of learned transitions. |
| [Latent state sufficiency](https://arxiv.org/abs/2605.01694), PDF refs. 32–34 | **Core.** Test whether the old code still carries enough information for the new outcome. Let an independently encoded extension supply a new target. | Compare with an equally trained old-code scorer and width-matched control. |
| [Action sensitivity](https://arxiv.org/abs/2610.03137) and [failure insensitivity](https://arxiv.org/abs/2610.09134), refs. 86–87 and 96–98 | **Core diagnostics.** Pair action interventions, forecasted changes and executed outcomes. | Correct signs and scales, changed choices and paired seats. No numerical threshold is transferred from another task. |
| Factored release and conditional seating, pp. 24–26 | **Core.** Keep the event model and use masked proper losses. The spectral posterior is a separate treatment. | Improve measured-hand calibration, distinguish stalls from perches and compare with monolithic Q. |
| [Attentive Neural Processes](https://arxiv.org/abs/1901.05761), pp. 26–28 | **Core simplification.** Context from previous examples conditions G. Deterministic kernel weights supply the first implementation. Learned attention is conditional. | Beat empty memory and outright replacement with equally informed retrieval. |
| [Multimodal skill effects](https://arxiv.org/abs/2611.29662), [flow matching](https://arxiv.org/abs/2210.02747) and [rectified flow](https://arxiv.org/abs/2209.03003), refs. 41–47 | **Conditional.** Predict a distribution over lift and carry change if repeated commands justify it. | Improve distributional predictions and first choices over deterministic G. |
| [VaGraM](https://openreview.net/pdf?id=4-D6CZkRXxI), ref. 40 | **Conditional.** Weight coordinate errors using placement sensitivity. This opens a second B → A channel. | Declare and match information access. Report ordinary forecast quality too. |
| [SNGP](https://proceedings.neurips.cc/paper/2020/hash/543e83748234f7cbab21aa0ade66565f-Abstract.html), ref. 51 | **Conditional.** Estimate support uncertainty with a spectral trunk and approximate GP heads. | Improve held-out calibration and useful rejection at a fixed coverage cost. |
| [Sample-efficient CEM](https://arxiv.org/abs/2008.06389), pp. 28–30 | **Conditional.** Replace the shared candidate generator only in a matched search experiment. | Execute the optimized commands under equal model-evaluation and time budgets. |
| [Residual policy learning](https://arxiv.org/abs/1812.06298), ref. 74 | **Conditional comparison.** Test a learned correction over the original PLACE script against the independently learned PLACE actor. A residual over a script does not pass the autonomous skill requirement. | Explicit intervention supervision and a matched controller comparison. |
| [Bounded-mean betting](https://arxiv.org/abs/2010.09686), pp. 31–35 | **Core monitoring, conditional statistical guarantee.** Retain signed evidence. Add sequential bets only with a defensible null and restart allocation. | Blind clean streams and delayed shifts under the actual deployed policy. |
| [NuSA-CL](https://proceedings.iclr.cc/paper_files/paper/2026/file/ad217e0c7fecc71bdf48660ad6714b07-Paper-Conference.pdf), ref. 73 | **Conditional.** Project adapter updates to reduce interference. Core preserves old paths and verifies retention directly. | Compare protected decisions and seats with frozen paths and naive tuning. |
| [Hindsight replay](https://arxiv.org/abs/1707.01495), [hindsight credit assignment](https://arxiv.org/abs/1912.02503), [Generative Skill Chaining](https://proceedings.mlr.press/v229/mishra23a.html) and [SCaR](https://proceedings.neurips.cc/paper_files/paper/2024/hash/ca92ff06d973ece92cecc561757d500e-Abstract-Conference.html) | **Comparison.** Test fixed targets, retrospective prediction and ordinary composition under the data each requires. | Document exact local proxies and access to rewards. Disclose any unavailable end-to-end supervision. |

The corrected links above replace the draft’s mismatched attention and action-sensitivity pointers. Generative Skill Chaining and SCaR are distinct references. The nearest conceptual comparisons include [Grasp-Then-Plan with Failure Attribution](https://arxiv.org/abs/2606.03385), [Recover, Discover, Plan](https://arxiv.org/abs/2606.18328), [SkillWrapper](https://arxiv.org/abs/2511.18203) and [SE-JEPA](https://arxiv.org/abs/2611.39434). They motivate measuring failure attribution, new abstractions and predictive reuse separately. This is a focused implementation bibliography. No exhaustive literature priority claim follows.

### 13.2 What the paper can claim as its own contribution

| Candidate contribution | Mechanism | Result that would weaken it |
|---|---|---|
| **Revision under learned control** | The same trained actors can execute a changed first choice because a revised world model predicts different downstream effects. | The system needs a scripted fallback, ignores sensory feedback or gains only when the motor weights change. |
| **Downstream discovery of a new prediction target** | A placement outcome supports a new measurable hand distinction while retaining the old representation. | Old-code readout or background cues explain the result. |
| **Retrospective revision of skill effects** | The new reader changes what the same archived pickups teach G. No new pickup training is needed for the primary test. | Equal-width, no-relabel or shuffled-target controls recover the effect. |
| **Action selection through revised predictions** | Candidate-specific changes at lift and through carry alter actual first actions and produce more settled seats. | Direct prediction, simple memory or action-insensitive transitions perform equally well. |
| **Autonomous choice of repair** | On blind changes the system chooses retain, reinterpret, forecast or extend, verifies its choice independently and can roll it back. | A fixed trigger, always-update strategy or human-specified repair gives the same recovery, or prior tasks regress. |

These are separable hypotheses about the integrated mechanism. The individual borrowed algorithms remain credited to their sources. A publishable result can support a subset. Report each boundary explicitly.

### 13.3 Conditional branch specifications

**Fixture attention.** If a pooled V misses controlled local fixture changes, expose the internal 128 × 8 × 8 spatial map in a new encoder. Add spatial coordinates, produce four 32-dimensional slots and query them with the predicted grip. Keep a pooled control and intervene on one guide at a time. Distinct queries provide no guarantee that slots correspond to physical parts. Any width change must preserve old attention inputs as well as the trunk at initialization.

**Stochastic G.** First establish distinct, repeatable outcome modes conditional on the same legal observations, command, goal and controller. Rule out capture jitter and mixed regimes. Compare deterministic, simple mixture and flow alternatives. For lift use target `x* = cL_obs`. For carry use `x* = cA_obs − cL_obs` with paired valid hands in one coordinate system. For independent noise `ε` and time `t` uniform on [0,1], train

$$
x_t=(1-t)\epsilon+t x^*,\qquad
\mathcal L_{\rm flow}=\mathbb E\,\lVert v_\theta(x_t,t\mid {\rm context})-(x^*-\epsilon)\rVert_2^2 .
$$

Condition the carry field on the corresponding lift sample and legal forecast state. Reconstruct `cA_sample = cL_sample + delta_sample`. Log training versus sampling conditioning, time embedding, solver, step count, random draws and sample count. Evaluate held-out energy score with Euclidean distances, using mean sample-to-outcome distance minus half the mean distance across distinct sample pairs. A linear interpolation does not specify [minibatch optimal transport](https://arxiv.org/abs/2302.00482). Treat learned attention, flow, reflow and coupling as separate changes. An attention bank must define empty and undersized contexts and prohibit future donors.

**Placement-weighted training.** For the optional VaGraM adaptation, freeze a training-only bank of legal fixtures and Q. With a stated placement action, reduce squared errors using nonnegative, normalized coordinate weights derived from the local sensitivity of joint placement utility. Compute a scalar sum over coordinates, then average over eligible examples. Keep the unweighted loss control, restrict bank pairings to supported holds and match teacher access across arms. Never use held-out fixture features.

**Uncertainty.** For two spectral GP heads, bound the complete residual branch including activation and normalization before claiming contraction. A per-layer 0.9 cap alone is insufficient. Recompute the approximate logistic precision on permitted examples for each head at the current reader, trunk and coefficient values. Use the appropriate release mask. A finite cosine map with `sqrt(2/m)` scaling has squared norm at most 2. With unit ridge the feature-space variance is bounded by 2, so the mean-field divisor is at most `sqrt(1 + π/4) ≈ 1.336`. A positive logit stays positive. Uncertainty can support an explicit penalty or abstention rule. Measure false rejection on valid seats and coverage. Never promise that damping alone corrects a high positive mean.

**Planning with particles.** For conditional placement predictions `q_s = u_s × s_s`, let `Tailα` be the mean of the worst α fraction. For eight samples and α = 0.25, use the two lowest values. Fix rounding at other sample counts. A sign-safe extension is

$$
J_{\rm risk}(a)=P_{\rm transport}(a)\operatorname{Tail}_{\alpha}(q_s)
-\kappa_{\rm epi}\,\operatorname{mean}_s(\sigma_s),\qquad \kappa_{\rm epi}\ge 0 .
$$

This is nondecreasing in survival with other terms fixed, strictly so for positive tail mean. The conditional tail differs from the tail of the full return distribution including transport failure. State which is evaluated. Define abstention cost explicitly. Any proposal actor first receives state-only context. Recompute action-conditioned context only after proposals exist. Pin optimizer, elite fraction, update, bounds, common randomness and compute cap. Keep a common-candidate comparison.

**Additional planning authority.** The PDF’s wider offset ±42 mm, height 11–21 mm, light-close target 2–11.5 mm, carry speed 0.5–1.5× and placement corrections ±6 mm, ±3 mm and ±4° remain unqualified as explicit high-level planning variables. The learned actors already control motion and jaw targets within the registered actuator envelope. Adding an independently optimized goal requires a corresponding conditioned actor, action support, calibrated effects and equal authority for competitors. The primary planner commits only the pickup intent before contact. Feedback continues in every actor. A separate post-lift planner may optimize remaining goals, never rewrite the completed pickup. At arrival only placement remains. Register all abort branches. A retry needs a separate budget, set-down procedure, new observation and terminal condition. Report first-attempt and final-episode success separately. Keep a residual over a scripted controller, new contact sensing and solver changes in independent studies.

**Sequential testing and retention.** If the conditional null `E[r_t | past] ≤ θ` is justified on eligible observations for `0 < θ < 1`, a predictable bet `0 ≤ λ_t ≤ 1/θ` gives a nonnegative update

$$
M_t=M_{t-1}\,[1+\lambda_t(r_t-\theta)],\qquad M_0=1 .
$$

Allocate error `α_jr` before each channel and restart, with their sum bounded by the declared family budget. A threshold is `1/α_jr`. Record warm-up, missingness, change-point and restart behavior. A validation average alone does not establish the conditional null. Resetting wealth without charging a restart gives no lifetime guarantee. Detection delay is empirical. An optional null-space adapter may reduce interference. Singular energy retained in a weight matrix cannot guarantee that every previous input or selected action is protected. Keep direct preservation tests and rollback.

<a id="release"></a>

## 14. Release, provenance and definition of done

### 14.1 Compute and reproducibility

Measure parameters by frozen, trainable, shared, adapter and buffer counts. A dense 12,288→64 key projection would add 786,432 weights before bias. Record model and context memory separately. For the original stochastic example, 128 candidates × 8 particles × 3 iterations × 2 flows × 4 midpoint steps × 2 field calls gives **49,152** individual evaluations or **48** batched calls prior to any replanning. Profile feature extraction, memory, rollout, scoring, synchronization and dispatch end to end. Report p50 and p95, peak resident memory, training time and simulator throughput. Treat the review machine’s 49,140 MiB GPU readout as historical. Inspect the device at launch. No 3–6 ms planning promise is inherited.

For the deterministic reference, one full candidate uses at most three learned steps per skill, nine actor decodes and nine model steps before the longer summaries. Multiply by the actual candidate count and record early exits, batch sizes, caching and wall-clock latency. The live policy executes one row per 30 Hz control tick. Report timing with and without rendering, missed deadlines, simulator pauses, policy training and verification costs. A simulated tick rate alone cannot establish real-time control.

Retain a compact release for source and table audits plus a manifest for raw camera records, local-only simulator outputs, frozen visual weights and environment restoration. Report which checks work from Git alone. Provide a replay trace for one success and one miss when available. Every video must link to an attempt, model version, requested and executed action, withdrawal timestamp and terminal verdict. Mark ungraded examples visibly. No highlight montage replaces aggregate evidence. Include an independent learned-execution package that cannot import task scripts, plus a separate demonstration package. Supply per-stage traces and a command-by-command actor replay. Label scripted, assisted and unaided footage distinctly.

### 14.2 Source record

| Input | Scope incorporated |
|---|---|
| Initial *ReviseWAM 2.0 Architecture Design*, 64 pages, SHA-256 `1cbfd1bfe59120178314db8b1ca8c3fcc616067ed354b9848280e86d2b6b3d7a` | Six mechanisms and mathematics on pp. 20–36, interfaces and implementation on pp. 37–48, controls, suites and roadmap on pp. 49–56. Conditional branches preserve the broader research program. |
| *ReviseWAM 2.0 · Pre-implementation review*, 13 December, SHA-256 `e03f3055b8da242f61e5394d6c481a2dce4e996919e16a0e16ba262e622407ce` | Code and evidence audit, attribution controls, corrected equations, sensor boundary, qualification and statistical limits. |
| Expert follow-up and *2.0-Core specification addendum*, 14 December, addendum SHA-256 `20104ce2068043cdc8669c9eee2d5129077a269c5002ec9369c02ff44ce906a4` | Identical execution across model comparisons, bounded continuous actions, independent reader expansion, conditional scoring, deterministic first build, competing repairs and bounded single-launch supervision. |
| Previous official 2.0.0 specification, SHA-256 `481991c7d2254bc5adc3e221411eef207e56b343845ceb5d98ab1015a0447489` | Revision 2.0.1 supersedes the scripted primary path. The full three-policy requirement comes from the project owner. The previous expert review covered the fixed-skill study and the conditional PLACE correction. The new control design still needs empirical qualification. |
| [Master research questions](REVISEWAM_ARCHITECTURE_MASTER.md#s1), [v1.30 handoff](handoff/V1_30.md), [confirmation plan](plans/revision-confirmation.md), [source constraints](training/revision_confirmation/protocol.py) and [sealed confirmation](handoff/CONFIRMATION.md) | Historical authority, reference implementation, frozen evidence and audit requirements. |

**Decisions in this revision.** The mandatory outcomes are learned GRASP, CARRY and PLACE, action-dependent dynamics and autonomous model revision. Imitation with bounded corrective collection, joint-position chunks, the eight-row horizon, one-row execution, visual cadence, stage events, three-step imagination, endpoint summaries and the separate policy-repair stream are reference engineering choices. The high-level pickup bounds, seven-goal panel and 176-attempt cap carry forward from the addendum. The cap applies only to Section 8. These choices have no v2 performance evidence yet.

**Numerical launch dependencies.** Before acquisition, specify actor training and qualification allocations, correction availability and stop limits, permissible motion rates, image age, handoff tolerances, judge coverage, interaction budgets, rollout loss weights and minimum competence. Before a registered study additionally lock disjoint role assignments, interventions, statistical power, repair thresholds, retention limits, revision caps and the confirmatory analysis. An incomplete profile cannot start. No pilot on the old scripts can stand in for qualifying learned policies.

### 14.3 Exit criteria

| Release | Evidence required to call it complete |
|---|---|
| **Implementation-ready specification** | The architecture, boundaries, decisions, experiment exits and tests in this document. |
| **M1 · Instrumentation** | Parent integrity and teacher replay, target and camera alignment, observable failure branches, disjoint roles, feedback isolation, finite manifests and tested recovery. |
| **M2 · Learned behavior** | All three learned actors have individual and chained qualification receipts. Execution works with the teacher removed. The 176-attempt development plan has a lineage-checked decision for each probe. |
| **M3 · Learned world model** | Fresh A/B lineage for the frozen actors, measured action effects, three step models, handoff predictions, frozen K=0 reference, eligible K=1 alternative, fixed-actor controls and decision replay. |
| **M4 · Autonomous revision** | Qualified automated feedback, blind streams, model-only comparison, separate execution-repair study, independent verification, compatibility checks and atomic rollback. Include cases in which KEEP wins. |
| **M5 · Conference evidence** | One sealed confirmation per registered comparison, independent physical grades, complete denominators, old wins lost, costs, causal ablations, reproducible artifacts and an explicit verdict per research question. |

**First implementation action.** Build the isolated observation-to-command recorder and a teacher-free executor. Replay the three legacy goals on the demonstrator side and check one recorded action against the next measured packet for each skill. Then train and test the three policies on familiar tasks. The first decisive demonstration is an unaided attempt from a fresh reset through withdrawal, with a trace showing exactly which learned policy issued every command. Only a qualified bundle can support the world-model and revision experiments.
