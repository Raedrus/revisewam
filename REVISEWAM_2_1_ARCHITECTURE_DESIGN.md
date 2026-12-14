# ReviseWAM 2.1 · Learning what to predict and when to act

**Architecture and implementation specification · 14 December 2026 · Franka Panda in Isaac Sim**

| Decision | Contract |
|---|---|
| Research objective | Can a downstream failure teach a robot a distinction it should have forecast earlier, using pickups recorded before the failure was known? Can it decide when that information becomes useful and whether another repair would work better? |
| What learns | Three visuomotor policies, their short and long action effects, the hand representation, placement consequences, and a controller that chooses the next skill from perceived progress. A separate revision process can change a bounded part of that system between episodes. |
| Primary test | From the same frozen actors and old archive, improve **first-attempt physical seating on fresh draws** over the strongest equally informed explanation. Count refusals, aborts, invalid handoffs and abstentions. |
| Status | **Design for implementation.** No 2.1 training, live routing, autonomous repair, or confirmation result exists. Milestones M1–M5 below are evidence requirements. Proposed numbers are development defaults or resource envelopes unless identified as measurements. |
| Scope | A supplied library of GRASP, CARRY and PLACE. The robot learns how to execute them and which to invoke. Discovering an unlimited library of new skills remains outside this study. |

[Research claim](#claim) · [Evidence](#evidence) · [System](#system) · [Motor learning](#motor) · [Feedback](#feedback) · [Perception](#vision) · [Dynamics](#dynamics) · [Retrospective learning](#revision) · [Skill selection](#routing) · [Autonomous revision](#autonomy) · [Experiment plan](#experiments) · [Build and tests](#build) · [Method lineage](#lineage)

### The experiment that would change our minds

A tab reaches a new rack. Two holds that the old model treats as equivalent now have different consequences. The robot first tests whether better scoring of its existing information is enough. If that fails, it learns a new way to read its hand from placement experience. It uses that reader to ask a new question of old, rack-free recordings. **Could the consequences of those holds already have been distinguished before the fingers closed?**

The answer can be different for different failures. If the distinction was predictable at reset, the robot can choose a different grasp. If it becomes predictable only after lift, it can change a subsequent decision while preserving the original grasp. If the information arrives after the last useful decision, it should leave the earlier forecast alone. If the jaws close again during withdrawal, changing the grip representation might be the wrong repair altogether.

The decisive demonstration would show the **same system** making these different choices on blind streams, including a stream on which it correctly changes nothing. Each change must survive comparison with its alternatives. A successful video alone cannot answer this question.

<a id="claim"></a>

## 1. Research claim and the three questions

The proposed contribution is a procedure for **discovering a missing sensor distinction, testing how far back it can be predicted, and assigning it to a decision where it improves the outcome**. Two forms of memory make this possible. Its motor controller maintains causal state within an attempt. Its archive preserves what earlier sensors actually recorded so later learning can change the targets of prediction. Neither memory can supply an observation that was never captured.

| Question | Required demonstration | Result that limits the claim |
|---|---|---|
| **RQ1 · What should change in the model?** | A downstream constraint reveals extra hand information beyond a strong old-code readout. Reading old pickups again and forecasting the added information improves fresh early decisions with zero new upstream fit trials after the shift. | A wider scorer matches it, the target cannot be read from A, or the information helps only after lift. Report the strongest supported result. |
| **RQ2 · Why use an action model?** | With identical action sets and frozen actors, changing a candidate command changes predicted effects in the measured direction. Modeling those effects improves both grasp intent and live skill decisions beyond direct policies, retrieval and skill-level transitions. | Accurate motion reconstruction, matching a fixed sequence, or beating an intentionally corrupted model alone is insufficient. Report intent and routing separately. |
| **RQ3 · Can the robot decide what to revise?** | Without a supplied fault identity, detect a discrepancy, choose KEEP or a scoped repair, verify on fresh starts and retain prior capability. Test the resulting choices against independent alternative repairs. | A human chooses the fork, an alarm substitutes for attribution, or the system improves only when given the shift identity. |

**Primary scientific comparison.** Test RQ1 and RQ2 first with motor policies, action set, public goal, contact physics, attempt limit, safety constraints and sensory access held fixed. Run autonomous model revision with those same restrictions. Compare learned changes to motor policies and to the router separately. Report any gain from a new actuator interface, additional candidate, extra sensor or retry under its own intervention.

**Design authority.** This specification combines the [2.0.1 architecture](REVISEWAM_2_0_ARCHITECTURE_DESIGN.md), [2.0.2 progress requirement](REVISEWAM_2_0_2_PROGRESS_ADDENDUM.md), the 14 December expert proposal and the local audit. Its contracts govern the next build. The earlier documents remain authoritative for replay of their versions. The 2.0.1 fixed scheduler becomes a comparator. The 2.0.2 requirement for perceived skill choice remains mandatory. The earlier [master](REVISEWAM_ARCHITECTURE_MASTER.md) records the research history.

<a id="evidence"></a>

## 2. Facts that changed the design

| Closed observation | Consequence for 2.1 |
|---|---|
| [Original development run](reports/revision-v2-20261214/README.md) and [command audit](reports/revision-v2-diagnosis-20261214/motor.json) reproduced 28,786 dispatched actor decisions across 52 recorded trials, including every featured execution. | Preserve sensor-only control and replay. The skill order and external guards were engineered. Replay establishes provenance, not generalization. |
| [Qualification audit](reports/revision-v2-diagnosis-20261214/README.md) found 13/42 visual wins and 10/42 with final jaw clearance. The latter falls below 11 required and reverses the earlier checkpoint ranking. | Use one completion function everywhere. Preserve both historical results. Neither checkpoint inherits qualification for 2.1. |
| [Choice panel](reports/revision-v2-20261214/CHOICE.md) yielded 5/16 selected seats, 4/16 for fixed +12 and only 6/16 with any winner. The 16 selections comprised five seats, eight withheld openings and three reclosures. The four limit stops were among unselected alternatives. | At most one more menu was solvable by reranking that panel. Include the centered intent in every new main comparator. Its 6/8 old B validation seats came from a different study. |
| All 24 negative outcomes after observed opening in B fit comprised 14 withdrawal aborts and ten reclosures. B validation had five and four respectively. [Branch records](reports/revision-v2-diagnosis-20261214/causes.json) | The geometric seat head needs actual **clear withdrawals with visually distinguishable misses**. More failed motions alone cannot supply them. |
| The transfer study had 24 starts, five reviewable pairs, two accepted negatives and three abstentions. All three apparent positives failed independent physical checks. The old judge's 16 validation misses all had zero orange area in the near crop. | Measure review eligibility and coverage separately. Admit no geometric labels for unsupported images. Use challenging negatives in a separate judge study. |
| [Vision audit](reports/revision-v2-diagnosis-20261214/fixture.json) reproduced all 128 B crops. The 11 mm guide shift remained visible. Exchanging only the rack changed 0/16 choices. [One-pixel perturbations](reports/revision-v2-diagnosis-20261214/sensitivity.json) flipped 100/384 wrist checks, zero fixture checks. | Spatial detail and fusion deserve separate tests. This shows sensitivity and weak use of V. It does not establish gradient starvation or implicate DINOv2 alone. |
| [Dynamics audit](reports/revision-v2-20261214/MODEL.md) improved two-command agreement within one exposure from 0.57/2.28/0.73% to 57.48/57.88/37.52% with the real actor update. The command-blind version reached 53.45/51.37/36.88%. | Use the recurrent update. Test causal action dependence separately. Future camera features and long delayed effects remain unsolved. |
| [Progress prototype](reports/revision-v2-diagnosis-20261214/progress.json) had zero entries with two supported options. Direct recognition matched 112/112 boundaries. Shuffling successors improved agreement from 82 to 99. [Transfer](reports/revision-v2-diagnosis-20261214/progress-transfer.json) produced 76/76 forecast abstentions. | A useful router must face real decisions between different skills. Evaluate feasibility, prediction, choice and execution separately. |

### Two source-level corrections

The [PLACE target](training/revision_v2/control_data.py#L15) is an **absolute per-finger position**. Only the seven arm channels are deltas. In the parent fit's 140 demonstration caches, 60 trajectories requested opening. There were **6,323 supervised rows strictly after the first opening**, including 60 finish events. The [refit](training/revision_v2/refit.py#L59) retained those trajectories. The missing data were corrections on the **learner's own** post-opening states. Of the 28 [teacher queries](training/revision_v2/corrections.py#L24), six stopped at opening and 22 left the trusted prefix. On all eight final comparison reclosures, every overlapping proposal for the last dispatched jaw command was below the opening threshold. Averaging those proposals at that instant cannot by itself reverse the command. A different closed-loop trajectory remains possible.

The proposed 55 mm PLACE anchor is too early to represent release in nine ticks. I measured the interval from the first pre-command fingertip height below 55 mm to the first requested total gap of at least 45 mm on the sealed **2.0.1** traces. No simulator pose or outcomes enter this diagnostic.

| Historical cohort | Starts crossing 55 mm | Requests | Earliest / median / latest delay in ticks | Requests inside ticks 0–8 |
|---|---:|---:|---:|---:|
| Old B fit | 96 | 51 | 47 / 69 / 124 | 0 |
| Old B validation | 32 | 18 | 49 / 61.5 / 99 | 0 |
| Menu alternatives | 48 | 19 | 47 / 66 / 121 | 0 |

One comparison request had no confirmed opening. In B fit, the median remaining dispatched interval after the first request was another **103 ticks**. The architecture therefore predicts more than one decision window and models the intervals between them. These historical timings motivate a design change. They are never clocks, offsets or event annotations supplied to a live network. [Reproduction notes](#timing)

<a id="system"></a>

## 3. System and information flow

```mermaid
flowchart TB
  subgraph live["One live attempt"]
    S["Current RGB, joints, previous command and public goal"] --> P["Shared progress belief"]
    P --> C["Candidate skills, intents and entry support"]
    C --> D["Predict effects using each frozen actor and its dynamics"]
    D --> G["Forecast the hold from available evidence"]
    S --> V["Spatial fixture tokens"]
    V --> Q["Opening, clearance and seat predictions"]
    G --> Q
    D --> Q
    Q --> U["Compare continuation values and seal one decision"]
    U --> A["Invoke or continue one learned actor"]
    A --> S
    U --> T["Stop or abstain"]
  end
  subgraph offline["Between attempts"]
    B["B • independent placement observations"] --> R["Discover a hand distinction"]
    R --> H["Freeze reader and reread old hand observations"]
    X["A • rack-free pickup archive"] --> H
    H --> F["Test forecast at reset and after lift"]
    F --> K["Compare repairs with KEEP on new draws"]
    K --> W["Verify once and commit or restore"]
  end
  A --> J["Separate settled RGB review and encoder events"]
  J --> B
  W -. "next version" .-> D
  W -. "next version" .-> Q
```

Only an eligible B collection can create a B training example. A feedback record from a selection, verification or confirmation attempt remains in its own role. The independent physical evaluator has a separate write-only input stream from the simulator and **no return path** to the diagram.

### 3.1 Who may see what

| Consumer | Permitted inputs | Information withheld |
|---|---|---|
| Setup and allocator | Scene geometry, initial perturbation, anonymous assignment, cameras and reset ancestry | No identifying filenames, seeds, fixture tags, gap values or stage indices cross into model tensors. |
| GRASP, CARRY, PLACE | Current designated views, causal joint history, last applied targets, observation age, public skill goal, measurements since invocation | No teachers, privileged pose, contact, script flags, remaining time or future images. |
| Shared router | Identical view set for every candidate, past measured motion, public task, history of sensor events and own actions | No supplied stage, demonstration fraction, last-skill shortcut, hidden feasibility, scripted transition table or downstream verdict. |
| Pool A learner | Rack-free pickup views, intent, public transit goal, motion and hand observations, eligibility masks, sealed reader function | No nest features, Q gradients, fixture identity, B outcomes, preparatory tags or old evaluation records. |
| Pool B learner | Measured hand at entry, nest image, public goal, permitted PLACE trajectory and stage outcomes | No pickup command, pickup imagery, upstream history, instructor offset, reset identity or privileged label. |
| Visual reviewer | Anonymized empty and settled review images, fixed camera calibration and quality flags | No actor, proposed action, jaw history, model scores, metadata, geometry truth or physical grade. |
| Revision service | Sealed causal residuals and permitted fit records, paired sensor feedback and costs | No shift tags, simulator grades, delayed audit winners or confirmation feedback. |
| External audit | Post-seal poses, geometry, velocities, collision diagnostics, assignments and measured outputs | No calibration, filtering, reward, policy or model selection, automatic stopping, training or promotion by these values. |

The independent audit can invalidate a scientific claim or rule out a mechanism. It cannot silently turn a failed trial into a label or nominate the next model. Keep the historical three-second signal diagnostic only. No manual per-episode approval is required. If the feedback instrument is unqualified the affected study closes as insufficient.

### 3.2 Task, clocks and packet schema

Preserve the 90 × 24 × 12 mm keyed tab, calibrated right station, camera mounts, friction, solver and motor limits of the [parent scene](sim/revisewam_v2/scene.py) for the primary comparison. Public destination `(0.340 m, 0.115 m, 0 rad)`. Pickup intent `(x_mm,z_mm)` has signed RGB-axis offset in [−12,+32] and absolute tip height in [13,17]. React to a visible new fixture without an ID. Use an independently validated evaluator envelope before admitting a new geometry.

| Payload | Shape and conventions |
|---|---|
| `Observation21` | Synchronized 1280 × 960 workspace and wrist RGB, exposure identifiers for causal alignment, five measured nine-joint readings, previous accepted nine-target vector, valid masks and frame age. At reset use the actual rest target. |
| `Views21` | Four physical fields of view in fixed order, workspace pickup, wide wrist, narrow wrist, rectified nest. First three at 128² for compatibility. Preserve the 384 × 256 rectification and native frames for re-encoding. Do not reconstruct it from the old square crop. |
| `Intent21` | Candidate offset and height, public destination, signed axis from RGB. Convert to SI once. Absolute target XY equals sensed tab centre plus requested offset along the sensed axis. |
| `Decision21` | Input digest, proposal set, feasibility and reason masks, calibrated factor scores, predicted durations and effects, option, intent, bundle hash, timestamp before dispatch. The control packet contains only allowed numerical inputs. |
| `Motor21` | Eight proposed arm increments, jaw-mode logits and event logits per invocation, accepted target, clamp reason, measured result, actor reset or continuation and all masks. Archive proposal rows even on a veto. |
| `Review21` | Empty and settled near/top images, anonymized crop hashes, valid/unknown flags, judge version, raw decision, separate actuator evidence and completion label. |
| `Audit21` | Independent terminal grade and checks after settlement, linked only through an opaque key. No import by inference, training, feedback or the revision backend. |

Use 120 Hz physics, 30 Hz control, nominal 10 Hz camera refresh and synchronized boundary exposures. If no new image exists, reuse the last completed exposure and its age. On a requested handoff obtain fresh evidence for **all** candidates. No stage-specific camera request may reveal which option is expected. Retain native full-resolution sensor history on all training roles needed for later relabeling. Log missing frames explicitly and preserve all terminal failures.


<a id="motor"></a>

## 4. Learn motor policies before measuring world-model gains

### 4.1 Actor interface

Keep [the recurrent actor](training/revision_v2/actors.py) as the reference. Start with PLACE because its original target set contains exactly 2 and 40 mm per finger. Hold the GRASP and CARRY checkpoints fixed in the first experiment. Test the full three-actor variant only after the PLACE attribution test.

| Head or state | Implementation |
|---|---|
| Visual evidence | 24 features from a small spatial branch and frozen DINOv2 context. GRASP uses pickup and wide wrist, CARRY uses wrist and hand, PLACE uses nest and hand. Freeze actor encoders separately from planner V. |
| Observation | Parent 70 features including 24 visual coordinates, plus one causal bit for 71. A 96→56 observation network feeds the 40-unit GRU. Append the original 24 pose, velocity, finger and context coordinates to obtain `b_actor[64]`. |
| Goal and output | A 12-feature goal residual enters the 128-wide decoder. Eight rows of seven arm coefficients, three gripper logits and three event logits. Use the damped inverse Jacobian for six pose increments plus the redundant joint residual. |
| Gripper | CLOSE = 2.0, LIGHT = 10.7, OPEN = 40.0 mm **per finger**. PLACE masks LIGHT during training and dispatch. CARRY retains only modes represented by eligible training examples. Unsupported modes receive no implicit permission. |
| Events | Continue, finish or abort. A finish asks the router to reconsider. Vetoes and numerical limit stops are separate events. Never train an actor to predict a scripted stage index. |

The additional bit is **confirmed opening since a measured closure in this invocation**. Track `closed_seen`, `request_pending`, `opened_once` and the previous accepted target in causal runtime memory. A wide initial GRASP jaw does not count as a release. Update only after the preceding command has a measured response. The bit is an input. It never forces an action. Preserve event state while continuing the same invocation, clear it on new invocation and maintain a separate irreversible episode attempt ledger. Compare a memoryless head, the bit, and a hard release latch as a labeled engineered control. The main actor must learn when to open and how to stay open.

The [GRASP teacher](training/revision_v2/demonstrator.py) ramps through intermediate widths. To retain its approach, use piecewise-linear soft labels between adjacent mode anchors during the ramp and a separately measured, task-independent slew bound if needed. Verify commanded versus measured stroke, grip and lift before adopting quantized GRASP. A version with bounded continuous GRASP and categorical PLACE is permitted if discretization hurts pickup. Keep actor variants matched across competing planners.

### 4.2 Supervision and corrections

Use only lineage-cleared `demo_fit` examples for initialization. Reuse the 140 original expert demonstrations where their inputs are reconstructible. Collect new training-only roll-ins for recovery. One step of a learner action and query shares the same pre-action RGB, encoders, previous command and history. The teacher may provide a corrective label only from a genuinely resumable state. If it cannot resume, preserve the failure and the reason. Never replay a scripted withdrawal while pretending it originated from that learner state.

For a real demonstration, future arm row `h` targets `issued[t+h,:7] − q[t,:7]`. The gripper label comes from the absolute issued setpoint. A length-eight target requires eight observed valid expert steps within the skill. **One teacher query supervises one row.** A query can label a finish only if the teacher truly made that decision from the recorded state. A separately executed expert continuation gets its own child trace, cost and source. Its actions are ineligible for an unaided score.

For valid rows use the parent's geometric weights `[1,.5,.3,.2,.15,.10,.08,.05]`. Normalize each component by its own valid weight. Let $m_h$ be the target mode and $d_h$ the event. The starting objective is

$$
L_{\pi}=\overline{L_{\rm arm}}+\overline{L_{\rm tip}}+
1.2\,\overline{(1+5\,I_{\rm switch})\,{\rm CE}(m_h,\hat m_h)}
+0.04\,\overline{{\rm CE}(d_h,\hat d_h)}.
$$

Use Huber losses in parent joint and local task units. Measure switches against the preceding demonstrated command when known. Ignore ambiguous mode transitions in the bonus. Focal loss with exponent 2 and intervention weighting are single-factor challengers. Balance demonstrations and corrections by independent roll-in first, then by observed phase. When a source class has no samples, mask and renormalize the remaining weights. Do not convert an uncorrected learner command into an expert label.

Acquire descent, release response, upward withdrawal and late withdrawal corrections, including stalls and early reclosure. Log per-phase coverage. Compare at the same update and query budget. Start with the freshest predicted row for arm, jaws and events. If testing temporal averaging, convert old arm deltas back to absolute targets using **their original reference joints** before combining forecasts for the same tick. Discard proposals from other invocations and mode transitions. No chunk averaging of discrete jaw modes in the primary policy.

### 4.3 What counts as motor progress

At each 30 Hz decision, check finite inputs, joint limits, the 0.09 rad increment limit and 0–0.040 m per-finger target range. Keep the [parent guard](training/revision_v2/executor.py#L74) and record raw requests, applied commands and guard vetoes. Maintain cumulative caps of 480/260/370 ticks for GRASP/CARRY/PLACE across interruptions. A guard cannot finish a skill. Qualification runs in an isolated worker with no teacher, grader or task routines available.

Measure assigned-intent contact response, corroborated lift, carry, handoff validity, refusal, requested and measured openings, transient reclosure, final clearance, end-to-end seats and losses on previously successful starts. Preserve the teacher, time replay, per-skill visual masking and one-row actor controls. A categorical head mechanically prevents many out-of-range requests. A decrease in clamp count alone earns no learned competence claim.

<a id="feedback"></a>

## 5. A single feedback contract, with separate instruments

### 5.1 One reducer for all stages

Define `reduce_events(trace, visual) → EventRecord21` once. Acquisition, qualification, data loaders, training, monitoring, SELECT, VERIFY and reporting must use it without local overrides. Every event is true, false or unknown, with evidence time, eligibility, reason and version. Record PLACE entry explicitly. External task scoring remains independent.

| Symbol | Definition and mask |
|---|---|
| $L,C,A$ | Measured lift, carry execution and valid arrival. A blocked handoff is a terminal non-seat for the attempt. Missing evidence for the physical transition is masked, never imputed as a drop. |
| $D$ | An accepted PLACE request from a measured closed state crosses 45 mm total opening. Preserve premature calls and refusals. |
| $O$ | A corresponding measured total gap reaches 45 mm after the request during PLACE. Confirmed refusal is zero. A contradictory or incomplete response is unknown for this target and logged separately. |
| $H$ | From first confirmation through settlement the gap remained at least 45 mm. Track every recrossing. This is a persistence diagnostic and a possible training target, separate from final clearance. |
| $W$ | After $O$, the actor completes withdrawal without assistance or abort, then holds the last target for 45 ticks. At settlement tip height is ≥90 mm and total gap ≥45 mm. A known post-opening abort or final reclosure is zero. |
| $S$ | Given $O=W=1$, an independent settled RGB judge calls a seat or miss. Unsupported, occluded or contradictory evidence is unknown. Raw visual calls remain visible even when the actuator failed. |
| $Y$ | Known task failure at any required stage gives zero. A full eligible chain with a seat gives one. Otherwise retain unknown, including missing review after eligible clearance. Abstention consumes the attempt with zero task credit. |

A withheld release can be correct for an obstructed hold. Do not maximize opening frequency. Admit $W$ targets only after a confirmed opening and $S$ only after a confirmed opening and clear withdrawal. A settled non-seat after release with clear jaws teaches geometry. An abort teaches execution. If either class is absent, record its frequency with a smoothed fallback and mark the head unqualified for discrimination.

Regression fixtures must recover 13 raw visual positives, ten final-clearance completions and nine uninterrupted openings among those positives in the 42 historical qualifications. Reproduce the two validation rankings and the contradictory request without using them for new selection. A transient dip followed by recovery affects $H$ separately. Freeze the policy for missingness before collecting.

### 5.2 Handoff sensing and capability are different questions

[The old handoff](training/revision_v2/handoff.py) fits a horizontal 90 mm silhouette from two vertical extrema. Historical A lost 65 of 224 arrivals to that check. The separate [CARRY compensation](training/revision_v2/actors.py#L42) fits an offset from lift pixels. Keep compensation frozen while evaluating a new handoff sensor. Replace one at a time.

![Recorded wrist contours and the horizontal-span failure](reports/revision-v2-diagnosis-20261214/handoff.png)

`MultiViewHandoff21` takes wrist patch tokens, a wrist-detail crop, the hand region in the workspace view, finger history and calibrated pose. Compute a camera-validity mask, hand-relative tab centre and axis estimate where identifiable, log scale and uncertainty. Keep a wrist-only control. Project a hand-centred region using public FK. Mask or test the workspace branch for fixture shortcuts. No assignment IDs. The rack-free upstream predictor and primary CARRY policy never require fixture-specific evidence.

The old estimator returns XY or failure. It cannot supply reliable XYZ targets or negatives for its own failures. Use camera-calibrated multiview correspondence when independently visible, reprojection and held-out-view consistency, and blinded sensor annotations of possession or ambiguity. Reject degenerate triangulation and low visibility. Fit uncertainty on disjoint sensor references. The old estimate is a weak XY control. A disagreement or invalid old fit remains unlabeled until there is independent evidence. If depth is unidentifiable, emit unknown. Treat rigid consistency as a soft prior only on evidence of stable hold. Slip is a quantity we need to preserve.

Measure accepted-valid, false-accept, false-reject and unsupported counts on free, supported, clipped and occluded examples. Report the old frozen estimator on identical frames. A sensor-valid arrival can still be a poor entry for a given actor. That actor's capability is learned separately from executed outcomes.

### 5.3 Visual judgment before any live revision

![Five transfer cases and a positive reference](reports/revision-v2-diagnosis-20261214/judge.png)

Keep the old [silhouette reviewer](training/revision_v2/visual_judge.py) as a control. For `VisualJudge21` record **both** empty-nest near and workspace references before the attempt, with the same two views at settlement. The [parent collector](training/revision_v2/collect.py#L89) persists the comparison camera at settlement only. Add the missing reference capture in 2.1. Never substitute a later attempt's reference. A missing pair disables the difference branch and requires a separately qualified fallback or unknown.

Register by calibrated static background, preserve aspect with padding and a valid-pixel mask, and encode RGB plus edges in shared before/after convolutional streams. Fuse signed changes, local associations and visibility across both views. Train a three-way seat/miss/unreadable reviewer on anonymized visual decisions with an independent second read for hard cases. Store both decisions and disagreements. A frozen patch branch is a challenger. Prequalify the blinded reference process itself. Neither simulator labels nor a classifier trained on simulator verdicts may supply reviewer truth.

Include empty racks, flush seats, perches, tilted and lateral escapes, released misses, obstruction, occlusion and changed lighting. Setup can stage examples. The staged condition never labels an image. Reserve independent, naturally executed trials for transfer. Keep fit, threshold calibration and challenge separate. Only clear eligible cases contribute to geometric seat learning. Report all of

- settled / starts, accepted / settled, accepted / starts and accepted among eligible clear withdrawals,
- false seats / reference misses, false seats / accepted seat calls, missed seats / reference seats, unknowns by mode, and independent physical disagreement after sealing,
- exact denominators, disagreements between reviewers and coverage on each intended deployment regime.

A perfect reviewer could have accepted only five of the earlier 24 transfer starts. Do not spend a second placement study to calibrate a reviewer on another mostly empty panel. Use dedicated review scenes and a separate live qualification. An observed zero false seats is a count. Under independent Bernoulli sampling, zero among 48 negatives still admits a one-sided 95% upper bound of 6.05%. A bound below 1% needs at least 299 independent negatives with zero errors. Repeated views of one scene do not increase that sample size.


<a id="vision"></a>

## 6. Learn how a hold interacts with a fixture

![Real workspace, rectification and guide contrast](reports/revision-v2-diagnosis-20261214/fixture.png)

### 6.1 Keep the hand and the destination separable

**Reader R.** Use the [K=0 hand reader](training/world_model/models_v2.py#L225) as the reproducible starting point. Encode the hand crop through a coordinate-aware CNN, frozen DINOv2 16 × 384 pooled tokens, and 4 × 5 finger features from five measurements. Use independent branch normalization and report branch-specific variance and gradient norms. Produce $c_0\in\mathbb R^4$. R receives no destination. Audit the visible background for unintended rack clues by changing the background while preserving the hand in diagnostic controls. Compare wrist registration perturbations with actual grip changes. Never train invariance to a real slip by indiscriminately shifting the tab relative to the fingers.

**Fixture encoder V.** Rectify the calibrated 160 × 104 mm window once. Preserve the 384 × 256 raster aspect. That 3:2 raster is close to the physical ratio, not identical. Track the image-to-plane transform and use calibrated plane coordinates as channels.

| Path | Operation | Output in width × height × channels |
|---|---|---|
| Local | 192 × 128 RGB plus XY, two padded 3 × 3 stride-two convolutions with 32 and 64 channels and SiLU | 48 × 32 × 64 |
| Context | Frozen DINOv2 ViT-S/14 on 336 × 224, discard special tokens, project 384→64 and normalize | 24 × 16 × 64 |
| Fusion | 2 × 2 pool local features, concatenate with context and XY, project 130→64. Keep the **unpooled** local path for a second attention pass. | 384 context tokens and 1,536 local tokens |
| Readout | Four learned, coordinate-conditioned queries attend to the context grid then the local grid. Project to 32 channels and pool a separate global context. | $V_s[4,32]$ and $v[32]$ |

The guide shift spans about 3.3 local cells and 1.65 context patches. This is a sampling calculation, not a resolution guarantee. No slot is given a guide coordinate, side label or collision truth. Any anatomical interpretation of a learned slot requires occlusion and swap evidence.

### 6.2 Factor placement by the failure that can actually be observed

At valid PLACE entry predict $p_O$, $p_{W\mid O}$ and $p_{S\mid O,W}$. The total placement score is

$$
Q(c,V,f_P) = p_O\,p_{W\mid O}\,p_{S\mid O,W}.
$$

Here $f_P[64]$ is the model's predicted PLACE summary at decision time. A separate entry generator maps the predicted hold, visible fixture and public destination to plausible PLACE initial conditions. Its reference targets are the first recorded PLACE packets in B. A measured-hand test substitutes the hand observation only. Live routing can use its actual current observation. No realized future trajectory, opening event or settled image enters a pre-contact score.

Form $u={\rm Attn}(W_qc,W_kV_s,W_vV_s)$ and $b=(W_c c)\odot(W_fv)/\sqrt{32}$. Concatenate separately normalized $[c,v,u,b,f_P]$ and read three logits. Use one shared candidate-independent fixture encoding per exposure. Reinstate the [earlier multiplicative interaction](training/world_model/models.py#L260) before testing cross-attention. Evaluate four nested controls on the same data and teacher-free policies.

1. Parent square V with concatenation and the new factor masks.
2. Rectangular V with the same concatenation.
3. Parent V with multiplicative interaction.
4. Rectangular V with multiplicative interaction, then add slot attention as a separate contrast.

The default loss is separately normalized masked BCE for each factor. On paired B training examples add a small ranking term on **actual measured pairs**. For each eligible factor compute the signed difference in log probability on discordant outcomes. For the joint event use the sum of the three log probabilities. Penalize wrong ordering with softplus and keep the proper-score terms on all observations. Never add logits to represent a joint probability.

A shared pickup request does not guarantee a shared hold. Prefer independently repeated, matched pre-PLACE preparations across fixtures. If using a common simulated starting state, separate the scene intervention from the model, verify equivalence using permitted hand pixels and encoders, charge each branch and keep descendants together. Use same-fixture repeats to set sensor equivalence margins on fit data. An unexecuted image substitution has no outcome label. Preserve mismatches in coverage and in the end-to-end denominator.

**Readout tests.** Report signed paired effect, false reversals on concordant controls, log loss, Brier, calibration, fixture-only and hand-only changes, one-pixel shifts, and whether rankings and actual first choices improve. A forced probability flip is neither necessary nor sufficient. Require an improvement on attributable differences beyond ordinary within-fixture variation. Include balanced fixture/hold crossings so a fixture-only classifier cannot solve the panel.

**Conditional experiments.** If saturation persists, test a masked squared-logit penalty, then targeted wrist-feature dropout, then gradient modulation with branch-specific diagnostic heads. Each needs its own ablation. An interaction can be useful even when neither marginal predicts the label. A weak unimodal probe alone must never suppress a useful branch. Start with calibration and across-seed disagreement. Test SNGP only if uncertainty improves held-out risk versus coverage. A residual norm cap of 2 does not imply a lower distance bound. A contractive residual branch requires a verified bound below 1 on the whole residual map. Refit any precision cache when representations change. Positive-logit damping toward 0.5 cannot force a reliable rejection.

<a id="dynamics"></a>

## 7. Predict what these particular policies will do

The model must predict an actuator command's measured effect and then run the same learned motor policy on its imagined observation. Directly regressing the next policy memory remains a control. The long-range endpoint model remains a serious competitor.

### 7.1 State and one-step transition

The parent 83-value vector $[b_{\rm actor}^{64},q^9,u_{\rm prev}^9,\mathrm{age}]$ remains a comparison feature. **It is insufficient as the entire new simulation state.** Also maintain the latest projected visual feature $v_t^{24}$, causal event memory, previous measured history, fixed invocation context, public goal, validity, guard counters and the router belief. Name fields explicitly. Dimension checks must fail if one is silently missing.

For each skill $j$, decode the freshest action and finish event, apply the same clamps and vetoes as execution, then predict

$$
(\Delta\hat q,\ \Delta\hat v,\ \hat l_{\rm outcome})
=D_j(x_t,v_t,\ell_t,\tilde u_t-q_t,g_j),
\qquad (9+24+3=36).
$$

The three auxiliary outcome logits estimate continuing, reaching a valid exit, or a known failed exit after an applied action. Unknown observations are masked. Those logits cannot issue commands or replace the actor's event. Separate the actor's pre-action abort from an applied command followed by a finish. No privileged contact classifier.

1. Integrate the predicted nine measured joints. Keep raw and bounded values and flag excursions outside the validated domain. Derive tip position, orientation, damped inverse and total finger gap analytically. Extend [PandaFK](training/world_model/models_v2.py#L27) with the [orientation calculation](training/revision_v2/state_consistency.py#L32).
2. Carry the last visual feature unchanged until the next scheduled exposure. On an ordinary refresh predict $v_{t+1}=v_t+\Delta\hat v$. Handle forced handoff exposures explicitly. At a change of skill predict the *new* skill's feature and context in its own coordinates. Never add deltas between two different encoders.
3. Advance causal flags and measured differences. Run `actor.observe` with the predicted measurement, applied command, next feature and original recurrent memory. Recompute the deterministic state coordinates. Reset at a true switch. A continuing skill retains its context and state.
4. Advance the identical guard and first-attempt ledger. Absorb failure once. If a branch predicts contradictory evidence, preserve uncertainty rather than manufacturing a release.

Train on observed applied actions first. Unroll 2, 3, 6 and 9 ticks with joint loss, exposure-masked visual loss, exit loss, actor-command and mode agreement, and recurrent consistency. Freeze actor weights **without detaching its input derivatives**. Categorical decisions, thresholds and guard masks are discrete. Backpropagate within the selected trajectory through continuous computations, supervise categorical decisions by proper losses and enumerate alternative modes only under an explicitly budgeted variant. No claim of unbiased gradients through an argmax.

In open-loop replay, use the actual command sequence. In closed-loop re-decoding, report agreement through the entire prefix and censor factual successor supervision after the first unmatched action. Never assign the recorded end state to an imagined action that was never executed. Cover refresh boundaries and skill switches separately. Reuse the parent tolerances of 0.1 mrad per joint and 0.02 mm per finger for a strict continuity metric. Also report continuous errors and exact event agreement.

### 7.2 Long intervals and short decisions

The new design uses a **learned distribution over event timing**. A jump predicts the next decision region and its entry conditions, a short rollout models the interaction, and another jump accounts for the remaining trajectory. Never use a fixed offset measured from the old release log.

| Skill | Observable supervision in training traces | Outcomes that must remain possible |
|---|---|---|
| GRASP | Jaw motion onset, change in measured finger motion, transition into lift | No capture, stable hold, different slide, timeout |
| CARRY | Transit direction or acceleration change, approach to the public destination and late stabilization | Stable hold, slip, uncertain handoff, failure to arrive |
| PLACE | Descent slowdown or reversal near the lowest region, opening opportunity or refusal, late upward withdrawal | Withhold, release, reclosure, limit stop, clear miss, clear seat |

Use training-only event annotations extracted from RGB, encoders and applied requests. The PLACE low-region reference is a kinematic minimum or sustained slowdown on a valid descent, whether the actor opens or refuses. Define late withdrawal by upward progress relative to that low region. Include a no-event or censored branch. Do not center every positive window on an observed future opening while assigning negative windows arbitrary times. Freeze event extraction on training data. Test whether the low-region window actually covers the onset and the later window covers reversals. If coverage fails, report the gap and compare the direct endpoint model.

For each region, predict the probability of reaching it, a discrete time-to-region distribution including no arrival, a sensory entry distribution and a terminal continuation. During planning choose timing hypotheses solely from the current state and candidate. Start with up to two nine-tick windows per skill, one around interaction and one around the late consequence. Avoid double counting overlapping windows. For a no-window path use the calibrated endpoint distribution. The 55 mm crossing can be an observable cue during live descent. It is never the sole forecast anchor.

**Memory across a jump.** A jump cannot silently reset an active GRU or inject its real later state. The reference bridge predicts a compact sequence of skipped observation-encoder inputs, parameterized by a small set of learned temporal knots plus predicted duration. Interpolate only in feature space and advance the frozen GRU over that sequence in a batched call. Supervise against actual encoder inputs, the resulting memory, last feature, pose history, prior command, event flags and next decoded actions on fit traces. Include a direct hidden-state jump and a direct endpoint-only predictor as controls. Skipped ticks are approximations. Report memory drift, missed guard events, runtime and whether explicit local simulation adds value. Only a verified new invocation starts with a zero actor state.

### 7.3 Interventions and uncertainty

Use disjoint exploration, fit and evaluation allocations. In simulation, first retain the historical ±0.0075 rad signed command comparison with a nominal branch at a randomized eligible point. Balance signs and vary the point within each skill. Perturb only within independently validated bounds and preserve all vetoes. Report achieved change, match rate, dose response, effective independent draws, directional accuracy, paired effect error and the difference from a command-blind predictor. The original CARRY evidence came from three effective groups. Additional trajectories alone do not establish sensitivity. Compare perturbation training and an optional inverse-action auxiliary separately. Keep the inverse predictor off the inference path.

Use deterministic forecasts plus three independent fits initially. Test multimodality using repeats of the **same** condition and command, accounting for sensor noise. Two distinct support settings do not establish a mixed distribution conditional on one observation. If warranted, compare conditional flow matching with deterministic and mixture baselines on conditional calibration, energy score, choices and cost. Sample the lift hold and conditional carry change, with target $\Delta=c_A-c_L$, interpolation $w_s=(1-s)\epsilon+s\Delta$ and velocity target $\Delta-\epsilon$. Recover $\hat c_A=\hat c_L+\hat\Delta$. Use a direct arrival head when the lift mapping is unsupported. Four midpoint steps cost eight field evaluations per sample per field. Eight samples give only two observations in a 25% lower tail. Keep mean success primary until risk estimates are stable.


<a id="revision"></a>

## 8. The central mechanism · Learn a new target and find its earliest useful decision

A late sensor can explain an outcome without carrying any predictable information before contact. Conversely, a highly predictable code can encode only the pickup command. The system needs a way to reject both shortcuts. The following procedure separates the discovery of a target from the test of when to use it.

### 8.1 Freeze the right experience

1. Qualify the actors, handoff sensor and visual reviewer, then lock them. With those exact actors collect **A** without a rack and **old B** from independent holds on the original placements. Train K=0. Seal weights, normalizers, allowed history, support references and the full A sensor archive **before** any new constraint is revealed.
2. A stores raw reset, lift and arrival sensors, issued and applied actions, validity and histories. No placement label is needed. Old B and new B begin at a measured handoff. Count the physical cost of preparing every B hold, including failed preparations. Preparatory pickups for B are inaccessible to A training. Zero additional upstream fit trials is different from zero robot interaction.
3. Later, new B provides placement evidence under a constraint absent at the first seal. Use genuinely new, lineage-disjoint preparations. Existing IO/OI are familiar layouts. A new name for a seen rack cannot establish transfer. A novel downstream geometry must leave the upstream process matched for the clean retrospective test. Independently test for pickup interference. Use a separate forecast-shift stream if that condition fails.
4. Use independent groups for B discovery, B challenge, A fit, A challenge, candidate selection, verification and confirmation. Each pair, repeat, sensor augmentation and descendant stays with its parent. Reused historical actors' A/B records cannot certify the new actors. Capture future-use raw evidence once, before deciding which additional features may matter.

### 8.2 Discover a distinction on the downstream side

Freeze $R_0$. For each eligible arrival let $h$ be the hand evidence and $c_0=R_0(h)$. First compare a well-fitted code-only model with a nested model receiving the same fixture and predicted execution information plus unused hand evidence. Fit probes on prior groups. On held-out B groups compute the signed paired Brier improvement for each eligible factor and for end-to-end placement. Keep negative differences. Include a capacity-matched transformation of $c_0$, a fixture-only repair and shuffled extra evidence.

**Proposed new reader.** Train a four-coordinate residual representation $e=R_+(h)$ on independent raw hand features. During discovery, hold the original score fixed and learn the *remaining difference in expected outcomes across visible fixtures*. For factor $r$ in opening, clearance or seating, use

$$
l_r^{+}(h,V) = l_r^0(c_0,V,f_P)
                 + a_r(c_0,V,f_P)^\top e(h),\qquad e(h)\in\mathbb R^4 .
$$

The coefficient $a_r$ depends on the old code, the visible fixture and the **frozen old** placement summary. The value $e(h)$ has no access to V or outcomes at read time. This factorization asks the hand reader to encode distinctions with a reproducible effect on downstream response. It does not name a slip angle, clearance or guide offset. Each coordinate is latent and can rotate. Evaluate the induced response, not a semantic interpretation of coordinate one.

Within B fit, use grouped out-of-fold predictions from a flexible predictor of $e$ from $c_0$ as a redundancy diagnostic. Fit on masked factor losses plus a response contrast between valid matched placements and a per-coordinate variance floor. Default the extra score contribution to zero at initialization by zeroing the last coefficient layer while initializing the reader nontrivially. Verify nonzero reader gradients after the head begins learning. Keep the K=0 function exactly recoverable. Predefine two contenders at most in the initial study, unconstrained versus weak redundancy regularization. Freeze them before A is read. No scanning a large target bank against A challenge.

A Gaussian-kernel HSIC penalty can discourage dependence, but may erase relevant shared information or encourage collapse. It is an ablation. Never infer independence from a finite-sample penalty. A useful new feature need only add **conditional predictive value**, and can legitimately correlate with the old code.

### 8.3 Read the past again, once per sealed reader

Export only the immutable hand reader and its preprocessing to the A process. Re-encode eligible archived arrival packets to $[c_0,e]\in\mathbb R^8$. Apply the reader at lift only after a fit-only domain compatibility test. A missing lift target masks its loss and carry-difference loss. It does not erase a usable arrival. Keep failed pickups in the transport denominator. Record reader hash, old coordinates, new coordinates, raw digests and eligibility per slot. Verify bitwise invariance of the old four coordinates.

Keep the original forecast branch and its permission boundary. Train the extra coordinates on A only. For the **same recorded arrival target** compare predictors at three information sets.

| Evidence available | Question | Decision the result could change |
|---|---|---|
| $X_0$ · reset cameras, robot state, proposed intent, public destination and imagined effects | Can the robot anticipate the new distinction before touching the object? | Choose a different GRASP intent. |
| $X_L$ · current measured lift plus causal history and remaining predicted carry | Does the new cue become predictable after the grasp? | Change a permitted transport or handoff decision. Never rewrite the chosen grasp. |
| $X_A$ · the actual arriving hand | Is it only readable once the hold arrives? | Use the observed code for supported live alternatives, or keep it diagnostic if action authority is exhausted. |

Use the same old target $c_0$ and the same new target $e$ for the competing early predictors. For prefix $t$ define a restricted predictor $B_t$ using only incumbent-code predictions, the public goal and intent. Compare $G_t^+$ with the same-capacity $B_t$ and an intent-only conditional mean. Fit transforms and predictors inside each training fold. On independent A challenge draws compute

$$
D_A(t)=\mathbb E_{\rm draw}\!\left[
\|s^{-1}(e-B_t)\|_2^2-\|s^{-1}(e-G_t^+)\|_2^2
\right],
$$

where $s$ is the diagonal fit-only standard deviation with a floor and all forecasts are out of sample. For a matched pair of distinct intents from one start, also score the error in predicting $e_i-e_j$. Report same-intent variation across starts. A constant or command lookup can look strong on raw MSE. Require improvement over the corresponding lookup and shuffled controls.

At reset, the model receives the RGB-localized pickup frame, the proposed continuous intent, public transit goal, predicted lift and carry summaries and eligible earlier memory. At lift it replaces the predicted lift summary with measured hand evidence. The arrival reader sees the actual recorded hand only when available. No prefix predictor is allowed to ingest the representation it is being asked to forecast.

The initial extension forecaster uses a deterministic arrival head plus separately masked lift and carry-change heads. Fit the prior on earlier A groups, build residual memory from later disjoint groups against that fixed prior, and fit any mixing network on a third group. Use pickup-only visual keys, intent and public goal. Exclude query siblings and future entries. Empty support must recover the prior exactly. Report memory-free, command-mean, direct-neighbor and learned-residual results. No extra practice memory is admitted in the primary no-new-A test.

**The cross-pool rule is directional.** The primary study permits B → frozen R → relabeled A. B cannot receive A derivatives. A never receives Q, V, fixture embeddings, outcome weights or placement gradients. A separate service may use held-out summary evidence to admit or reject a sealed candidate, without retraining it on the challenge set. The expert's joint HSIC plus differentiable A-ridge objective is an explicitly bidirectional research ablation with information-matched controls. It changes the claim. The [legacy ridge operator](training/revision_redesign/model.py#L120) assumes 144 rows and specific fold sizes. Rebuild it by actual independent groups and valid rows if tested. Use detached scales, out-of-fold predictions, variance checks and frozen-reader baselines.

### 8.4 Decide where the new information belongs

The key test is **whether earlier access changes the robot's first useful action**. Simpler alternatives are evaluated at the same decision point. Define a policy $\pi_t^+$ that exposes the extension for the first time at decision $t$. Earlier decisions are forced to use the parent predictor. The corresponding disabled control carries the same extra parameters but gets no informative extension. Use the same subsequent permission rules for both.

For an ordered sequence of legal decision opportunities $t$, define a paired benefit of access now rather than later,

$$
I_t = \mathbb E_{\rm draw}\!\left[Y(\pi_t^+)-Y(\pi_{\mathrm{next}(t)}^+)\right].
$$

The last comparator disables the extension throughout. This is a comparison of **executed policies** from matched initializations. Include episodes that never reach the later opportunity. Report where the first differing decision occurred. Do not condition the main result on having survived to a later stage. When later routing is unavailable, the early contrast is full extension versus disabled extension, and a late observation supplies only a diagnostic upper reference.

| Evidence pattern | Eligible response |
|---|---|
| No additional B information after strong old-code or fixture refit | Retain the target. Compare SCORE, FIXTURE and KEEP. |
| Added information on B, no archive coverage or no incremental A forecast | No upstream extension. Preserve the observation limitation. |
| Added information becomes predictable at lift but not at reset | Test late access only on a legal transport/handoff fork. No early revision claim. |
| Added B information, early forecast gain and a measured decision benefit | Admit pre-pickup EXTEND to fresh verification. |
| Forecast improves without changed actions, or the candidate menu cannot realize a benefit | Report improved prediction only. Do not promote it as better task behavior. |

**Explain a changed choice.** For every candidate, compute scores twice with the same evidence and frozen core, first with the extra contribution zeroed and then enabled. Preserve the same candidate support, proposal order, random draws and cost terms for this diagnostic. For incumbent winner $a$ and proposed winner $b$, let $d(j)=U^+(j)-U^0(j)$. A strict switch requires

$$
d(b)-d(a) > U^0(a)-U^0(b).
$$

Record the old margin and the contribution of each amended factor. A tie uses the frozen tie rule. If support, the action set or a different guard changed, report that separately. This arithmetic verifies the predicted switch. Only executed paired outcomes can establish that switching helped.

For example, on a hypothetical menu, suppose +12 scores 0.61 and 0 scores 0.55. The new forecast reduces +12 by 0.14 and raises 0 by 0.03. The differential contribution is 0.17 against an old margin of 0.06, so the predicted winner changes. If an updated scorer using the old code can make the same improvement, the experiment supports scoring repair. If the switch requires the real arrival image, it cannot count as a pre-pickup discovery.

**Autonomous rule.** The system predeclares the eligible access points, signs, minimum effects and multiplicity control. It rejects unsupported predictors using the B and A challenges. It then compares remaining versions on the paired sensor-only SELECT panel. Choose the earliest access only if it adds value over the next eligible later version and clears protection. Otherwise prefer the simpler sufficient intervention or KEEP. VERIFY evaluates one sealed choice once. A separate scientific cohort estimates $I_t$ with externally scored outcomes. This prevents hindsight from choosing an apparently successful time.

### 8.5 Controls that can defeat the central claim

| Competitor | Difference isolated |
|---|---|
| Strong Q-only and V+Q refits with fixed four-coordinate R | A better interpretation of old information |
| Width-matched 8-D transformation of the old code, with equally sized forecast and score heads | Added capacity without a newly observed distinction |
| Same $R_+$ and Q, extra coordinates forecast only from the old predicted code and public goal | Reparameterization of existing predictions |
| Same $R_+$ and Q, no A relabeling, extra code available only when really observed | Whether rereading upstream experience adds early benefit |
| Shuffled A relabeling within prespecified compatible intent/session strata, preserving repeated groups | Whether the correspondence to individual old pickups matters |
| High-dimensional generic wrist features or a fixed random projection forecast with the same A budget | Whether task-guided target discovery adds value |
| Direct sensor-to-score head, retrieval, and an endpoint-only predictor | Whether an explicit decision model matters |
| Fresh extra A practice under its own charged budget | Sample efficiency, reported outside the zero-new-A claim |

No measured downstream information can repair a pre-contact decision in the scored arm. An oracle using later measurements is a fault-localization experiment only. No competitor receives hidden paired layouts or terminal physics. A control requiring joined pickup–placement labels belongs in a separate matched-data track with every method given the same additional observations.


<a id="routing"></a>

## 9. The world model selects and runs the next skill

The [old worker](training/revision_v2/policy.py#L66) requires sequential stage IDs. Remove that dependency in the new worker. Run the same router at episode entry, on a finish request, after a legitimate interruption and at a fixed reconsideration cadence shared by all methods. The controller must be capable of starting at CARRY or PLACE without first replaying GRASP. All ordinary motion is generated by the selected network.

### 9.1 State, feasibility and support

Use a 64-D shared recurrent belief fed by the four fixed DINOv2 summaries (4 × 384 projected to 64), projected kinematics from the five joint packets, action feedback and causal event flags. Keep the task belief separate from each actor's GRU. Supervise possession evidence, arrival proximity, confirmed opening, clear withdrawal and stall evidence with validity masks. Missing detection is unknown. A learned progress scalar is auxiliary. A backward movement or lost hold can reduce progress. Do not supervise progress by frame fraction or force it to increase.

Train on separate `route_fit` episodes with different entry states and legitimate interruption histories. Match the same physical progress reached through different histories and expose different outcomes after the same earlier action. Include starts at the station with the tab already held and failed lifts with the fingers nearly closed. Randomizing the order of independent queries tests shortcut use. Reversed videos may test visual order sensitivity but are ineligible as forward dynamics or motor supervision.

Estimate feasibility for a **specific frozen option and its parameters** from attempted entries, completion evidence, uncertainty and support. Missing, unexecuted and vetoed interventions lack labels for what that policy would have achieved. Preserve these as coverage or veto observations. Train a direct progress classifier with the same input history for comparison. A geometry check can reject invalid sensor evidence. It cannot prescribe a successor.

Use a dedicated calibration split with successful and failed entries. If using split conformal inclusion among valid examples, sort nonconformity $1-\hat p_{\rm feasible}+\lambda\hat\sigma$ and use rank $\lceil(n+1)(1-\epsilon)\rceil$. A rank above $n$ gives an uninformative infinite threshold. **Sixteen independent examples cannot give a finite 95% threshold.** At least 19 are needed even to use the maximum. Define the exchangeable unit and, if grouped, the group score. This bound addresses exclusion of valid options under its assumptions. It gives no assurance that accepted options are safe, particularly after shift or selection among many candidates. Audit false acceptance independently. Fallback on missing evidence is abstention.

### 9.2 Value and execution

A query evaluates GRASP with each admissible intent, CARRY, PLACE, and continuation of the current invocation where allowed. There is no compulsory successor. Include STOP for supported terminal evidence or binding failure and ABSTAIN for insufficient evidence or value. Neither dispatches a motor vector. An all-zero joint target is a motion command and is forbidden as a fallback. After a valid completed withdrawal the evaluator can hold the last accepted target during settlement.

Let $B$ denote the current task belief with legal attempt history, $j$ an option including its intent, and $n$ the remaining decision allowance. For each sampled successor, sample one mutually exclusive result. Use

$$
Z_j =
\begin{cases}
0 & \text{terminal failure, invalid execution or exhausted attempt},\\
Q(c,V,f_P) & \text{PLACE evaluated at entry with its remaining outcomes integrated},\\
V_{n-1}(B') & \text{nonterminal handoff or continuation}.
\end{cases}
\qquad
U_j=\mathbb E[Z_j]-\lambda_u u_j-\lambda_c\mathbb E[\text{cost}_j].
$$

$V_n$ takes the best supported continuation or zero if none. Default $\lambda_u=\lambda_c=0$ for the equal-action success comparison. Log uncertainty and cost regardless. If using an explicit PLACE trajectory through an already-confirmed event, evaluate **only its remaining conditional factors**. Do not multiply the same abort, survival or release probability twice. For a transition sampled as failure, cost and uncertainty remain outside the success multiplier. Mask unavailable options before argmax. A terminal STOP never earns a second predicted seat.

**Candidate contract.** The paired primary menu uses offsets −12, 0, +12 and +32 mm at height 13 mm, in that tie order. Also report the parent three-offset subset without pooling its denominator. For the continuous challenger, append 12 distinct Sobol points over the public envelope to produce 16 shared candidates, generated from a committed seed before scoring. All methods receive identical public intent vectors. No unsupported optimizer output is silently rounded to an easier test command.

**Decision-time composition.** For a simple chain without earlier termination options, the reset score reduces to

$$
p_L\,p_{C\mid L}\,p_{A\mid L,C}
\;\mathbb E_{c_A,f_P\mid A}\left[Q(c_A,V,f_P)\right].
$$

At a measured lift, drop completed factors and condition on the actual lift. At a measured arrival, drop all earlier factors. In stochastic routing use the joint conditional samples of grip and motion from the same rollout, never the product of separately averaged marginals. If a predicted prefix already samples survival, do not reapply the corresponding multiplier. Route-level support is a gate, not an extra probability of the same event.

The primary pre-contact plan uses a forecasted arrival and a frozen continuation rule. Live planning refreshes the current decision using actual evidence available by that instant. Do not update the archived pre-contact score retrospectively. In an analysis of grasp-only effects, all arms share the same downstream controller. In a router-only analysis they receive the same fixed initial grasp intent. Report the combined model separately. Continuous search starts only after a common finite panel proves useful contrast.

```text
read current synchronized observations and causal history
if the episode has failed, terminated or exhausted its budget, stop
infer a shared belief before looking at any candidate-specific crop
propose options including continuation under the same attempt rules
score support and vetoes, then forecast remaining outcomes for each legal option
seal all scores and the selected option before dispatch
if unsupported or abstaining, log the attempt and issue no fallback command
if continuing, keep the actor memory and its invocation context
if switching, initialize the selected actor from current evidence
issue the first bounded motor row, observe the response, update event memory
reconsider at finish, interruption or the registered review cadence
```

No second grasp after a failed pickup, no second placement after release and no resumed invocation that resets a cap. A legal mid-carry interruption can resume the same actor or enter PLACE if inside its qualified domain. The generic arbiter may veto a choice but cannot replace it. No progress loops beyond the registered number of decisions. Count stops, coverage and abstentions for every baseline.

### 9.3 Two different kinds of choice

| Test | Decisive comparison |
|---|---|
| Ordinary reset | Different grasp offsets and heights. Tests intent ranking only. |
| Interrupted carry near a handoff | Continue the active CARRY versus enter PLACE now, with the same exposed observation and goal. Both must be independently admissible. Test whether the better option changes across states. |
| Already held or already at station | Start directly with the appropriate learned policy without a stage identifier. Use disjoint initializations and check effects of incorrect advances. |
| Failed lift or corrupted sensors | Stop on known failure, abstain on insufficient evidence. Record inappropriate advances and needless stops separately. |

Do not count two grasp offsets, STOP alone or a corrupt image as evidence of two useful **different motor skills**. A 5–40 mm interruption sweep is a proposal for setup diversity. The old ±10 mm handoff cannot be silently relaxed to manufacture an option. Test only independently qualified entries. If none admit a real choice, the skill-selection claim remains open. Include states where switching early wins and states where continuing wins. If a constant choice dominates, prefer the simpler account.

Use two complementary experiments. First, execute plausible alternatives in randomized sibling resets to estimate their effects without feeding a sibling outcome to the decision. Second, require a single live dispatch and subsequent choices from each method on fresh starts. The router must beat fixed sequence, nearest entry, direct learned progress, command-blind and shuffled-successor controls under common observations, budgets, actors and vetoes. Report conditional performance on ambiguous entries alongside the full denominator. Preserve ordinary-start performance.

<a id="autonomy"></a>

## 10. Autonomous revision and attribution

### 10.1 Predict, observe and detect

Use versioned predictions made before their outcomes and disjoint pre-shift reference blocks. Track an explicit observation-availability stream as well as the following residuals. A change in what the robot can see must not masquerade as a change in geometry.

| Channel | Bounded observation |
|---|---|
| Dynamics | Scaled and clipped prediction error on actual command effects and longer endpoints |
| Forecast | Distance between the pre-issued grip forecast and the same version of R on a valid measured hand |
| Scoring | Signed calibration error summaries and masked Brier loss per factor on measured hands |
| Representation | $(1+L_{\rm old}-L_{\rm nested})/2$ using nested, past-trained held-out predictors and bounded Brier losses |
| Execution | Early release, failed withdrawal, actuator veto or sustained reversal with eligible masks |
| Routing | Forecasted versus observed entry capability or continuation value on the option actually executed |

Keep a separate record of missingness, match failures and class support. A channel without support cannot diagnose a fault. Do not interpret foregone actions as observed counterfactuals. Fit the nested diagnostic on past authorized blocks with the same old code, fixture and policy inputs plus extra raw hand features. For aliasing, a null tolerance $\delta$ on the unscaled difference corresponds to $(1+\delta)/2$ on the bounded statistic. Never take the positive part before averaging.

Scale distance channels with fit-only constants and clip them to [0,1]. Track signed calibration errors separately from the bounded betting inputs. Never skip a high residual based on its value. For a missing event, score availability on its own channel and use a predeclared valid block rule or suspend the statistical guarantee.

The baseline is the [fixed block monitor](training/revision_v2/monitor.py). The sequential challenger uses versioned bounded increments under an explicit conditional null $\mathbb E[X_t^k\mid\mathcal F_{t-1}]\le\theta_k$. For each fixed or predictable $\lambda\in[0,0.8/\theta_k]$ with $0<\theta_k<1$,

$$
M^k_t(\lambda)=(M^k_{t-1}(\lambda)+1)
        [1+\lambda(X^k_t-\theta_k)],\qquad M^k_0=0 .
$$

Average over a fixed 12-point grid. For $K$ valid channels a maximum crossing $c$ implies a uniform mixture crossing $c/K$. Under the stated assumptions the associated lower bound concerns **average run length**. With six channels and $c=500$ the bound is about 83.3 eligible time units. Count every additional tested channel, including availability, in the threshold allocation. This bound does not imply a lifetime 1% false-alarm rate or detection within 20 attempts. One observation per independent block gives units of blocks. Account for reference estimation, selection, outcome-dependent censoring, repeated shifts and restarts. Where the conditional null cannot be defended, present empirical false alarms and delay on blind streams. The expert's simulated delays are planning hypotheses, not local results.

### 10.2 Compete from the same pre-alarm version

On an alarm, write the diagnosis hypothesis, uncertainty, eligible candidate list and evidence requested **before** inspecting repair outcomes. Do not use a mapping from hidden shift type to a fork. The monitor can prioritize tests but cannot declare which repair won. If the cause is unobservable, record INSUFFICIENT, leave the parent active and count the unresolved shift.

| Fork | Writable state and required contrast |
|---|---|
| KEEP | No model, bank or threshold changes. Default on a tie, inadequate coverage, exhausted budget or insufficient evidence. |
| SCORE | Refit only eligible outcome and calibration heads with unchanged R, V, actor and transition. Include a suitably strong nonlinear old-code readout. |
| FIXTURE | Refit V, its entry adapter and the same eligible score heads. Compare against SCORE while R and G stay fixed. |
| FORECAST | Change the forecast of existing coordinates or compatible memory using eligible rack-free experience. Declare new practice separately. |
| EXTEND | One independent 4-D sensor extension, compatible score residuals, archive rereading and extra forecast branch. Register earliest usable decision. Width and correspondence controls are required for the claim. |
| DYNAMICS | Change one skill transition and required dependent predictions. Compare a head-only refresh. Preselect the affected skill by past sensor evidence or charge all variants. |
| ROUTER | Change progress or entry support and its calibration, keeping motor weights fixed. Compare direct selection with and without predictions. |
| POLICY | In a separate execution-eligible study change one learned actor and refresh its dependencies. Compare on assigned goals and with a matched dynamics repair. |

Run **C1** with model repairs only and fixed router parameters. Run **C2** with a separately budgeted ROUTER and POLICY competition against common model rivals. Use these names for study permissions. Use S0–S3 below for shift families. The [parent fork registry](training/revision_v2/repairs.py) lacks ROUTER. Width is a scientific comparator, not an already implemented autonomous action. The [parent coordinator](training/revision_v2/continual.py#L105) specifies a backend interface. A compatible live backend, full fit recipes, snapshot migration and independently tested recovery must be built.

### 10.3 Transactions, competing explanations and retention

```text
for each preallocated stream block
    reserve attempts, then issue and seal predictions before acting
    update eligible channels only when their observations become available
    if no qualifying discrepancy, keep the current bundle
    else freeze the full pre-alarm snapshot and charge a round
        provision common FIT data, with independent REFRESH subsets if needed
        create every eligible fork from that same snapshot with equal caps
        freeze all forks before opening paired new and protected SELECT
        choose one qualifying improvement or KEEP on sensor feedback
        VERIFY the sole challenger against KEEP once on disjoint draws
        commit the complete compatible bundle or restore the parent atomically
        advance spent groups, interaction costs and alarm allowance either way
after all streams freeze the assignment and open independent audit once
```

Let each new and protected draw carry a paired interval for the difference in observed task scores. For unknowns use the worst and best possible contributions. Reject any improvement dependent on favorable imputation. Rank eligible candidates by the preregistered simultaneous lower bound on new-draw gain, subject to coverage, cost and an upper limit on losses of earlier wins. Break ties by fewer changed parameters, lower cost, then fixed order. KEEP wins if the minimum meaningful effect is not cleared. Never try the runner-up on the same VERIFY panel. A passing commit becomes the next parent. If the new reference is insufficient, suspend further changes.

**Dependencies.** A changed R invalidates all dependent codes, G extensions, residual memories and calibration. Changed V invalidates slot caches and the PLACE initializer. Actor changes invalidate closed-loop transitions, reachable entry distributions, capability estimates and downstream calibrators. A changed router changes visitation and monitoring reference distributions. Rebuild from eligible fit or refresh data or reject the candidate. Snapshot weights, optimizer, context, normalization, feature versions, reference sets, candidate limits and random states. A rollback never restores spent attempts. A power failure after dispatch consumes the trial.

Keep the old core frozen where possible. For adaptable layers compare constrained low-rank updates against unconstrained updates with identical replay. A projection based on training-only protected features can reduce local interference. It cannot guarantee retention after nonlinear changes. Never fit a projection with protected evaluation examples. Report lost old successes, new wins, both directions of change, and uncertainty.

### 10.4 Measure diagnosis separately from the repair

Run randomized, hidden S0 unchanged, S1 pickup-only variation, S2 changed downstream geometry with upstream transport held matched, and S3 execution variation. Include visually confusing controls, a shift where the old representation is sufficient, and an unresolvable condition. A changed stop gap combined with a new lip is a **mixed** challenge. It cannot isolate the missing-representation claim. Existing familiar support gaps serve as controls, not automatically novel shifts.

On disjoint audit starts evaluate all eligible sealed alternatives only after the system has irreversibly chosen. Record the predicted cause family, intervention chosen, hindsight set of useful interventions, regret to the strongest, unnecessary updates, missed beneficial changes, time to recovery and retention. Ties are sets. A beneficial intervention does not prove a unique physical cause. A single winner-versus-parent VERIFY cannot identify the best rival. If all-fork audit is unaffordable, restrict the claim to verified repair utility. Include policies that always update the same component, joint fine-tuning, fixed monitoring, blind search and KEEP. Count the entire cost of the autonomous approach.


<a id="experiments"></a>

## 11. Finite experimental plan

### 11.1 The first decisive experiment

**Start with the PLACE comparison.** Use the sealed 2.0.1 actors and observation interface for the reference. Change one thing per contrast. This first screen uses the old valid free-pickup envelope. It can proceed without training a new forecast or opening a support-transfer study.

| Arm | Jaw prediction | Corrections | Causal opening bit |
|---|---|---|---|
| P0 | Parent continuous | Original prefix | No |
| P1 | Bounded continuous | Same prefix allocation | No |
| P2 | Categorical | Same prefix allocation | No |
| P3 | Categorical | Through the learner's withdrawal where valid | No |
| P4 | Categorical | Same as P3 | Yes |
| P5 | Same checkpoint as P3 with a fixed hold-open override after confirmed release | Same as P3 | Engineered persistence comparator only |

For P1–P4 initialize common layers from the same parent, use the same fit groups, update cap and permitted demonstration replay. Match each prefix arm to the prefix portion of the **same** learner roll-ins. Fill its remaining update budget by resampling valid prefix and demonstration targets. Give all fitted arms the same physical query budget. P0 is a historical reference, not an equal-update control. P5 cannot win learned-policy selection.

Use 32 training-only PLACE roll-ins and no primary updates to GRASP or CARRY. Include late withdrawal where available. Stop the correction comparison as insufficient if it has no valid post-opening learner targets. Proposed development screen per arm is four independent draws × two layouts × three assigned intents $(−12,13),(0,13),(+12,13)$ = 24 attempts. Randomize arm and intent order within each draw, keep matched reset evidence and charge all 144 executions. Compare P2−P1, P3−P2 and P4−P3 in that order. Use a fresh assigned-intent qualification allocation for the chosen learned policy. Include +32 as an intentional refusal challenge in qualification. Include a separate blind, time-replay and teacher evaluation.

A useful result reduces **final reclosure and withdrawal-limit failure among confirmed openings**, preserves opening on valid holds and increases sensor-complete first attempts at common authority. A policy that never opens cannot pass. Keep assigned-goal denominators and lost wins. If the hard override alone rescues the result, report that mechanism. If even the override fails, inspect timing and physical affordance before changing the vision system. The override never grants a successful seat by itself.

### 11.2 Proposed development exits

These defaults specify how to make a development decision. Before execution, bind the actual sample sizes, treatment order, matching tolerances, confidence rules, seeds, threshold versions and deadlines in a separate immutable manifest. A gate depends only on permitted sensor evidence. After decisions close, report the corresponding independent physical results even if they contradict the decision.

| Phase | Work and minimum useful evidence | Exit or stop |
|---|---|---|
| **0 · Execution and feedback** | Single event reducer, corrected PLACE, native review pairs, tested handoff sensor, teacher-free qualification. Use fresh matched validation, then one independent qualification. | Require no assistance or unauthorized dispatch, per-skill sensor responsiveness and supported execution on both racks. Retain the [parent acquisition floors](plans/revision-v2-acquisition.json) and [individual control checks](plans/revision-v2-policy-controls.json) under the unified event rule on a like-for-like seven-intent nominal panel. Require lower post-opening execution failure than the matched incumbent with no decline in per-start sensor completion. If inadequate openings or coverage make the decision indeterminate, close that branch. |
| **0B · Feedback transfer** | Disjoint judge fit, calibration and challenge with at least 16 independent challenge groups per deployment family and both reference classes, including hard negatives. Test actual rollout eligibility separately. | Development targets are ≥80% jointly known per family, ≥90% accepted agreement, zero observed false seats, ≥3 known positives and negatives each, and enough eligible live cases to populate both geometric classes. Report all intervals. A failed family cannot provide labels for revision. |
| **1 · Old-task evidence** | Seal new A and old B under the selected policies. Test the centered control, repeated actions and opposite fixtures on disjoint development draws. Keep withheld releases and mismatched pairs. | Verify genuine clear geometric misses and clear seats across independent draws. Check that the best available decision varies and that meaningful reversals recur. Without a solvable contrast stop the ranking claim for that condition. A new reader requires detectable extra information beyond the old code. |
| **2 · K=0 and RQ2** | Compare spatial V, fusion, factorization, recurrent feedback, predicted windows and transitions with the same actions and starts. | Require gains beyond command-blind and persistence on matched interventions, and beyond direct, retrieval and endpoint-only competitors on fresh executed choices. No contact-model claim based on tracking alone. |
| **3 · Live skill choice** | Train and calibrate independently, then interrupt, start mid-task and present genuine alternative handoffs. | Target ≥40% of the deliberately ambiguous challenge cohort with two admissible motor options. Require enough cases favoring each alternative, preserved ordinary-start performance, ≥90% correct abstention on declared unsupported corruptions and zero fallback dispatch. Recognition alone cannot pass routing. |
| **4 · RQ1 and RQ3** | Reveal new B only after the earlier archive seal. Test the access-time contrasts in [Section 8](#revision), then independent blind streams with competing repairs and retention. | Full early EXTEND needs useful B evidence, positive A forecast contrast and incremental early execution benefit. RQ3 needs replicated, verified choices against controls, including beneficial KEEP. Open M5 only for independently supported comparisons. |

**No repeated panels until success.** A canceled, timed-out or partially recorded attempt is charged. A development target such as 70% seating, 1/48 reclosures, 2/224 missing arrivals, a 15-point gain, 0.12 Brier or an 80% swap flip rate is not imported as a universal pass criterion. Different populations and eligibility denominators matter. Use a task-rate target only after the development menu demonstrates meaningful headroom under the same authority. A 95% upper bound on failure under 1% is a separate, much larger study.

### 11.3 Avoid an easy demonstration that cannot answer RQ1

Include at least three predeclared kinds of development contrast. These are **experimental constructions**. The controller never sees their identities, and setup intent is not the expected diagnosis.

| Contrast | Intervention and falsifier |
|---|---|
| Existing code should suffice | Keep the hand evidence distribution matched while changing a visible downstream constraint for which old-code contrasts remain discriminative. Ask whether a scorer or fixture refit ties the widened reader. A universal expansion rule should pay its cost here. |
| Earlier information could help | Vary an observable pickup condition already present in the sealed A archive. Change a downstream constraint independently so some previously equivalent holds have different outcomes. Cross the variables and repeat command-matched starts. If the extra cue predicts only the command or the fixture, reject the early-discovery interpretation. |
| Information arrives late | In a separate intervention study randomize a permitted disturbance only after the initial decision, independently of the reset and intent. Check for accidental predictability using the exact reset packet. The independently randomized component should provide no early information. A later sensor may reveal it. If it comes too late for any choice, retention or abstention is a valid result. |

Include a geometry-independent motor fault and unchanged streams. Never create fake learnability by leaking condition IDs, camera order, timing, perturbation choice or filenames. A randomly assigned disturbance in the late-information control is hidden from the controller. In the separate command intervention experiment, the model sees the applied command because that is the variable being tested.

### 11.4 Budget in executed trajectories

The proposal targets one RTX 4090 workstation and at most two concurrent simulator workers, subject to measured capacity. The table is an engineering worksheet. It is **not** a launch schedule, funding commitment or power calculation. A trained actor, draw, query, decision window, simulated alternative and complete trajectory are different units.

| Allocation | Example arithmetic | Attempts or records |
|---|---|---:|
| First motor screen | 32 learner roll-ins + 6 arms × 4 draws × 2 racks × 3 intents | 176 attempts before separate qualification |
| Independent nominal qualification | 6 draws × 7 assigned intents, balanced like the parent. Add explicit controls and support transfer separately. | 42 attempts, one policy |
| Reviewer development | 48 staged fit examples as a seed. Add separate calibration and per-family challenge groups and count attempts needed to obtain images. | 48 image pairs for fit only |
| A after freeze | 16 independent families × 7 intents × 2 repeats, split by parent. Reserve repeat conditions, missingness and chronology. | 224 pickups before any extra perturbation study |
| Old B | 16 families × 4 prepared holds × 2 racks × 2 repeats | 256 placements or failed preparations |
| New B | Example of 12 additional families × 4 holds × 2 constraints × 2 repeats. Separate discovery, challenge and later live draws. | 192 additional attempts |
| Matched action effects | 12 families × 3 skills × nominal/positive/negative intervention | 108 attempts. Training perturbations extra |
| Finite choice panel | 24 draws × 2 racks × 4 shared intents, including 0 mm | 192 attempts, 48 menus |
| Live skill routing | 24 draws × 3 entry regimes × 6 methods | 432 attempts plus training, calibration and alternative-effect probes |
| One C1 repair round | 24 monitor + 18 fit + 6 bundles × (12 new + 12 protected) SELECT + 2 × (16 new + 16 protected) VERIFY | 250 attempts before refresh and independent audit |
| One C2 repair round | Same with 8 bundles including ROUTER and POLICY | 298 attempts before refresh and independent audit |

Each additional fork or version consumes a panel. Each attribution audit comparing $m$ alternatives on $n$ starts costs $mn$ executions unless exact common executions are legitimately shared. The example C1 includes KEEP, SCORE, FIXTURE, FORECAST, one EXTEND and one DYNAMICS. Extra timing, width, policy or per-skill branches add costs. Any missing preparation, interrupted run or supervised child is recorded. A clean stream need not manufacture a repair. Do not multiply costs by three fits if they form one frozen ensemble making one choice. Independent executions for three separately deployed seeds do count three times.

**What runs first.** Build the reducer and packet replay, then the offline PLACE comparisons. The 176-attempt motor worksheet above is unrelated to the historical 176-attempt probe allocation. Old draws stay closed. Run a new physical panel only from a newly bound manifest. Additional GRASP/CARRY correction arms, joint perturbation fit cases and novel layouts are separately costed. No fixed week or GPU-hour guarantee follows from the design.

### 11.5 Estimands and inference

- Assign train, calibration, qualification, probe, selection, verification, audit and confirmation **before** generating their observations. A reset family includes shared jitter, reused images, pairs, repeats, intervened children and rerenders. Split by whole family, and by whole independently randomized stream for continual claims.
- In finite panels, seal predictions before the first candidate moves. Compute the chosen alternative's result once. Publish number of menus with any winner, conditional regret on those menus, all-start rate, best fixed intent fitted on development only, lost wins, gains and no-winner menus. A continuous intent needs its own actual execution.
- Freeze a primary comparator and minimum worthwhile effect per RQ before confirmation. Report paired differences and intervals at the independent unit, raw wins and losses, unknown bounds, a multiplicity adjustment across primary comparisons and all failed gates. Use prespecified whole-cluster resampling or randomization tests appropriate to the assignment. A favorable model seed or a repeated frame is never an extra draw.
- Re-estimate power from independent development clusters. For illustration, a two-sided normal approximation at 5% and 80% power gives $n\approx(2.802\,s/\Delta)^2$. A 0.15 effect at paired SD 0.20 gives about 14 draws before finite-sample, multiplicity and censoring adjustments. At SD 0.30 it gives about 32. Simulate the actual paired design before fixing M5. Neither 24 draws nor three shift examples imply adequate precision.
- Record Brier and reliability curves for **all candidates**, selected actions, each eligible stage and each shift separately. Fit temperature or another calibration map only on a dedicated calibration cohort at the frozen policy version. It cannot recover a missing feature. A low Brier under many impossible actions can coexist with poor ranking.
- The physical endpoint remains stable, correctly oriented, flush placement with the full footprint inside tolerance and the gripper withdrawn and clear after settlement. Use the [independent terminal semantics](training/fixture_seat_evaluation/terminal.py) and verify compatibility for every changed fixture. Physical scores are opened after decisions and do not feed the revision loop.


<a id="build"></a>

## 12. Build contract and milestone exits

### 12.1 Versioned implementation map

Preserve [de35c4b](https://github.com/Raedrus/revisewam/tree/de35c4b6fe97b902c5d2d23d96e2842db55a14dc) and [e244408](https://github.com/Raedrus/revisewam/tree/e2444081d77e7239e0b6190edc28af700a385777). These paths are proposed targets. Use `training/revision_v21/` for the new modules below, `training/world_model/models_v21.py` for learned modules, `sim/revisewam_v21/` for scene wrappers, and distinct `plans/`, `outputs/` and `reports/` namespaces. Import verified immutable utilities where possible. Never rewrite a parent file to make a replay pass.

| Build unit | Reuse or compare | New deliverable and required test |
|---|---|---|
| 01 · Evidence | [Contracts](training/revision_v2/contracts.py), [replay](training/revision_v2/replay.py), [collector](training/revision_v2/collect.py) | `contracts.py`, `events.py`, `roles.py`, `record.py`. Schema, branch reducer, reference frames, per-source lineage, hashes and prohibited-field tests. Reproduce the historical branch table. |
| 02 · Actors | [Fitting](training/revision_v2/imitate.py), [corrections](training/revision_v2/corrections.py), [isolation](training/revision_v2/isolation.py) | `actors.py`, `fit_actor.py`, `corrections.py`, `motor_worker.py`. Chunk masks, unknowns, real post-opening queries, initial-open negative control, fresh starts, actuator equivalence and exact replay. |
| 03 · Measurements | [Handoff](training/revision_v2/handoff.py), [visual judge](training/revision_v2/visual_judge.py) | `handoff.py`, `review.py`, `qualify.py`. Separate review worker, calibrated visibility, challenge by failure mode, transfer and selection with the same reducer. |
| 04 · B and A | [Dataset](training/revision_v2/dataset.py), [models](training/world_model/models_v2.py), [forecast](training/revision_v2/forecast.py) | `views.py`, `pools.py`, `fit_place.py`, `relabel.py`, `forecast.py`. Coordinate and crop tests, no same-session retrieval, cross-pool denial, old-code identity, masked outcome heads and capacity controls. |
| 05 · Imagination | [Feedback rollout](training/revision_v2/feedback_roll.py), [window audit](training/revision_v2/window_audit.py) | `bridge.py`, `effects.py`, `rollout.py`, `planner.py`. Forecast event time before reading the future, compare live vs imagined actuator and memory update, explicit lost branches, timing and batch accounting. |
| 06 · Decisions | [Offline progress proposal](training/revision_v2_progress/controller.py), [parent choice](training/revision_v2/choice.py) | `belief.py`, `capability.py`, `router.py`, `executor.py`. Start directly in each eligible skill, refuse unsafe starts, retain memory on continuation, reset on switch and record one actual selected path. |
| 07 · Learning what to change | [Monitor](training/revision_v2/monitor.py), [repair fit](training/revision_v2/repair_fit.py), [loop](training/revision_v2/continual.py) | `discovery.py`, `access.py`, `monitor.py`, `forks.py`, `backend.py`, `compatibility.py`. Blind hypotheses, real recipes with write sets, frozen parent, no challenge gradients, unknown handling and rival verification. |
| 08 · Release | [Stream](training/revision_v2/stream.py), [audit](training/revision_v2/final_audit.py), [portable checks](handoff/check_v2.py) | `run.py`, `journal.py`, `audit.py` and `handoff/check_v21.py`. Crash injection, immutable group consumption, no unsealed resumption, clean-package verification and a complete evidence index. |

### 12.2 Fit order, roles and runner

Build a dry-run planner that expands every allocation into a finite list of charged starts **before** it requests a simulator. Keep role permissions in data loaders and operating-process boundaries. A model-facing loader receives only typed tensors. A receipt must identify the producer, clock, actor, eligible role, decoder and all learned transforms.

```text
preflight and denial tests
  → demo_fit, actor_rollin_fit, actor_valid
  → judge_fit, judge_cal, judge_challenge, handoff_fit, handoff_cal
  → actor_qualify, controls, live_review_qualify
  → independent action and evidence probes
  → A_fit, A_valid, B_old_fit, B_old_valid under the sealed actor version
  → step fitting, event bridge, B reader and scorer, A relabeling and G
  → intervention, calibration, finite choice and route_fit / route_cal / route_test
  → seal old bundle and archive before B_new_fit and downstream challenge
  → independent access and revision experiments
  → freeze analysis, open registered confirmation once, independent audit
```

Split handoff calibration from handoff challenge, and actor acquisition from joint policy selection. If the entry estimator changes which states a policy visits, acquire fresh affected training traces. Create role-specific fit folds for normalizers, calibration, support and early stopping. No calibration on the same role used for the headline score. Keep the RQ1 development shift disjoint from the blind RQ3 stream and from confirmation.

For initial optimization inherit the parent AdamW, minibatch and learning-rate conventions where tensor-compatible. Use the [old fit plan](plans/revision-v2-archive.json) as a starting scale only. Compare three prespecified model seeds on identical data. Report individual seeds and the fixed ensemble rule. Compare like-for-like updates, interactions, memory capacity and measured inference compute separately. Never select the seed using physical scores.

The planned runner supports `inspect`, `offline`, `development`, `stream`, `confirm` and `audit` profiles. These names are a future API, not existing commands. A single launch may advance through authorized stages, automatically retain the incumbent, stop on insufficient evidence or return a negative result. Training uses no automatic hyperparameter retry after a failed gate. Preempt before each new lease if the remaining wall time, VRAM, space, interaction or confirmation allowance is insufficient. Resume only with matching authority, hashes, clocks, parent and unused groups. A failed verification cannot re-enter that panel.

### 12.3 Milestones and scope of automation

| Milestone | What must exist for 2.1 |
|---|---|
| M1 · Instrumentation | Parent hashes intact, sensor-only interface tests, reference capture, one outcome reducer, disjoint schedule, replay, resume and fault tests. |
| M2 · Learned behavior | Teacher-free closed-loop actors individually and jointly qualified on new data, handoff and reviewer qualified for each allowed family, withdrawal controls and independent probe verdicts. A failed support family remains excluded from the corresponding claim. |
| M3 · World action model | Policy-matched A/B archives, validated transitions and predicted decision windows, K=0 and eligible K=1 comparisons, exact choice provenance, and live sensor-driven skill routing. An implementation with a negative comparator result must say which claim failed. |
| M4 · Autonomous revision | Live backend, blind C1 and C2 evaluations, actual KEEP and repair decisions, independent verification, correct refresh and rollback, costs, and protection results. |
| M5 · Conference evidence | One sealed confirmation per registered comparison, externally scored physical outcomes, uncertainty and complete denominators, reproducible model and data manifests, and a separate verdict on each RQ. A sealed negative result remains negative. |

The primary build requires no person to choose a repair during operation. A qualified independent visual reference can be created beforehand. A missing reference, untrusted reviewer or unsupported signal cannot be bypassed by reading the physical evaluator. Real Franka deployment is a separate future study. A simulated 30 Hz loop does not establish hardware readiness.

### 12.4 Engineering and falsification tests

- **Leakage.** Delete or permute hidden setup, truth and grade records after packet creation. Predictions and all selection inputs must remain byte-identical. Poison future frames, sibling outcomes and phase-specific filenames. Reproduce identical prefixes through the last unchanged exposure. Block imports of teachers and simulation state in isolated policy and planner workers.
- **Causality.** Confirmed opening cannot affect its own request. Matched hold substitutions preserve legal prefixes. Moving the actual opening in a test trace must not move a preissued window prediction. Test forced exposure changes, memory continuity, gripper-mode changes and terminal absorption.
- **Routing.** Remove the order counter. Identical complete histories queried in different batches must agree. A synthetic two-option test must reverse the preferred action when only their forecasted consequences are exchanged. The same test must leave the direct classifier unchanged. Repeat with real alternate executions before claiming a planning benefit.
- **Retrospective learning.** Verify zero new A rollouts after the shift in the primary arm. Reject a changed core coordinate, fold sibling, hidden preparation command or recomputed reader using challenge labels. Test relabeling determinism, cached feature invalidation and null or shuffled-target rejection.
- **Revision.** Verify one parent digest across candidates, exact write sets, matched authorized roles, no deployment from SELECT, protected-loss veto, no runner-up after failed VERIFY and no restoration of consumed budget on rollback. Test null, missingness and delayed onset. Distinguish a fault diagnosis from a usable repair.
- **Visual evidence.** Export predetermined ordinary, successful, failed and interrupted examples. Overlay the observation available at decision time, option scores, actual selected skill, requested and measured gaps, and a separate post-settlement grade. Publish native recordings alongside model crops. Never label a scheduled-menu replay as live routing.

**Resources.** The parent measured 1,263,434 parameters on one planning path, including actors and excluding the 22,056,576-parameter frozen backbone. The expert's estimates sum to about 1.30M at K=0 in a different accounting scope that includes a reader. A 71-input replacement with the specified three-mode head adds 2,160 parameters to each modified parent actor, giving 88,132 per modified actor if all else is unchanged. Count actual unique trainable, frozen, inference-only and training-only tensors, shared modules, contexts, calibration and verifier separately at both widths. The bridge, capability model and third outcome head change the budget. No exact system total is promised.

The [parent profile](reports/revision-v2-20261214/CHOICE.md) measured 70.9 ms median and 95.7 ms p95 for the core-only request. Time cold and warm feature extraction, IPC, rendering, actor calls, planning, concurrent workers, simulator pauses, journal writes and updates. Sixteen candidates, three skills, two windows and nine steps imply up to 864 explicit steps per seed before samples or branching. Cache common prefixes. Report p50/p95/p99, missed control deadlines and memory pressure. A faster direct control gets the same comparison rights. Profile before committing to a candidate cap.

<a id="lineage"></a>

## 13. Method lineage and claim boundaries

This is a focused prior-art comparison. Similar ideas exist for every major component. The contribution to test is the **combination of disjoint downstream discovery, archived upstream prediction, an explicit decision-time intervention and verified revision choice**. Do not claim priority for the individual pieces.

| Closest work | What it contributes | What we have to establish beyond it |
|---|---|---|
| [Discovery of Useful Questions as Auxiliary Tasks](https://arxiv.org/pdf/1909.04607), Fig. 1 and method, and [What Should I Know?](https://arxiv.org/abs/2206.06485) | Learning which predictive questions or features are useful is established. | A later placement constraint changes what a separately collected pickup archive teaches. Compare incremental action value at multiple access times. |
| [Hindsight Experience Replay](https://arxiv.org/pdf/1707.01495), Section 3 | Replay experience with alternative goals. | Hold the goal and recorded action fixed while learning a different **predicted consequence**. A hindsight rival needs the same authorized information and equivalent action budget. |
| [STAP](https://arxiv.org/pdf/2210.12250) and [Generative Skill Chaining](https://proceedings.mlr.press/v229/mishra23a.html) | Plan with learned per-skill effects and compatibility across successive skills. | Show incremental benefit from modeling the actual recurrent policies and choosing a successor without a supplied plan. |
| [Compositional Planning with Jumpy World Models](https://arxiv.org/pdf/2602.19634), horizon-consistency objective | Learn effects of policies over multiple horizons. | Test a sensory jump and short local feedback sequence against a matched jump-only model. The proposed bridge is an adaptation, not a reproduction of TD-HC. |
| [IRIS](https://arxiv.org/pdf/2209.00588), Appendix A.3, and [DIAMOND](https://arxiv.org/pdf/2405.12399), Appendix D | Recurrent policies can act on imagined observations. | Preserve the exact motor update and calibrated FK through refreshes, then demonstrate action-dependent gains on physical interactions. |
| [Where Should VLA Policies Take Over?](https://arxiv.org/html/2612.03777v1) | Learn which reachable states are favorable handoff points for a frozen policy. | Compare two genuinely executable skills, including continuation, on the same observation. Measure abstention as well as success. |
| [Grasp-Then-Plan with Failure Attribution](https://arxiv.org/html/2606.03385v1), Section 4.2 | A learned attribution model links grasping and planning failures to corrective optimization. | Show that changing the *representation and its archived forecast* can win against command, score and execution repairs. Test the choice on a separate population. |
| [ReSYNC](https://arxiv.org/html/2606.18328v1) | Recovery experience can motivate new relational predicates and new skills. | Demonstrate continuous sensor distinctions with frozen motor policies, and show when the new evidence can affect an earlier decision. |

### Implementation references

- [DAgger](https://proceedings.mlr.press/v15/ross11a.html), [PerAct](https://arxiv.org/abs/2209.05451) and [ACT](https://arxiv.org/pdf/2304.13705) motivate learner-state supervision, separate manipulation outputs and overlapping action forecasts. The three jaw targets and phase masks here are local design choices.
- [CoordConv](https://arxiv.org/abs/1807.03247) and [DINOv2](https://arxiv.org/abs/2304.07193) supply spatial and pretrained visual features. [Gradient modulation](https://openaccess.thecvf.com/content/CVPR2022/papers/Peng_Balanced_Multimodal_Learning_via_On-the-Fly_Gradient_Modulation_CVPR_2022_paper.pdf) and [SNGP](https://arxiv.org/pdf/2006.10108) are conditional comparisons. None is a guarantee of causal modality use.
- [Flow matching](https://arxiv.org/abs/2210.02747) motivates the optional distributional branch. [Conformal risk control](https://arxiv.org/abs/2208.02814) requires an appropriate calibration objective and assumptions. Entry-set inclusion alone cannot certify task success.
- [E-detectors](https://arxiv.org/pdf/2203.03532) distinguish average run length from other false-alarm criteria. [Bounded-mean betting](https://arxiv.org/abs/2010.09686) motivates a separate sequential inference comparison. No theoretical guarantee transfers automatically to a changing policy.

The expert proposal's unpublished timing estimates, Monte Carlo delays, venue forecasts and blanket non-forgetting guarantees are excluded from measured evidence. The proposal's truncated Phase 1 gate is replaced here by actual matched outcomes and calibration. No acceptance probability or hardware result follows from this architecture.

<a id="timing"></a>

## Appendix · Reproduce the new timing check

The table in Section 2 uses the original lab archive and the existing audit's [sensor-only index](reports/revision-v2-diagnosis-20261214/sensor.json). It does not require launching Isaac Sim. Run in the pinned [lab environment](handoff/V2_01.md) from the repository root. The original evidence and the diagnosis remain independently checkable from Git without the raw run.

```python
import numpy as np
from training.revision_v2.contracts import OUT, REPORT, digest, load
from training.revision_v2.sensors import tip_pose

records = load(REPORT.parent / "revision-v2-diagnosis-20261214/sensor.json")["rows"]
for role in ("B_old_fit", "B_old_valid", "select"):
    delays, after = [], []
    crossed = 0
    for row in records:
        if row["role"] != role:
            continue
        folder = OUT / "slots" / row["slot"]
        assert digest(folder / "seal.json") == row["seal"]
        assert digest(folder / "motion.npz") == load(folder / "seal.json")["motion.npz"]
        with np.load(folder / "motion.npz", allow_pickle=False) as m:
            idx = np.flatnonzero(m["stage"] == 2)
            z = np.array([tip_pose(q)[0][2] for q in m["q"][idx]])
            low = np.flatnonzero(z < .055)
            requests = np.flatnonzero(m["targets"][idx, 7:].sum(1) >= .045)
            if len(low):
                crossed += 1
                if len(requests):
                    delays.append(int(requests[0] - low[0]))
                    after.append(len(idx) - 1 - int(requests[0]))
    print(role, crossed, len(delays), np.percentile(delays, [0, 50, 100]),
          sum(0 <= t < 9 for t in delays), np.median(after))
```

**Provenance.** Parent `42667e1`, 2.0.1 release `de35c4b` and post-run audit `e244408`. Release manifest SHA-256 `d8a45a90320bdaa3adb8b58ce54cc6cf9e1065a09e2bd1d4feac97a00a5d3f97`. Diagnosis manifest `5f417475cc18805fa90f30aac67e8f3b7f165950b2406a7ce49d68432cfb35ee`. The supplied expert proposal has SHA-256 `dc19bd9fd513acecb0437e72921c84ee80720536d8d28f71ed95550bc7749e53`. It is a design input, not a run receipt.

**First implementation checkpoint.** A clean checkout can reproduce both parent audits, derive every event through one reducer, reject a fabricated correction, capture the missing empty near view, and train and test PLACE on properly labeled examples without changing either upstream actor. Do this before allocating the first new world-model archive.
