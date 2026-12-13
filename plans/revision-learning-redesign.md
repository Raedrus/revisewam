# ReviseWAM learning redesign

**Design proposal · 13 December 2026 · Planning only · No training or execution**

[Three mechanisms](#mechanisms) · [Adaptation priorities](#priorities) · [Learning loop](#loop) · [Step 3](#learn) · [Step 4](#reread) · [Step 5](#choose) · [First experiment](#pilot)

**Research question.** Can a later placement failure teach the robot a distinction that it can recover from old pickup recordings, anticipate before grasping, and use to improve the first choice on unseen starts?

**Recommendation.** Keep the three motor routines and DINOv2 weights fixed. Change how we train the hand reader. During training, ask whether the *forecast* of a proposed hand detail improves grasp choice on separate examples. Let that answer update the reader itself. Preserve a zero-detail alternative. A change in the final decision is the outcome of interest.

## 1. What changes in the learning rule?

The [v1.19 study](../reports/revision-blueprint-20261213/README.md) trained a hand measurement on placement outcomes, froze it, and then fitted a forecaster. The later test could reject a measurement, but the error made before pickup could never teach the reader to produce a more useful target. Four of six measurements passed the archive check. None passed the placement check. All revised DINOv2 rankings chose +32 on the 46 recorded starts.

The proposed experiment compares that sequential procedure against one with a gradient through the archive forecast. Both procedures will see the same data. The critical control stops this gradient while leaving the forward computation and training examples unchanged.

There are two different research claims. Report them separately.

| Track | Evidence used to fit | Claim it can support |
|---|---|---|
| **A. Fixed pickup archive** | Historical pickup recordings and separate placement practice. No new pickup-to-outcome training links. | Can placement practice improve the earlier decision by reinterpreting old pickups? This preserves the original [§16.1 claim](../REVISEWAM_ARCHITECTURE_MASTER.md#s16-1). |
| **B. Learning from interaction** | The same data plus a new, explicitly counted training stream linking starts, commands, arrivals and observed outcomes. | Can feedback improve the next policy version, and does rereading the old archive help beyond direct outcome learning at equal cost? |

Run A first. Track B is the proposed extension for learning from new failures. It cannot substantiate the no-new-pickup-training claim. Earlier development runs, including the 66 repeat attempts, stay diagnostic in both tracks.

## 2. Encoder decision and observation contract

**Current code.** The [v3 base, grip reader, fixture encoder and grip adapter](../training/world_model/models.py#L116) use CoordConv. In the [experimental forecaster](../training/revision_encoders/fit.py#L19), DINOv2 replaces the workspace image stream, while the wrist stem and base features still come from CoordConv-based modules. The [additional wrist measurement](../training/revision_blueprint/discovery.py#L25) uses DINOv2 patches. The [final ranking](../training/revision_blueprint/replay.py#L34) retains the old transport scores and, for the residual arms, the old hand and fixture scoring path. The current experiment is a hybrid.

**Proposed candidate.** Replace every learned visual input on the new first-choice path with the same frozen DINOv2 ViT-S/14. Preserve v3 as an untouched comparator. In a first migration check, hold the old transport factor fixed across arms and label this explicitly as hybrid. For a fully DINOv2 path, train one common transport head from the archived sensor-derived lift and arrival flags and replace the old fixture and grip scoring paths as well. Compare sequential and coupled learning within each encoder configuration. Report any loss from replacing the encoder separately. A failed encoder migration leaves the hybrid comparison available. Never describe the hybrid as a complete replacement.

| Signal | Earliest availability | Permitted use |
|---|---|---|
| Workspace and wrist RGB, nine joints, calibrated fingertip, public goal and candidate command | Before pickup | Forecast and ranking. Infer the station from visible RGB in the isolated replay. No supplied layout ID. |
| Rectified nest RGB | Before pickup | Destination scoring. No nest input to the transferable hand reader or archive forecaster. |
| Hand-focused wrist RGB and four ticks of left finger, right finger and their sum | After carry, before PLACE | Training reader and diagnostic substitution. The student must forecast the reading before pickup. |
| Blinded final RGB review | After settlement | Training label for designated training examples. Retain unknown labels, report coverage and exclude them from binary losses. |
| Three-second tracking signal | During PLACE | Optional diagnosis after sealing the main analysis. Exclude it from targets, sample selection, rewards, tuning and inference. |
| Simulator geometry, object state and physical verdict | Scene construction and independent evaluation | Setup, integrity checks, ruling out faults and final grading only. No learning, calibration, policy inputs or model selection from privileged fields. |

Reuse the [pinned DINOv2 preprocessing](../training/revision_encoders/features.py#L43). A 128 × 128 crop yields 16 × 16 patch vectors of width 384 after the existing resize. Cache them separately by view and checkpoint. Start with 4 × 4 pooled patches for pickup and hand views, and negative end, positive end and whole-crop pools for the nest. Feed joints through a separate MLP. The reader receives no command, destination, later frame or job identifier.

<a id="mechanisms"></a>

## 3. Research mechanisms to adapt

| Question | Established mechanism | ReviseWAM adaptation and limit |
|---|---|---|
| What future detail should the robot learn? | [Value-driven Hindsight Modelling](https://arxiv.org/abs/2002.08329) learns future features useful for value estimation. [Kearney et al.](https://proceedings.mlr.press/v199/kearney22a.html) use meta-gradients to shape predictions for downstream control. | Use the handoff as the latest transferable observation. Train the reader through the forecast of that observation. A useful detail must survive the removal of all future inputs at decision time. |
| Which earlier action deserves credit? | [Hindsight Credit Assignment](https://arxiv.org/abs/1912.02503) reasons about earlier decisions in light of later outcomes. [Chaining Behaviors from Data](https://proceedings.mlr.press/v155/singh21a.html) studies reuse across separately collected behaviors. | In B, use repeated randomized executions of the actual commands to estimate differences in seating rates. A failure alone does not identify an alternative that would have succeeded. This experiment estimates paired differences directly. The HCA estimator would require a separate comparison. |
| How should a better representation change behavior? | [Deep Affordance Foresight](https://arxiv.org/abs/2011.08424) represents the availability of future skills. [TOG-Net](https://arxiv.org/abs/1806.09266) evaluates grasps through the subsequent manipulation task. | Estimate whether the resulting hand will let the frozen PLACE routine seat the tab in a particular rack. Include a direct task-success predictor with the same evidence. |
| How can the learning signal pass through archive fitting? | [Bertinetto et al.](https://arxiv.org/abs/1805.08136) differentiate through a closed-form ridge solution in meta-learning. | With a frozen backbone and 144 training pickups, precompute the feature kernel and differentiate through the label-to-forecast map. Validate the gradient numerically. |

These works motivate parts of the design. The combination and its benefit on this task remain hypotheses. The defensible contribution would be a demonstrated transfer through the old archive, with an action improvement that disappears when the revised prediction is removed.

<a id="priorities"></a>

## 4. What to build first

| Priority | Decision | Why |
|---|---|---|
| 1 | Implement the direct and sequential controls, the differentiable forecast, and the zero-detail option together. | They separate the value of a new target from ordinary scoring improvements and extra capacity. |
| 2 | Train the fixed-archive version and measure how well the hand and forecast paths agree on held-out groups. | This is the minimum change needed to test the original transfer claim. |
| 3 | Qualify repeated action contrasts before training with new end-to-end outcomes. | Only 2 of 11 nominal starts reproduced their original winner twice. A winner from one run is a weak training target. |
| 4 | Add interaction feedback in batches and compare it to a direct outcome learner with identical access. | This tests whether incoming failures actually modify future first choices. |
| Defer | Mixture forecasting, continuous-control RL, new cameras and changes to motor routines. | Distinct grip modes remain unverified. There is one discretionary action in the current task. |

Keep the five original routes. I4 checks whether a failure is attributable to a choice. I3 accounts for starts where every command struggles. I2 is the competing fixture-only explanation. I5 acts through differences between actual candidate scores. I1 activates only with evidence of separate conditional hand outcomes. The [existing implementation](../training/revision_blueprint/README.md) supplies the baselines and evaluation machinery.

<a id="loop"></a>

## 5. Proposed learning architecture

~~~mermaid
flowchart TB
    H["Recorded arrival wrist RGB + fingers"] --> R["Learned hand reader R"]
    R --> Z["Target detail on old pickups"]
    X["Before pickup: RGB + joints + goal + action"] --> G["Archive forecaster G"]
    Z -->|"fit on archive training groups"| G
    N["Starting nest RGB"] --> V["Frozen DINOv2 + destination projection"]
    V --> Q["Task score for each grasp"]
    G -->|"forecast only"| Q
    Q --> P["Choose one grasp"]
    P --> E["Fixed GRASP, CARRY, PLACE"]
    E --> Y["Blinded outcome review on training stream B"]
    Y -.-> L["Task and action preference losses"]
    Q -.-> L
    L -.->|"training gradient through archive solve"| R
    R -.-> B["Placement practice loss on measured hands"]
    V -.-> B
~~~

Solid paths include archive fitting. At deployment, load a compiled forecaster. Only the starting sensors, allowed task inputs, forecaster, destination scorer and fixed executor are required. Dotted connections are training-only. Track A omits the interaction outcome loop and uses separate placement supervision plus within-archive forecast validation.

<a id="learn"></a>

### Step 3 · Learn the missing distinction from later evidence

Let $h$ be an observed arrival hand, $n$ the starting nest crop, $x$ the pre-pickup sensor packet, $u$ the grasp offset and $g$ the public goal. Learn a small vector $r_\phi(h)$ of width 0, 1 or 2 using the hand patches and finger history. A separate network $a_\psi(n)$ says how much each coordinate matters for this nest. Start with wrist RGB and finger readings together. Wrist-only and finger-only are removal controls.

For a **measured** hand, use the residual logit

$$
q_{obs}=q_0(c(h),n) + a_\psi(n)^\top r_\phi(h).
$$

Here $q_0$ is a strong, separately fitted and frozen scorer over the baseline hand code. The zero-width arm recovers it exactly. For the DINOv2-only configuration, train a four-coordinate baseline reader and fixture scorer on the same visual-label split using DINOv2 features. Forecast the baseline code $\hat c$ from the same 144 archive starts with the same solver as the residual, then freeze this baseline before comparing residual methods. Train the transport head separately and use identical weights for every candidate in this configuration. Never imply that a coordinate means slip, depth or tilt without an independent intervention.

**Supervision.** Fit binary cross-entropy on the reviewed seated/missed outcome of actual placements. For matched same-nest alternatives, use a pair loss only when their labels or repeated rates support a contrast. Penalize unstable features under benign image changes. Normalize each coordinate on the training groups only and reject collapsed coordinates. A generic parameter-matched residual and a richer old-code scorer receive the same training examples.

**What changes from v1.19.** During each teacher update, evaluate how well the current target can be forecast on archive sessions excluded from the inner fit. Backpropagate that error through the archive solve. In track B, also send the pre-pickup task error back through this solve. This gives the reader direct feedback about what a student can use. Keep a stop-gradient arm to measure the value of that connection.

**Credit assignment in B.** For each nominal preparation, randomly order all three commands and reset before every attempt. Compare matched repeat blocks. For commands $u,v$, count discordant paired outcomes $w_{uv}$ where only $u$ seats and $w_{vu}$ where only $v$ seats. Use a smoothed preference

$$
t_{uv}=\frac{w_{uv}+1}{w_{uv}+w_{vu}+2}, \qquad
\omega_{uv}=\frac{w_{uv}+w_{vu}}{w_{uv}+w_{vu}+2}.
$$

Train a soft binary preference on the score difference with weight $\omega_{uv}$. Both-win and neither-win pairs add no directional evidence. Their individual trials still train task success. Count blocked transport as a task miss when verified by permitted observations. Do not invent an arrival hand for it. Keep unreadable outcomes explicitly missing.

For example, three +12-only outcomes, one +32-only outcome and two ties give a +12 preference of 4/6 and weight 4/6. This example describes matched resets. The outcome of the unchosen action in any individual episode remains unknown. Compute each block's predicted contrast from its own *pre-choice* views with all candidate scores evaluated on each view. Compare average score differences across matched views. Log order and view differences for audits only.

<a id="reread"></a>

### Step 4 · Reread old executions and teach the forecast

1. Use only the fixed rack-free archive for the forecast fit. The historical split has 144 training pickups across eight sessions and 36 development pickups across two sessions. Keep matched triples and complete sessions together. The 36 are for development readback only.
2. For each proposed reader, compute $Y_\phi=R_\phi(H_A)$ on the recorded arrival crops and finger histories. Each row is a target for the grip that actually arrived. An old pickup has no observed outcome at a rack it never encountered.
3. Build $X_A$ from frozen DINOv2 pickup and wrist features, standardized joints, public command and goal. Begin with the existing command and station partition. Use no fixture image in this map. Report coverage separately for every cell. Do not extrapolate unsupported cells silently.
4. Within each training fold center features and targets on the inner training rows. For one query matrix $X_*$, use a differentiable ridge solve with the same scaling as the [existing archive fit](../training/revision_forecast/fit.py#L112).

$$
\widehat R_* = \bar Y + K_{*A}(K_{AA}+\lambda I)^{-1}(Y_\phi-\bar Y).
$$

Here each kernel is a scaled inner product of the centered features. Use a linear solve and cache only factors independent of the reader. Start with $\lambda=0.1$ on the scaled kernel. Do not detach the archive targets or compile the affine map inside the coupled training step. Compare an otherwise identical update that detaches the targets. For the first coupled run, keep the upstream feature matrix fixed. Train only the hand measurement and its interaction with the nest, plus the common calibration in B.

5. **Track A.** Fit inner maps on six training sessions and rotate two held-out training sessions over four folds. Penalize normalized forecast error on the two held-out sessions against detached reader targets, together with the placement objective from step 3. This tests whether making the target easier to anticipate improves transfer. It contains no real end-to-end grasp preference gradient.
6. **Track B.** Use the archive map to forecast the target for each candidate on new interaction TRAIN starts. Compute the task and preference losses from those starts. Differentiate them through the solve into the reader. Those interaction examples now influence the target, so account for their full cost. Do not reuse them as development or confirmation.
7. Freeze the selected reader and reissue all 144 labels in one coordinate frame per seed. Refit the final map on all training rows. Verify that its compiled inference outputs match the differentiable version. Keep rejected versions and their scores for audit.

**Example of an update in track B.** Suppose +12 repeatedly seats more often than +32 on one rack. The model scores +32 higher. The preference loss asks for a larger +12 margin. The gradient moves through the forecast into the targets assigned to similar old grasps. The placement loss checks whether the changed hand measurement still explains what the observed hand can do. If a simple fixture correction wins the comparison, keep the original reader. The old recordings never receive fictional seat labels.

**Failure checks.** Test the gradient on a small synthetic batch against finite differences. It must reach the reader through the predicted path and vanish when that path is detached. Shuffle targets within command and station, remove visual features, replace the target by its training mean, and remove the archive entirely in B. If a constant reading or command lookup matches the model, the candidate has failed to demonstrate within-command information.

<a id="choose"></a>

### Step 5 · Change the earlier choice and verify the cause

Compute all three scores from the same start packet. Replace the measured hand term by its forecast. Initially use the original transport-weighted ranking rule.

$$
q_u=q_0(\hat c_u,n)+a_\psi(n)^\top \hat r_u,\qquad
S_u=T(x,u,g)\,\sigma(q_u).
$$

$T$ is the fixed lift × arrival score within each comparison. Keep it identical across matched arms. Treat $S$ as a ranking score. If using a binary task loss, learn a shared monotone calibration on TRAIN groups only and use its logits for that loss and the pairwise differences. A calibrated score fitted on the test starts would be leakage.

| Objective | Track A | Track B |
|---|---|---|
| Observed-hand placement loss on reviewed practice | Yes | Yes |
| Archive session forecast error through the solve | Yes | Yes |
| Task success loss from start, action and terminal RGB review | No | Yes |
| Soft preference between competing grasps on new complete menus | No | Yes |
| Three-second error, simulator object state or evaluator score as supervision | Never | Never |

For each permitted start and action let $\ell_u$ be the calibrated logit of $S_u$. For a matched block, average these logits across its starting views before taking pair differences. The proposed objective is

$$
L = L_{\rm placement} + 0.25 L_{\rm archive}
    + \mathbf{1}_{B}\left[L_{\rm task} + 0.25 L_{\rm preference}\right].
$$

- $L_{\rm placement}$ uses observed-hand binary cross-entropy, a 0.25 weighted loss on supported same-nest pairs and a 0.1 consistency penalty under small brightness changes.
- $L_{\rm archive}$ is the fold-held-out squared error of each coordinate in training-standard-deviation units. Use a scale floor, a minimum variance check and a within-command shuffle to detect constant or shortcut targets. The forecast and reader must agree on one normalization convention.
- $L_{\rm task}$ is binary cross-entropy on $\ell_u$ for the executed command and its reviewed outcome. Keep every readable attempt, including misses when no alternative seated.
- $L_{\rm preference}$ averages $\omega_{uv}\,\mathrm{BCEWithLogits}(\bar\ell_u-\bar\ell_v,t_{uv})$ over the three unordered pairs. Use the same order for scores and counts. Give each nominal condition equal weight.

These weights are starting hypotheses. Use a zero-weight ablation for each new term. Track both gradient magnitudes and the fraction of decisions that change. Do not tune against the old IO incidents.

**First choice.** Pick the largest score among −12, +12 and +32 mm. Resolve an exact tie toward the lower offset. Preserve the complete-menu ranking even when the optional risk head warns. Never supply the actual arrival, post-lift correction or later tracking signal to this ranker.

**Feedback cadence.** In B, freeze one policy version, log its predictions before motion, collect a complete randomized training batch, obtain blind visual labels, then train the next version. Evaluate the prior and updated versions on a disjoint batch. Keep an immutable baseline. This is batch learning from one decision per attempt. A later chosen-action-only stream would need logged exploration probabilities and a different evaluation protocol. Full temporal-difference control can wait until there are multiple discretionary actions.

<a id="pilot"></a>

## 6. First experiment and implementation order

All counts below are proposed planning budgets. They are independent of the sealed historical studies.

| Work unit | Evidence and budget | Deliverable and decision |
|---|---|---|
| 0 · Migration and parity | No new motion. Record the visual graph, hashes and source membership. | Reproduce v3 and the hybrid baseline. Prove the DINOv2-only export has no CoordConv dependency. Compare matched versions before combining conclusions. |
| 1 · Fixed-archive pilot | Up to 260 reviewed placement TRAIN rows, 96 historical development placements and 144/36 pickup rows. Strip the 36 sliding TRAIN examples down to the hand, destination and visual label for this fit. No start-to-outcome join. Three seeds, common folds and equal optimizer budgets. | Fit baseline, sequential, coupled and detached controls. Report outcome loss, within-command forecast gain, stability and gradient checks. No fresh pickup data for fitting. |
| 2 · Repeat variability | Diagnostic only. Four previously examined settings, both competing commands, two rendering conditions and three paired repetitions. 48 attempted branches. | Compare cached reset RGB against newly rendered reset RGB at matched order and initialization. Keep live joint feedback and lift correction. Record RGB localization, hand variation and final outcomes separately. This isolates one source of variability only. No learning from these repeats. |
| 3 · Interaction pilot, separate claim | Proposed budget of 12 new training conditions and six separate development conditions × three commands × four repeats = 216 attempts. Balance two guide layouts and pickup-stop conditions across groups as closely as possible. Keep related resets together. | Count all 144 training and 72 development attempts. Fit direct outcome and coupled models with equal exposure. Defer a policy conclusion if there are too few discordant blocks or only one action ever wins. |
| 4 · Independent test | No confirmation data opened in this proposal. Size the trial from development-level paired variance under [§17.2](../REVISEWAM_ARCHITECTURE_MASTER.md#s17-2). | Precommit candidate, controls, effect size, blocks, retention margin, stopping rule and seed aggregation. Seal choices before grading. |

For the first comparison use seeds 0, 1 and 2, 120 full-batch AdamW updates per fit, learning rate 0.001, weight decay 0.0001 and gradient norm clip 5. Keep the DINOv2 backbone in evaluation mode. Hold out complete placement sessions. Within the first pilot use the same training-session folds and final checkpoints for every matched arm. Log compute and archive passes separately. These are proposed defaults, subject to review before execution.

The first implementation should isolate the reader, differentiable solver, action-value loss and export in a new package. Reuse the existing [sensor packet](../training/revision_study/contracts.py#L32), [frozen backbone](../training/revision_encoders/features.py), [session grouping](../training/revision_discovery/data.py#L66), and [evaluation receipts](../training/revision_blueprint/check.py). Keep the historical packages immutable.

### Controls and stops

- **Information parity.** In A, use a direct student distilled from the same supported teacher scores. In B, add a direct outcome model and a direct outcome model with the same auxiliary grip supervision. Match DINOv2 access, extra examples, updates, parameter budget and tuning opportunities. A direct model trained with new outcomes has a different evidence budget from an archive-only model.
- **Placement.** Carry forward the development screen of at least 0.005 lower session-weighted Brier score than the strongest cheaper model on grouped and separate development, improvement in at least two seeds, and relative brightness drift below 0.25. Retain the unchanged reading if a richer scorer suffices.
- **Predictability.** Require at least 5% mean normalized MSE improvement over the strongest mean, command, RGB and shuffled control and a positive gain in two seeds. Examine each command and station. Poor support is an unresolved result.
- **Utility.** Require improvement in first-attempt seating over v3, fixed choices and the best matched direct control on new complete menus. Report paired gains and losses, including all-failure and multiple-winner cases. Removing the predicted detail must reduce the gain on those same starts. Check old-task retention and a nuisance condition where no revision is needed.
- **Integrity.** Group by nominal reset, keeping all views, commands and repeats together. Count model seeds separately from physical evidence. Keep physical grades outside the optimization and selection loop. Store all attempted runs and missingness. A fresh test can reject a candidate, but its labels cannot become tuning data for another pass at that test.

**Decision after the pilot.** If a direct predictor wins, report that result. If the teacher improves and the archive forecast fails, retain it for post-arrival diagnosis. If the structured method wins only with fresh interactions, claim interaction-assisted improvement. Only track A can support the original fixed-pickup-archive claim.
