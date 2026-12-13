<!-- PAGE Research report -->

# ReviseWAM

## Learning What to Predict When Familiar Skills Meet New Constraints

![Franka holding a tab above a receiving rack in Isaac Sim](figures/wrist.png)

A robot can carry a part all the way to the rack and still leave a finger in the way. What could the robot have learned to predict before it touched the part?

**Method reconstruction, adaptation and research design**  
12 December 2026 · Isaac Sim · Source revision 87b841c

<!-- PAGE Reader’s guide -->

## Abstract

All 180 recorded tabletop pickups in ReviseWAM passed their lift and arrival checks. When the same style of pickup feeds a tight rack, the hold that the robot delivers can determine whether the part seats. This report examines how placement experience can supply a new prediction target for a familiar skill. A reader learns a grip representation from prepared placements. The robot applies that reader to old, rack-free observations and learns to forecast its output before pickup. An audit of the implementation and archived simulation reproduces all 222 primary decisions across three checkpoints. The revised policy selects a seated grasp whenever any tested command seats on three fresh panels. In a new comparison, a control that keeps the v2 reader and forecaster makes the same choice in 220 of 222 cases. A second test shows that changing only the fixture image reliably switches those choices. Together, these results separate evidence that a model uses a destination from evidence that it needed a new upstream representation. The proposed next method uses disagreement between explanations to choose placement trials, then requires a candidate detail to explain outcomes, be forecastable from old records and improve first-grasp decisions. This final capability remains a research proposal.

### Reading paths

| For a discussion about | Read |
|---|---|
| The research question and closest precedents | pp. 3–11 · Problem, search and literature |
| The complete implemented pathway | pp. 12–18 · Data, equations and a worked example |
| What changed between the original run and v3 | pp. 19–25 · Results and new offline diagnostics |
| What to do with the earlier five proposals | pp. 26–30 · Adaptations and rejection tests |
| How a robot could choose its own prediction target | pp. 31–42 · New design, controls and decision criteria |
| Exact records and rerun instructions | pp. 43–49 · Evidence guide and references |

TheOneWAM and RelayWAM are historical project names. **ReviseWAM** is used throughout. Pool A and Pool B designate datasets. Fixtures A, B and C designate physical layouts in simulation.

<!-- PAGE Research question -->

## 1. When a successful grasp becomes a bad choice

A Franka Panda must move a 90 × 24 × 12 mm tab into a keyed opening. The motor routines know how to lift, carry, lower and withdraw. A pickup can pass both transport checks yet leave the jaws beside a guide. Nothing in the two positive transport labels tells the learner which of these apparently successful pickups will permit a flush placement.

![Pre-pickup workspace showing a tab, a close green stop and a receiving rack](figures/workspace.png)

*Figure 1. Archived pre-pickup view, Fixture A, reset 0. The green stop changes the slide during pickup. The gray guides and brass lip constrain placement. The policy sees crops and robot readings. Source S1.*

### Three questions govern the report

**RQ1 · What changes?** Can separate placement experience expose a useful property of a familiar grasp, and can the robot forecast it before contact using its old observations?

**RQ2 · What is distinctive?** Which part goes beyond placement-aware grasping, ordinary skill composition, hindsight learning and direct prediction of downstream utility? Which simpler explanation survives the actual comparisons?

**RQ3 · What would count as discovery?** Can a robot decide whether to update its fixture interpretation, revise an existing forecast or introduce a new measurable detail, then validate that choice on fresh decisions?

The distinction matters in practice. A robot that already represents the necessary grip can learn a new constraint cheaply. A robot that discarded the critical distinction must return to its old sensor records. If those records never captured it, a new learning objective alone cannot recover it.

<!-- PAGE Research method -->

## 2. How the evidence was checked

### Source reconstruction

The audit follows the deployed data path from the production collectors through the saved split manifests, fitted modules, frozen inference, executions and evaluator. Commit **87b841c** anchors the code. Local archived models, RGB files and outcome records under the historical project directory supply evidence beyond the Git checkout. Dated design notes describe intent. The later per-run receipts resolve differences in status, including the completed B test and stopped C adaptation.

The source report supplied a set of claims to check. Its component names and plots carry no independent evidentiary weight. Three different questions require different records.

| Question | Strong evidence available here | Limit |
|---|---|---|
| What did the model see? | Loaders, tensor calls, checkpoint configuration and CPU replay | A source audit cannot eliminate visual shortcuts. |
| Which command won? | Hash-sealed decisions joined to all three executed alternatives | Checkpoints share those outcomes. |
| Did the tab seat? | Blind terminal RGB for A, saved PhysX states for B and C | No hardware evaluation. The two label protocols differ. |
| Was a new target necessary? | Frozen controls, paired scores and sensor substitutions | A controlled intervention on the learning procedure is still needed. |

### Literature search

The focused search covers **44 primary works from 2000 through 12 December 2026**. It combines the project reading list with title, method and citation-chain searches across arXiv, proceedings and author manuscripts. Search families included task-oriented grasp displacement, placement-aware ranking, chaining independent skills, hindsight features, predictive questions, predicate invention, cross-stage attribution, decision sufficiency, failure replay and world-action model calibration.

The selection criterion was concrete overlap with a method step, an alternative explanation or a proposed diagnostic. Full method sections were prioritized for close competitors. Secondary summaries were excluded as evidence. The bibliography links the inspected papers, including preprints. This is a targeted comparison, with no claim of exhaustive coverage or publication priority.

**Verification boundary.** This study reuses recorded outcomes. The additional calculations ran on frozen weights. No new robot motion, policy training, fixture adaptation or hardware experiment was conducted.

<!-- PAGE Literature map -->

## 3. Four ways the same behavior can arise

Imagine two robots choosing the same offset. One detects the lip and applies a rule. Another anticipates how the tab will sit in the gripper. A successful placement does not reveal which explanation is correct. The comparison needs to separate the source of the target, the prediction made before contact and the component allowed to change.

| Family | What the learner acquires | Closest alternative to ReviseWAM | Discriminating evidence |
|---|---|---|---|
| Task-aware selection | A placement-compatible grasp or its utility | Predict the answer directly or predict a specified displacement | Hold the teacher and trials fixed. Change the student target. |
| Skill composition | A transition, feasibility function or continuation value | Compose existing dynamics with a new placement scorer | Keep the old representation and retrain only the scorer. |
| Representation revision | A feature or predictive question selected for later usefulness | Learn a future feature and distill it into an earlier model | Change what later experience teaches while preserving the old recordings. |
| Failure-driven discovery | An explanation, predicate, recovery or missing distinction | Route failures to a targeted correction | Demand correct restraint when the old forecast is sufficient. |

*Table 1. A method can contribute to several columns. The grouping assigns each work to the mechanism that most closely challenges the present claim.*

### Three standards of success

1. **Choice utility.** A better action is selected on fresh physical branches under identical candidate and controller budgets.
2. **Predictive revision.** The earlier model gains a distinct, forecastable target that contributes beyond a stronger scorer using the original state.
3. **Discovery.** Under a stated sensor and intervention budget, the system selects which additional distinction to preserve and demonstrates when it can leave the existing representation intact.

Sections 4–7 examine these alternatives. Sections 8–9 address how world models should be evaluated and which elements of recent visual or contact models transfer to this setting.

> A useful forecast can be learned without discovering a physical law. A successful choice can also be made without learning a new forecast. The experiments must distinguish those claims.

<!-- PAGE Related work  /  Grasping -->

## 4. Placement-aware grasping already anticipates the next constraint

The closest assembly precedent is Zhao, Troniak and Kroemer [1]. Their grasp planner predicts lift success, forecasts a four-dimensional post-grasp displacement and evaluates insertion quality. The displacement comprises three translations and an in-plane rotation. Pick2Place [2] approaches the coupling through a representation of grasp and placement affordances. Both anticipate a downstream geometric constraint before committing to a grasp.

### A change in where the prediction target comes from

In Zhao et al., a designer has already specified the displacement vector when lift data are recorded. In ReviseWAM, the four values are learned from placement outcomes. Their common dimension is incidental. Learning the target after collecting the lift observations could let a robot exploit a phenomenon it did not know to label at collection time. That possibility is valuable only when the old sensor trace actually contains the distinction.

Liu et al. [3] start with grasps that have passed pick–lift checks, then learn to rank them for a fixed placement target using planning and execution evidence. Grasp-TAGS [4] distills a privileged downstream critic into a lightweight selector. These papers establish strong alternatives to maintaining an explicit grip forecast. A placement-aware ranking result alone does not resolve the design choice.

| Method | Signal used to judge a grasp | Test it motivates |
|---|---|---|
| Zhao et al. [1], §§3.2–3.4 | Specified displacement and insertion quality | Predict camera-derived offset and depth from the same archive. |
| Pick2Place [2], method | Object-centric placement and grasp constraints | Use calibrated clearance or relative geometry. |
| Liu et al. [3], §§III–V | Execution-aware ranking of admitted candidates | Separate the candidate ceiling from the ranker. |
| Grasp-TAGS [4], §IV-D | Distilled target-conditioned utility | Give a direct student the same revised teacher and examples. |

*Table 2. Each alternative is a concrete mechanism. The proposed local controls adapt its central idea to the rack sensors and data budget.*

**Implication for ReviseWAM.** The most defensible comparison asks what it buys to forecast a reusable hold when another student can predict the teacher’s final score in a single step.

<!-- PAGE Related work  /  Skill composition -->

## 5. Composing old experience with new placement evidence

Deep Affordance Foresight [5] learns dynamics that preserve what future skills can do. STAP [6] uses skill-specific dynamics and value functions to coordinate separately learned policies. Both make a future skill’s feasibility relevant to an earlier decision. They therefore narrow the question to the mechanism by which a new distinction enters an existing transition model.

Sequential Dexterity [7, §4.2] learns a transition feasibility function from a history near a skill boundary and uses it to fine-tune earlier policies. This is a particularly close example of changing what happens upstream when a later skill is difficult. ReviseWAM holds the actual motor routines fixed. Its intervention concerns the model and the grasp selected from the same bank.

### Independent datasets do not settle novelty

Singh et al. [8] connect prior experience to new tasks through offline value propagation. Actionable Models [9, §4.2] exploit goal relabeling and chaining across episodes. Both can recover value from disconnected data where the states and coverage permit the connection. ReviseWAM instead uses a shared observation interface. A separately learned function of wrist RGB and finger readings becomes a target on the old trajectory.

| Mechanism | What crosses the skill boundary | Main assumption |
|---|---|---|
| Future affordances [5] | Predicted skill feasibility | Training covers useful skill sequences. |
| Composed skill values [6] | Success values at predicted states | The predicted successor is within support for the next evaluator. |
| Transition feasibility [7] | A signal for earlier policy improvement | Earlier policy updates are possible. |
| Offline chaining [8, 9] | Goal-directed value across trajectories | Old and new data connect in a suitable state space. |
| ReviseWAM | A learned hold target applied to earlier observations | The prepared-hold reader remains meaningful after free pickup. |

*Table 3. Different methods depend on different kinds of overlap. ReviseWAM shifts the burden to the comparability of handoff observations.*

A strong challenge is a frozen, expressive base model with a placement head. If it succeeds with matched supervision, the new scene may have changed only the interpretation of an existing state. The case for revising upstream targets would then require another constraint.

<!-- PAGE Related work  /  Learned targets -->

## 6. Learning what to predict has a long history

Value-driven Hindsight Modelling [10, §§3.1, 3.3] learns future features that inform a value estimate and predicts them from current information. PlanWAM [11, §§3.3–3.5] trains a planning-shaped representation with future observations and distills it into a history-conditioned predictor for driving. Both challenge the claim that learning a useful future representation and forecasting it earlier is by itself a new learning principle.

### Outcome relevance and predictability can diverge

Veeriah et al. [12] use meta-gradients to discover predictive questions that help a primary learning task. Kearney et al. [13] connect learned predictions directly to decision making in a stream of experience. Their treatment of utility makes a difficult case for any manually chosen feature family. It is possible to learn what to predict without the specific placement supervision used here.

Hindsight Experience Replay [14] changes which achieved goal an old trajectory is trained to reach. The rack protocol makes a different use of hindsight. An old wrist frame supplies a newly learned target for the hold actually observed. It cannot reveal how that old episode would have seated in a rack that was absent.

| Comparison | Learned from the future | What is available earlier |
|---|---|---|
| Hindsight modelling [10] | A return-relevant feature | A prediction of that feature |
| PlanWAM [11] | Planning-shaped future tokens | History-conditioned latent predictions |
| Question discovery [12, 13] | Targets optimized for downstream learning or use | Estimated answers |
| Hindsight replay [14] | Achieved goals used for relabeling | A goal-conditioned policy or value |
| ReviseWAM | A placement-trained function evaluated on old holds | A candidate-specific forecast before pickup |

*Table 4. All five reuse information acquired after an action. The source and timing of supervision differ.*

**The narrower opportunity** is to teach a reader on a second collection, return to fixed upstream data gathered without the new constraint, and demonstrate a better first decision without collecting new upstream training examples. That protocol separates acquisition of the new target from the records used to forecast it.

<!-- PAGE Related work  /  Discovery and repair -->

## 7. A later failure can have several earlier causes

Jonsson and Barto [15] already tested state distinctions for temporally extended options using stored transitions. SkillWrapper [16] and ReSYNC [17] revisit the representation itself through symbolic invention or failure-recovery experience. They establish that an agent can use inconsistent outcomes to refine abstractions for planning. A useful difference here would be the requirement that a proposed distinction also be visible in the old archive and predictable before a new action.

### The plug-insertion example is direct prior art

ReTrace [18, Fig. 1 and §3] explicitly traces an insertion collision back to a successful but unsuitable earlier grasp. It refines candidate corrections through experience memory. GTP-FA [19, §§4.2–4.4] assigns weakly supervised failure modes and routes optimization between grasping and planning. Both already address downstream failures that motivate an upstream change.

| Explanation for a failed placement | Minimal response | Evidence still required |
|---|---|---|
| The current fixture view is misread | Repair the fixture encoder or scorer | The same old grip codes now suffice on fresh fixtures. |
| The delivered hold was mispredicted | Repair its transition forecast | Substituting the observed code rescues ranking repeatedly. |
| The hold representation merges consequential differences | Learn an extra measurable feature | Richer observed evidence helps a matched scorer and can be forecast. |
| No offered grasp works reliably | Inspect candidate coverage and execution | Repeat the alternatives before assigning a prediction error. |

*Table 5. These are competing explanations proposed for diagnosis. The current software does not assign them autonomously.*

**A correction to the earlier review.** The +31.3 and +54.0 percentage-point PPO and BC gains in GTP-FA v1 refer to the original policy, arm 00. Arm 11 is the naive joint update. The revised paper gives +31.5 and +54.1 against 00 [19, Table 1]. A comparison against an unchanged system and a comparison against joint optimization answer different questions. The same distinction applies to the original and repaired ReviseWAM bundles.

<!-- PAGE Related work  /  Evidence -->

## 8. Predicting consequences and making a choice

Wei et al. [20] distinguish preserving physical mechanisms, candidate costs and the selected decision. The Value Equivalence Principle [21] explains why agreement on relevant value computations can be sufficient. VaGraM [22] puts this intuition into model training by weighting prediction errors according to value gradients. Together they suggest that measuring grip reconstruction alone cannot settle the robotics claim.

For example, a function that maps every score above 0.5 to a value near one can preserve the winner while damaging the interpretation of its confidence. A model can also be accurate on many easily rejected grasps while misordering the two that matter. These cases need separate measurements.

| Claim | Appropriate readout | Failure it would otherwise miss |
|---|---|---|
| The forecast responds to the command | Within-start change across alternatives | Copying the current observation |
| It attributes the outcome to the right command | Signed ordering on executed discordant pairs | A large response in the wrong direction |
| It chooses well | First-pass seating and paired losses | Good average discrimination with poor top choice |
| It identifies an unsuitable set | Selected-score reliability and all-failed cases | Confident selection when every alternative fails |

*Table 6. A test becomes more informative when it uses executed alternatives from the same start.*

Strohm et al. [23] study when low action sensitivity warns that a model is hard to plan with. Ansari et al. [24] compare obstructing and harmless edits, and Zhou et al. [25] examine whether a predicted consequence belongs to the right action. A useful pre-deployment probe therefore needs both a positive response and an invariant control. Section 12 applies that logic to actual fixture crops.

CureWM [26, Table 5] reports a value gap of 0.124 versus 0.014 for two matched-count failure sources on its LIBERO evaluation. FACT [27] separates learning from failure outcomes from copying failed behavior. Neither result measures ReviseWAM grasp success. UNISafe [28] also makes the exchangeability assumption behind calibration explicit. A threshold learned on Fixture A alone has no automatic guarantee on a shifted fixture.

<!-- PAGE Related work  /  World models -->

## 9. Which world-model ideas transfer?

DINO-WM [29] predicts visual features under actions. HWM [30] decomposes planning across time scales. VQ-WM [31] combines quantized states, a controller-dependent distance and discrete search. They address a real difficulty of long-horizon control. The present rack task fixes the GRASP → CARRY → PLACE sequence and enumerates three scalar offsets. Changing that action space would change the scientific comparison.

ReWAM [32] studies how action learning shapes a representation. HiTac-WAM [33] forecasts tactile quantities and verifies the chosen execution against its forecast. ForceWAM [34] learns from demonstrations and play to separate desirable futures from action-conditioned contact responses. Utility-WAM [35] tests whether generating a visual future changes an action beneficially. Their transferable idea is to ask which prediction changes the decision, under which observation contract.

| Design axis | What can be adapted now | What would require another system |
|---|---|---|
| Temporal hierarchy [29–31] | Compare predicted and observed states at a fixed boundary | Learning a code graph, subgoal planner or new controller |
| Representation shaping [32] | Control which losses update the reader | Transplanting a pretrained video architecture |
| Tactile and force forecasting [33, 34] | Compare the expected hold to the measured hold | Wrench feedback, tactile sensing or learned compliance |
| Conditional computation [35] | Ask when an additional prediction changes ranking | Savings from skipping a video generator absent here |

*Table 7. Transfer the experimentally relevant question together with the test needed to answer it.*

### The precise novelty hypothesis

Among the studies inspected, the closest mechanisms occur in different combinations. The question worth testing is whether a placement-trained measurement can revise an earlier, action-conditioned forecast by reusing an independent archive, then improve actual first choices over direct scoring, specified geometry and a repaired scorer using the original state. Finding no exact match in this search cannot establish priority.

The next sections separate that hypothesis into an implemented mechanism, evidence about its decisions and a proposed method for learning when another detail is necessary.

<!-- PAGE Implemented method  /  Overview -->

## 10. How placement changes the first grasp

ReviseWAM uses two views of the same boundary. At training time, a reader sees how the object actually arrived. Before pickup, a forecaster must estimate that reading separately for each possible command. A common seating scorer can therefore be used at two different times. This gives the system a way to check whether the error arose before or after the hold was observed.

![The three stages of learning and the decision made before pickup](figures/method.svg)

*Figure 2. Solid paths show executed observations or model computations. The dashed path supplies training targets. Each candidate retains its own forecast and score until selection. The motor routines receive the winning command. Sources S2–S6.*

### What “revision” changes in the actual model

The original transport model remains intact during the repair. Training adds a parallel path that sees the original pickup images and the base model’s predicted lift state. This is important for interpretation. The adapter can extract visual information that the frozen transport state discarded. It can also learn to bypass some base features. Improvement alone does not establish that the old latent dynamics were indispensable.

The rack implementation uses **1,495,071 parameters** across five modules in the primary model. This count includes the training-time reader and auxiliary heads, and excludes separate controls. The pre-pickup decision does not run the reader on the future. No pretrained visual foundation model is loaded by this path.

<!-- PAGE Implemented method  /  Data -->

## 10.1 Two datasets, one observable handoff

**Pool A** records pickup and transport without the receiving rack. The tab may move relative to the jaws during a light-close slide. **Pool B** records placement practice on Fixture A. A preparation routine physically picks and transports the tab into a selected hold before PLACE. The downstream learner receives the handoff and destination observations. Calling this “pickup-free” refers to the learner’s inputs, not the simulator’s actions.

| Training source | Records | Seated / missed | Role in a v3 batch |
|---|---:|---:|---:|
| Original Fixture A | 96 | 32 / 64 | 6 draws |
| Known 24/35 mm guide settings | 64 | 32 / 32 | 3 draws |
| Extreme prepared holds | 32 | 0 / 32 | 3 draws |
| Deeper prepared grasps | 32 | 17 / 15 | 4 draws |
| **Total downstream training** | **224** | **81 / 143** | **16 draws** |

*Table 8. Counts from the published split IDs joined to the blind labels. Sampling is stratified with replacement. Development comprises 48 original, 32 nominal four-hold and 16 deep examples. Source S2.*

Pool A contains ten sessions. Eight supply 144 training examples and two supply 36 development examples. Its 180 records include the three grasp commands, two destinations and free, near-stop and far-stop conditions. Lift and arrival flags come from encoders. There is no rack-seating label on an old pickup. The original Pool B split uses four training sessions and two development sessions.

### Sensor contract

Images are 1280 × 960 before cropping. RGB crops are area-resized to 128 × 128, arranged channel-first and scaled to [0, 1]. The pickup crop spans pixels (260,260) to (620,620). The start wrist crop uses fractional bounds (0.15,0.30) to (0.85,0.90). The later hand crop uses (0.30,0.32) to (0.70,0.56) to keep the rack out of view.

A calibrated perspective transform around the commanded goal extracts a 384 × 256 nest image over a 160 × 104 mm patch at height 8.5 mm, then resizes it. This uses known camera geometry. Numeric stop gaps, guide settings, hand offsets, depth estimates, trial IDs and terminal verdicts are excluded from the primary decision tensors.

<!-- PAGE Implemented method  /  Transport -->

## 10.2 The frozen two-step transport model

Let $x$ denote pickup workspace and wrist RGB, nine joint readings and a three-coordinate tip position from forward kinematics. Let $u$ be the grasp offset divided by 32 mm and $g$ the commanded destination $(x_g,y_g,\theta_g)$. The base encoder and transitions produce 64-dimensional states.

$$z_0=E_0(x),\quad \hat z_L=F_G(z_0,u),\quad \hat z_A=F_C(\hat z_L,g).$$

Here $L$ marks lift and $A$ marks arrival. Each transition is a two-hidden-layer network of width 128 with layer normalization, SiLU and 0.05 dropout. SimNorm applies softmax to each group of eight coordinates, following the normalization used in TD-MPC2 [36]. This path predicts at skill boundaries. It does not run the earlier cube experiment’s TD-MPC2 planner.

### The visual stem

Four stride-two 3 × 3 convolutions produce 32, 64, 96 and 128 channels. A CoordConv-style branch [37] appends normalized coordinates, projects to 24 maps and pools to a 4 × 4 grid. Another branch obtains 24 pairs of spatial soft-argmax coordinates. The combined 432 values feed a linear projection, layer normalization and SiLU. Each base image stem outputs 48 features.

### Objective and a checkpoint finding

Let $D$ be mean squared error, $B$ binary cross-entropy on logits, $t$ the arrival tip, $w$ the finger gap and $y_L,y_A$ the encoder flags. $z_L,z_A$ encode recorded lift and arrival observations. The operator $\mathrm{sg}$ stops the gradient.

$$\mathcal L_0=D(\hat z_L,\mathrm{sg}(z_L))+D(\hat z_A,\mathrm{sg}(z_A))+B_L+B_A+10D(\hat t,t)+10D(\hat w,w).$$

The two classification terms use the respective flags. AdamW runs for 35 epochs at 0.001. Checkpoint selection minimizes the sum of both latent errors, 0.01 times mean tip error in mm and arrival Brier score.

**Verified constraint.** The separate lift and arrival fusion layers occur only on detached target paths in this stage. All six parameter tensors in each match same-seed initialization in all three base checkpoints. Shared image stems and both transitions changed. The target features can still change through those stems. A stronger base-state comparator should test trained fusion before attributing an advantage to the new target. Source S3 and the weight audit.

<!-- PAGE Implemented method  /  Placement -->

## 10.3 Learning a grip that matters to placement

The arrival reader $R$ receives one hand-focused wrist image $I_h$ and four consecutive finger readings $f$. Each tick supplies left position, right position and their sum. A 48-dimensional visual feature joins a 12-to-24 finger projection. A width-64 head produces a four-dimensional, layer-normalized continuous code $c$. The fixture encoder $V$ maps the requested nest image $I_n$ to 32 values $v$.

$$c=R(I_h,f),\qquad v=V(I_n),\qquad m=(W_c c+b_c)\odot(W_v v+b_v).$$

The two affine projections have width 32. Elementwise multiplication gives the interaction $m$. The scorer combines a 68-input multilayer network of width 96 with a direct compatibility term.

$$Q(c,v)=\mathrm{MLP}([c,v,m])+\frac{\sum_{j=1}^{32}m_j}{\sqrt{32}},\qquad p_S=\sigma(Q(c,v)).$$

The saved configuration disables the optional arrival-state input. Neither the requested grasp offset nor the nominal preparation depth enters $R$. The four axes carry no prescribed unit or fixed interpretation across seeds.

### The loss used in the v3 joint arm

Two augmented views yield $(c_1,v_1)$ and $(c_2,v_2)$. Let $H_i$ sum the two encodings’ mean positive standard-deviation shortfalls below 0.5. Let $C_1$ sum their squared off-diagonal covariance penalties, averaged over each matrix with its diagonal zeroed. Let $I$ be the sum of grip and fixture view-to-view MSE. The code adapts VICReg [38].

$$\mathcal L_B=B(Q(c_1,v_1),y_S)+0.25H_1+0.10C_1+0.75(I+0.5H_2).$$

$y_S$ is the blind visual seating label. The wrist augmentation changes brightness and translates by up to three pixels. The nest augmentation also changes channel gains and scale. The objective discourages constant codes while retaining outcome information. It does not force the code to encode motion relative to the jaws.

The original reader trains for 50 effective epochs (45 requested, with a floor of 300 steps over six batches per epoch). AdamW starts at 0.0015 with cosine decay. Its clipped negative-to-positive weight is 2. The joint v3 repair uses unweighted cross-entropy with stratified batches. This distinction affects how probability-like scores should be interpreted. Source S4.

<!-- PAGE Implemented method  /  Forecasting -->

## 10.4 Turning an old recording into a new target

An old tabletop recording reveals two facts the robot could not know when choosing the grasp. It shows the grip immediately after lift and again after transport. Once the placement reader is frozen, the training pipeline can compute both labels without replaying physics.

$$c_L^*=R(I_L,f_L),\qquad c_A^*=R(I_A,f_A).$$

$I_L,I_A$ are the corresponding hand crops. The lift record has one finger vector, tiled four times. Arrival uses four measured ticks. The early code is therefore an auxiliary application of an arrival-trained reader to another observation distribution. It is not an independently verified lift measurement.

### Candidate-specific transition

A pickup image stem of width 48, a wrist stem of width 32 and nine joints feed a 48-value hidden state $h_0$. The adapter $G$ takes a residual grasp step, predicts a lift code and uses the base model’s **predicted** lift state for its carry step.

$$h_L=h_0+G_G(h_0,z_0,u),\quad \hat c_L=P_L(h_L),\quad \hat c_A=G_C(h_L,\hat z_L,g).$$

An auxiliary carry head $G_O$ uses an observed lift code and lift state. Define $\tilde c_A=\mathrm{LN}(c_L^*+G_O(c_L^*,z_L,g))$, where LN is layer normalization. The regression distance combines mean squared error with a cosine penalty.

$$d(p,q)=\mathrm{MSE}(p,q)+0.5(1-\cos(p,q)).$$

$$\mathcal L_G=d(\hat c_A,c_A^*)+0.25d(\hat c_L,c_L^*)+0.50d(\tilde c_A,c_A^*).$$

Only $G$ trains here. The observed-lift path supplies training and diagnostic evidence. Deployment uses $\hat c_A$ from the pre-contact path. Source S5.

### Why the same archive has to be read again

Changing $R$ changes the coordinates of its targets. Feeding an old $G$ into a new $Q$ can silently mix incompatible representations. The saved v3 adapter binds its reader checkpoint and original model by hash. The frozen-reader arm instead preserves the compatible v2 pair. A meaningful comparison keeps these pairings intact.

<!-- PAGE Implemented method  /  One decision -->

## 10.5 A worked example from the archive

The two scenes below share the close pickup stop, reset block 0, the right destination and a +32 mm lip. The guides trade their inward and outward positions. The code evaluates each candidate separately. Its decision is the offset with the largest transport-weighted seating score.

$$S(u)=p_L(u)\,p_A(u)\,\sigma\!\left(Q(\hat c_A(u),V(I_n))\right),\qquad u^*=\arg\max_u S(u).$$

The three candidates correspond to −12, +12 and +32 mm. $p_L,p_A$ are the base lift and arrival outputs. The product is a ranking rule. The data do not establish a calibrated joint probability or conditional independence.

![Two actual nest crops with the inward guide on opposite ends](figures/nests.svg)

*Figure 3. OI has the positive end inward. IO has the negative end inward. The brass obstruction stays at the same longitudinal location. Sources S1 and S7.*

| Nest | Command | Transport | Seat score | Weighted score | Blind outcome |
|---|---:|---:|---:|---:|---|
| OI | −12 | 0.8904 | 0.0036 | 0.0032 | Missed |
| OI | **+12** | 0.8903 | 0.9967 | **0.8874** | Seated |
| OI | +32 | 0.8901 | 0.0117 | 0.0104 | Missed |
| IO | −12 | 0.8904 | 0.0158 | 0.0141 | Missed |
| IO | +12 | 0.8903 | 0.0675 | 0.0601 | Missed |
| IO | **+32** | 0.8901 | 0.9932 | **0.8841** | Seated |

*Table 9. Seed 0. Transport and seating columns use CPU replay. Weighted scores use the original decision files. Scene identifiers begin b9bb026e and e8d76e9b.*

For +12 mm, the forecast on OI is approximately (−1.282, −0.191, 1.368, 0.116). The corresponding IO forecast is nearly identical. The seating score changes by about 0.93. Section 12.1 tests whether the nest crop alone suffices to switch the decision.

<!-- PAGE Implemented method  /  Execution -->

## 10.6 Controller behavior and the terminal verdict

### The motor routines remain fixed at evaluation

At reset, calibrated workspace and wrist RGB locate the tab by color and triangulation. A steel-body contour locates the nest. The breakaway pickup approaches the commanded offset, lightly closes to a 10.7 mm per-finger target, moves 28 mm along the negative tab axis, clamps and lifts. A close stop at 0.8 mm can change the realized hold. A far stop is 40 mm away. Free pickup has no stop.

The motion routine estimates the longitudinal correction from the lifted tab’s visible edges, hand kinematics and assumed 90 mm length and 12 mm thickness. It searches candidate depths and uses the span error to select the correction. CARRY and PLACE use this estimate. This existing geometric feedback is a strong reason to compare against an explicit geometry forecast. It also limits any claim of geometry-free execution.

PLACE descends under joint feedback. It can release when tip height is at most 24 mm, lateral deflection at most 4.5 mm and jaw gap at least 16 mm. Otherwise it withdraws retaining the tab. These are controller conditions. They do not certify a flush placement.

![The recorded perched replay alongside the separately seated archive branch](figures/perch.png)

*Figure 4. Left, a later video replay remained raised at the post. Right, the original archived branch was visually seated. The replay lacks the precise final pose. Source S8.*

### The outcome is measured after withdrawal

After 45 control ticks at 30 Hz, the PhysX evaluator transforms the eight bottom vertices into world coordinates. It checks each clearance within ±1.5 mm and height spread at most 1.5 mm, footprint tolerance 0.5 mm, keyed orientation, linear speed at most 10 mm/s and angular speed at most 0.20 rad/s. The tip must be at least 90 mm up and the fingers at least 45 mm apart. A partial seat counts as failure.

The focused A audit found six seats in 18 fresh executions across commands. All six repetitions of the selected commands seated. Neither that success nor the simulator state can retrospectively certify the earlier filmed failure. Sources S6 and S8.

<!-- PAGE Recorded experiments  /  Adaptation -->

## 11. What the repairs actually changed

The history contains two informative stops and a change in the training distribution. Reading it as a single improvement curve would erase both the intervention and the changing evaluation cohorts.

### Initial transfer and guide redistribution

The original model obtained a placement-reader area under the ROC curve (AUROC) of 0.967–1.000 on the original development split. On separate, sealed first-grasp tests it seated 6, 7 and 9 of 16 B scenes and zero of six C scenes. Both use blind RGB. A later offline replay of v3 on these same small archives scored 10/16 on B and 5/6 on C for each seed. The latter choices were retrospective. Source S9.

The team moved the two guide ends independently. OI uses absolute magnitudes 35/24 mm and IO uses 24/35 mm on the negative and positive ends. At a +32 mm lip, the reversal occurred in three of four confirmation blocks. In development at 25/34 mm, the required physical reversal occurred in zero of four blocks. The geometry-disjoint run stopped before fitting. Its locked 27/32 mm result cannot be inferred.

### Return to a verified geometry

At 24/35 mm, freezing the base, reader and forecaster while updating V and Q restored the correct joint ordering for seven of eight locked blocks. All seven physically supported reversals were captured. The original and original-data-only controls each achieved zero of eight. Yet fresh first-pass choices seated 6, 6 and 10 of 12 scenes, while constant +12 seated eight. A model that reads a delivered hold well can still select a poor pickup. Source S7.

| Diagnostic stage | Specific evidence | Decision taken |
|---|---|---|
| Repair v1 | Eight smoke trials. Both +4 and +8 seated in both guide settings. | Stop. Neither intermediate hold yielded the required contrast. |
| Repair v2 | Added 32 extreme holds. All 24 selections seated per seed. Two seeds barely separated a failed alternative. | Investigate support for a lower-in-finger grasp. |
| Repair v3 | Added 32 deep training holds plus 16 deep development holds. | Refit the reader and scorer, then forecast the updated code from old pickups. |

*Table 10. These stages change practice coverage. They are not controller robustness trials. Sources S7 and S10.*

<!-- PAGE Recorded experiments  /  Adaptation -->

## 11.1 How v3 was fitted and selected

With a close pickup stop, the +32 mm command delivered a grip unlike the original prepared examples. At OI close, two v2 seeds gave missed +32 branches seating scores near one. Replacing the forecast by the observed grip left the small margins in place. That localized the issue to the observation and scoring path, while leaving its exact cause unresolved.

### Change one part of the practice distribution

The v3 smoke test crossed 16.5, 17.5 and 18.5 mm preparation heights with ±12 mm holds and both guide settings. All three heights qualified. The prescribed closest match to −11.5 mm mean RGB-estimated depth selected **17.5 mm**, with mean depth −11.11 mm. The 12 smoke trials were excluded from model splits. Preparation height and measured depth informed acquisition. Neither is a neural input.

The joint arm starts from the original bundle and trains R, V and Q. Its control starts from the v2 reader and head, freezes that reader and updates V and Q. Both use the same draws and 600 AdamW steps at 0.0003 with weight decay 0.0001. Evaluate every 50 updates, including step zero. Rank by total passing nominal and deep blocks, then mean Brier across old, nominal and deep data, then earlier step.

| Seed | Selected step | Nominal / deep blocks | Old Brier | Arrival cosine | Arrival MSE |
|---|---:|---:|---:|---:|---:|
| 0 | 600 | 4/4 · 3/4 | 0.00028 | 0.99859 | 0.00365 |
| 1 | 600 | 4/4 · 3/4 | 0.00884 | 0.99848 | 0.00346 |
| 2 | 550 | 4/4 · 3/4 | 0.00369 | 0.99799 | 0.00453 |

*Table 11. The first four columns concern the placement stage. The final two measure forecasting against R on the 36 held-out tabletop records. Source S10.*

For the joint arm, a fresh G trains for 45 epochs with batch size 16, AdamW at 0.001 and weight decay 0.0001. It selects minimum development arrival MSE. Base and reader tensor hashes remain fixed. The old 144 training records suffice for this fit. High cosine similarity is internal agreement with the learned teacher. It is neither a measurement in millimeters nor an end-to-end success rate.

<!-- PAGE Recorded experiments  /  Transfer -->

## 11.2 Three fresh cohorts, three different claims

The study recorded one start for scoring, sealed the choices, and executed each candidate from a corresponding reset. Seeds and methods share physical outcomes. Each count below is the number of scenes where the selected command seated. The ceiling is the number with any seated command.

![Seated first choices versus a fixed positive offset and the executed ceiling](figures/panels.svg)

*Figure 5. A uses blind RGB, B and C use terminal PhysX. The shared ceiling is specific to three executed alternatives. It is not an estimate of the best physically possible controller. Sources S7, S9 and S11.*

| Policy or comparator | A · 24 scenes | B · 32 scenes | C · 18 scenes |
|---|---:|---:|---:|
| Original revision | 8 / 8 / 8 | 12 / 16 / 20 | 1 / 1 / 1 |
| Direct RGB, original teacher | — | 10 / 10 / 10 | 1 / 1 / 1 |
| Joint fine-tune, original data | — | 20 / 19 / 20 | 1 / 3 / 14 |
| v2 | 24 / 24 / 24 | 24 / 24 / 24 | 8 / 3 / 14 |
| **v3** | **24 / 24 / 24** | **24 / 24 / 24** | **14 / 14 / 14** |
| Gap-aware image rule | — | 24 | 1 |

*Table 12. Triples are seeds 0, 1 and 2. A dash means the fresh cohort lacks that published comparison.*

**A** has four reset blocks crossed with six conditions. All three v3 seeds clear the prescribed selection and margin checks. **B** has four blocks crossed with eight cells. The frozen model passes the transfer criteria. The calibrated RGB rule chooses the same command on all 32 starts. **C** has six blocks crossed with three pickup conditions. Its prespecified error failed to recur. The team stopped before adaptation.

<!-- PAGE Recorded experiments  /  Interpretation -->

## 11.3 What transfer does and does not identify

### On A, v3 improves the scores of alternatives

On the same 24 A starts, v2 and v3 each made 24 successful choices per seed. The primary difference was separation. For a selected command, the study subtracts the highest weighted score of a missed branch. At OI close, the median margins changed from **0.005 / 0.866 / 0.014** to **0.878 / 0.870 / 0.683**. The threshold was 0.25. The frozen-reader control achieved 0.155 / 0.876 / 0.844. The test also required at least 20 seats, at least three per cell, wins over fixed +12 and the earlier V/Q repair, and sufficient pooled IO free/far margin.

### On B, a simple rule is a serious competitor

B changes the rack footprint from 132 × 69 to 142 × 78 mm and moves the symmetric guide centers to ±38 mm. It preserves a 94 × 28 mm receiving opening. The rule identifies a preferred offset from the brass lip in the nest image. It estimates the visible gap to the pickup stop, approximates slip by clipping 27 minus the gap to [0,24] mm, and selects the nearest compensating command. It requires calibrated camera and color assumptions.

The frozen evaluation required at least 85% of the executed ceiling, superiority over named original controls and constants, at least a tie with joint fine-tuning, and specified Brier thresholds. The gap rule was reported separately. Matching it satisfies the recorded milestone but provides no selection advantage over that rule. Only free pickup was used on the left side. Source S11.

### On C, the planned error disappears

C shares the −24/+35 mm guide arrangement with A’s IO condition. Its near lip has a different width and center, and the finish changes. An earlier small archive included a close-stop case where +12 seated and the chosen +32 missed. The protocol required this pattern in at least two blocks for at least two seeds.

In fresh confirmation, +12 missed in every close-stop block. Only +32 seated, in blocks 1 and 4. Four blocks had no successful alternative. No seed qualified. The remaining training, development and locked C partitions stayed reserved. This is evidence for frozen performance on the tested composition. There is no measured C repair or retention result.

<!-- PAGE New offline analysis  /  Frozen control -->

## 12. What if the earlier grip forecast stays fixed?

The most informative comparison available without fitting another model uses the archived **vq-v3-frozen-r** checkpoint. It updates the fixture encoder and seating head against the expanded practice set, keeps the v2 reader and continues using the v2 forecaster. This arm was sealed on A. The following B and C results are a new retrospective application of that same checkpoint.

| Fresh cohort | Control seats by seed | v3 seats by seed | Identical choices |
|---|---:|---:|---:|
| A · sealed control | 24 / 24 / 24 | 24 / 24 / 24 | 72 of 72 |
| B · retrospective control | 24 / 24 / 24 | 24 / 24 / 24 | 96 of 96 |
| C · retrospective control | 14 / 14 / 13 | 14 / 14 / 14 | 52 of 54 |

*Table 13. Each agreement compares the same seed and scene. The 222 comparisons are repeated model readings on 74 starts. Source D1.*

The two disagreements are both seed 2, far pickup on C. On reset 1, −12 and +12 both seated. On reset 2, v3 chose the successful +12 while the control chose −12 and missed. The other seeds had no such difference. The full model changed the outcome on **one** model–scene comparison. This is too small and dependent a contrast to claim a general advantage.

### What the control can tell us

The result narrows the claim to the **incremental v2-to-v3 update**. The control already has a learned placement-relevant reader and an earlier distilled grip forecast. It cannot test whether learning any such forecast was necessary in the first place. Also, the two arms differ in initialization, augmentation loss and which parameters train. Equal data alone do not isolate a single gradient path.

Brier scores supply a second check. On C, the control’s weighted Brier scores are 0.063 / 0.083 / 0.222, compared with 0.077 / 0.087 / 0.078 for v3. v3 is more consistent across the three seeds. The control scores better on two of them. Selecting only one summary would obscure that distinction.

**Priority for the next comparison.** Replace the old teacher in the direct baseline with the v3 teacher and match data, training budget and candidate bank. Section 19 specifies the contrast.

<!-- PAGE New offline analysis  /  Input substitution -->

## 12.1 Does the destination actually change the choice?

The archived A panel permits a controlled change to one input at inference. For a given reset and pickup condition, keep the entire vector of three predicted grips and transport weights fixed. First score the original nest. Then substitute the opposite guide layout from the same reset. As a control, substitute the same layout from the next reset in cyclic order.

![Choice changes after the opposite and same-layout nest substitutions](figures/swaps.svg)

*Figure 6. Each seed supplies 24 directed queries over 12 matched pairs. Both directions of the same pair share evidence. The substitute does not trigger a new execution. Source D2.*

| Model | Switched with opposite guides | Switched with same guides | Choice seated in paired opposite scene |
|---|---:|---:|---:|
| Original | 0/24 | 0/24 | 8/24 |
| v2 | 24/24 | 0/24 | 24/24 |
| Frozen-reader v3 | 24/24 | 0/24 | 24/24 |
| v3 | 24/24 | 0/24 | 24/24 |

*Table 14. Each entry holds separately for all three seeds. Seated agreement uses the already executed alternative on the paired scene.*

For v3, carrying the original command over to the opposite layout without switching agrees with a seated branch on only 2/24 directed queries per seed. This makes the input substitution more informative than simply observing that logits moved. It also shows that the effect appeared before v3.

**Inference boundary.** This identifies use of the crop at the scorer interface. It leaves open whether the network encodes clearance, memorizes two visual templates or exploits another correlated detail. The same-layout substitution tests one source of variation. It does not independently manipulate finish, viewpoint, texture and collision geometry.

<!-- PAGE New offline analysis  /  Failure -->

## 12.2 The clearest remaining prediction error

The B and C panels have 12 starts on which no tested grasp seated. On those starts the policy had no opportunity to improve first-pass selection within its fixed bank. It still had an opportunity to predict low feasibility. The chosen grasp often received almost the same score as a successful one.

![Selected seating scores on successful and unsuccessful B and C scenes by seed](figures/confidence.svg)

*Figure 7. Each point is a selected command’s seating score before multiplying by transport. Dots are horizontally located by score and offset vertically to reveal repeats. All three checkpoints read the same physical starts. Source D1.*

| Selected scores on all-failed starts | Fixture B · 8 starts | Fixture C · 4 starts |
|---|---:|---:|
| Seating output across seeds | 0.980–0.997 | 0.836–0.983 |
| Full product across seeds | 0.862–0.889 | 0.735–0.871 |

On B, six selected failures on the left had insufficient gripper clearance under the terminal rule. The two selected failures at right/far/close and the four C failures had open jaws but failed footprint and flushness checks. The endpoint flags do not reveal the exact sequence of contacts. All 150 B/C branches passed their lift and arrival checks.

Replacing G’s forecast with R’s actual observed grip yields 22 / 24 / 22 seats on B and 14 / 14 / 14 on C. Substitution can hurt because the observed and predicted code distributions differ. An observed code is a diagnostic, not an oracle for seating.

**Interpretation.** The system ranks well on the tested alternatives, yet high scores on failures undermine a claim of reliable absolute feasibility. The twelve starts motivate a separate test of confidence. They cannot serve as proof that a different grasp was available.

<!-- PAGE Proposed adaptation  /  1 of 5 -->

## 13. When a continuous hold needs more than one prediction

**Earlier proposal.** Quantize contact modes using controller reachability, then let a continuous residual controller remove local error. The ideas of discrete reachability in VQ-WM [31], finite scalar quantization [39] and gradient transport through a quantizer [40] solve different problems. There is no learned codebook in the current model and no measured residual controller recovery radius. A mean tracking error would not establish such a radius.

### A version that addresses a real ambiguity

A point forecast of the arrival code can be misleading if a commanded pickup sometimes slides past the desired position and sometimes sticks. With a nonlinear seating head, the score of the mean code need not equal the mean score. First verify multiple outcomes for nearly identical starting observations and commands. Ordinary reset variation alone cannot separate missing inputs from irreducible variation.

Keep the reader frozen. If repeat data support distinct modes, let G emit $K$ possible codes $\mu_k$ and mixture weights $\pi_k$ summing to one. For each candidate use

$$\hat p_S(x,u,g,n)=\sum_{k=1}^{K}\pi_k(x,u,g)\,\sigma(Q(\mu_k(x,u,g),V(n))).$$

Here $n$ is the nest crop. Start with one and two components. Train by likelihood on old observed codes, using a fixed variance floor and development selection. With only 144 training records, a two-component predictor can fit noise. Compare with an equally sized deterministic adapter and a single-distribution predictor. Count support by independent session and inspect whether modes recur.

### What would justify discreteness?

Only pursue a discrete transition graph if the task expands to actions such as regrasp or alternate entry, and the same local controller can actually reach each proposed mode. Measure directed reach probability, time and failure rate across boundary perturbations. A mode boundary is justified when visually nearby states require different feasible continuations, and that difference persists on held-out starts.

**Decision.** Defer quantization. Retain the expected-seating calculation as a conditional extension if measured repeat variability defeats the point forecast. Report negative log likelihood, seated choices and calibration under the same three commands before adding a new action.

<!-- PAGE Proposed adaptation  /  2 of 5 -->

## 14. Learn when relative geometry matters

**Earlier proposal.** Add object-addressable slots, an inverse-dynamics auxiliary task and asymmetric gradient routing. OA-WAM [41] makes the representation addressable, while Causal-JEPA [42] uses object-level masking. ReWAM [32] emphasizes which losses should shape the representation. ReviseWAM already separates the hand image from the nest crop, and its placement gradients do not enter the original transport dynamics during v3 repair.

### Start with the cheaper explanation

A matched scorer may already know enough about the hand. Leave R and G unchanged. Compare the present V/Q to a fixture encoder with separate local descriptors for each end of the opening and a global context token. Derive descriptors from image coordinates in the existing calibrated nest crop. Never pass authored guide coordinates, fixture names or a true collision envelope into the network.

Let $c_i$ be a recorded hold code, $n_j$ a nest observation and $y_{ij}$ the outcome of a comparable executed placement. On two physically supported alternatives with different labels, define $\delta_j=Q(c_1,V(n_j))-Q(c_2,V(n_j))$. A directional loss is

$$\mathcal L_{\rm pair}=\mathrm{softplus}\!\left(-\mathrm{sign}(y_{1j}-y_{2j})\,\delta_j\right).$$

Use binary supervision on every readable execution. Add the directional term only where both labels exist and differ. For matched nuisance changes that preserve feasibility, penalize changes in the paired margin. Equal observed outcomes alone do not imply exact equality of underlying success probabilities.

### Test for shortcuts before extending the reader

Cross an actual guide change with a color or illumination change that leaves geometry fixed. Verify the image displacement and physical effect separately. Require correct preference changes under the former and stable choices under the latter. Add a control in which a similarly visible guide moves outside the relevant clearance region. A single global sensitivity number cannot distinguish the two.

**Decision.** First test this as a scorer-only alternative. If it explains the reversal and transfers, report fixture adaptation. An inverse model that merely decodes which commanded offset was used is weak evidence for a missing physical distinction.

<!-- PAGE Proposed adaptation  /  3 of 5 -->

## 15. Estimate when no offered grasp is likely to work

**Earlier proposal.** Combine execution-verified failure pairs, a contact-to-settling predictor and conformal rejection. The recorded failures motivate a narrower first test. Ask whether an observation available before pickup can distinguish a promising action from a familiar-looking action whose continuation often fails.

### Separate the three kinds of label

**Placement labels** supervise the binary seating head. **Evaluation diagnostics** such as gripper clearance and bottom spread can classify mistakes after execution. **Decision inputs** remain the camera readings, robot readings and public commands. A learned head trained on PhysX failure factors would introduce privileged supervision. Keep such a variant separate from an RGB-supervised primary model.

Construct fresh training groups from matched resets. Vary preparation depth or guide position one factor at a time. Include both flips and same-outcome pairs and repeat the original condition. If the intervention starts before grasping, describe these as matched resets. Reserve “shared prefix” for rollouts actually forked from the same saved state. Balance failed and successful comparisons by acquisition cost as well as count.

### A prediction that can be checked

For start $i$, define $b_i=\max_u y_{iu}$, where $y_{iu}$ is the binary outcome of the executed branch. The all-failed label is $1-b_i$. A candidate-set predictor for $b_i$ needs complete comparable groups. Isolated prepared placement labels cannot supply this target, and using B/C test verdicts to fit it would consume the test.

First assess a fixed confidence rule using $\max_u S_i(u)$ and forecast disagreement on new grouped development data. Only then consider a learned set head. Report retention of valid choices, missed all-failed sets, reliability by fixture and risk at fixed coverage. Keep forced-choice task success as the primary outcome. Abstention is neither a seat nor a free retry.

**Decision.** Prioritize matched failure contrasts and a reliability diagnostic. A richer settling estimator requires new pre-release time series if the proposed signals are absent. The archived endpoint alone cannot identify transient bounce or force decay. Calibration on source fixtures must be retested after a geometry shift.

<!-- PAGE Proposed adaptation  /  4 of 5 -->

## 16. Attribute the error before changing the model

**Earlier proposal.** Route live surprise between sensors, grasp and a world-model fault, then apply low-rank continual updates. GTP-FA and ReTrace already diagnose cross-stage errors [18, 19]. Work on continual world-action models [43, 44] further distinguishes retained information from the ability to access it. In ReviseWAM the first useful diagnostic is possible offline because each candidate has an execution record.

### A sequence of contrasts

| Observation on reserved development trials | Candidate explanation | First controlled test |
|---|---|---|
| Repeated outcomes disagree under the same action | Unmeasured initial state or execution variability | Repeat and check synchronization, start matching and controller version. |
| No candidate ever seats in the tested set | Bank or continuation limits | Preserve as a failure. Check physical support before optimizing ranking. |
| Observed R fixes a predicted miss | G or its pre-contact inputs | Refit G against unchanged R. Compare with a stronger forecast of the same code. |
| Both paths fail, but a new V/Q with old R works | Fixture interpretation or scorer mismatch | Retain R and G and check transfer and old performance. |
| Richer hand evidence helps on fresh matched placements | Omitted hand information is plausible | Test whether the old archive supports that measurement and its advance prediction. |

*Table 15. Each observation suggests the next test. None uniquely identifies a cause by itself.*

For each branch, preserve predicted and observed scores, actual outcome, sensor quality and the signed alternative margin. Never treat a rescue as a supervised ground-truth attribution. Substitution changes a model input and can also change the distribution on which the scorer operates.

### Revision without silently losing earlier behavior

Keep the last accepted checkpoint. Fit a proposed increment on a training partition and compare on a separate development partition. If R changes, re-read the same archive and refit G. Recheck old seated starts, old misses, forecast errors and controller identity. A weight-space direction with small singular values need not be harmless on previously seen inputs. Test functional retention directly.

**Decision.** Start with offline, reversible model selection. Updating on a new fixture changes the claim from frozen transfer to adaptation. A closed-loop recovery controller would need separate sensing, actions and evidence.

<!-- PAGE Proposed adaptation  /  5 of 5 -->

## 17. Put forecast accuracy where choices change

**Earlier proposal.** Weight latent errors by their importance to a value estimate and disable visual imagination during precision control. VaGraM [22] motivates nonuniform accuracy. Utility-WAM [35] motivates checking whether an imagined future changes an action. The present policy already scores once before pickup and generates no video. The useful adaptation concerns the training target.

### Compare two ways to preserve the decision

For an old pickup $i$, the frozen reader supplies $c_i^*$. Let $q_j(c)=Q(c,V(n_j))$ for a training nest $n_j$. Select nests only from the placement training partition and reject or downweight pairings outside preparation support. The old record supplies no observed seat for that cross.

A local sensitivity variant estimates $w_{ik}$ for code coordinate $k$. Average the squared derivative of $q_j$ at $c_i^*$ across eligible nests, add a positive floor, normalize to unit mean and clip extremes. Multiply the squared coordinate error by this frozen weight. Evaluate whether high weights follow real executed reversals. Logits have different scales across fits, and a poor scorer can amplify its own errors.

A simpler alternative preserves the **change in score across destinations**. For two training nests $j,l$, set $\Delta_{jl}(c)=q_j(c)-q_l(c)$ and train

$$\mathcal L_{\rm contrast}=\mathbb E_{i,j,l}\!\left[\rho\!\left(\Delta_{jl}(\hat c_i)-\mathrm{sg}(\Delta_{jl}(c_i^*))\right)\right].$$

$\rho$ denotes a robust scalar loss such as Huber. Add this term to the archived grip objective, with the teacher frozen. A common shift in both fixture scores cancels. This makes it useful for preserving preference effects and insufficient for absolute feasibility. Keep the pointwise loss and measure reliability separately.

### Competing explanation

A direct student can receive exactly the same two teacher scores without ever forecasting a reusable hold. Give it both pointwise and contrast losses. If its fresh decisions tie the structured model and it adapts at equal cost, a separate grip forecast has yet to earn its complexity. If the structured model adapts to a new scorer with fewer placements or fewer old-task losses, that is the substantive result worth reporting.

<!-- PAGE New research proposal  /  Principle -->

## 18. Let the robot decide what needs revision

**Proposed contribution.** Give the robot several ways to explain a changed outcome. It can leave its model alone, learn a new fixture constraint, correct a forecast it already makes, or introduce one new measurement of the delivered state. It must justify the most expensive change by showing what the cheaper explanations fail to predict. This design is a proposal developed here. The archived experiments have not run it.

![Sequence of decisions for testing and retaining a new target](figures/revision.svg)

*Figure 8. Proposed selection procedure. A negative result can preserve the old forecast. Each test uses a different evidence source to avoid rewarding an explanation for fitting its own labels.*

### The key quantity is a difference that matters conditionally

Consider two holds $h_1,h_2$ that the old reader treats as similar. A new measurement is useful when, for at least one feasible continuation, the difference between them changes the expected outcome. The strongest version is a crossover. Define $P_{ij}$ as the probability of seating after preparing hold $i$ at nest $j$ under the same controller. Then

$$D=(P_{11}-P_{21})-(P_{12}-P_{22}).$$

A large $D$ indicates an interaction. A strict reversal additionally requires opposite signs for the two within-nest differences. Estimate each probability from repeated executions and report the underlying counts. Do not assume that a commanded hold is the realized hold. Match or stratify the observed handoff and retain a record of failed preparations.

This definition avoids treating every visible change as a discovery. A new feature can be useful only on some constraints. A valid method must also recognize scenes where carrying the old forecast forward unchanged is the best decision.

<!-- PAGE New research proposal  /  Target creation -->

## 18.1 Find a measurement that explains residual errors

### Separate a missing distinction from a weak decoder

Start with the existing hold $c_0(h)$, the nest image $n$ and a flexible repaired scorer $q_0$. Fit on grouped training placements. Predict held-out groups in turn, keeping every view, repeat and label from one preparation block in the same fold. Define a residual $e=y-\sigma(q_0(c_0,n))$. Persistent residuals under the same observable conditions warrant investigation. A single failure does not.

### A concrete candidate family that fits the archive

Use only modalities present in both data pools for the reader. Begin with the arrival hand crop, finger history and their combination. For a visual candidate, use one shared small feature map and a learned spatial weight over cells anchored to the two fingers. For a temporal candidate, compare opening, change and short-window variation across the four finger ticks. Offer zero, one and two extra coordinates. Include a generic same-size feature as a control.

The current data cannot support an unconstrained search across arbitrary handoff times. Pool A stores a lift wrist image, but the published Pool B examples do not expose an equivalent lift stream to this learner. Searching over lift-to-arrival optical flow would require a separately documented recording change. The initial claim should be **selection within available handoff evidence**.

### Fit a residual interaction

For candidate $m$, let $r_m(h)$ extract the proposed detail independently of the nest. A small function $a_m(v)$ maps fixture features to the same dimension. With the old scorer frozen, fit

$$q_m(h,n)=q_0(c_0(h),n)+a_m(V(n))^\top r_m(h).$$

Train on observed binary labels plus the supported pair loss in §14. Penalize unstable readings under benign view changes. Standardize features with training statistics only. Evaluate out-of-fold improvement over a same-capacity extension that sees $c_0$ and the nest alone. A flexible old-state model may learn the correction without a new reader.

**Interpretation.** The interaction can isolate a decision-relevant latent. It does not identify its physical units. Test an independently measured variable and a rival explanation before calling a coordinate insertion depth, tilt or slip.

<!-- PAGE New research proposal  /  Choosing practice -->

## 18.2 Spend new placements on disagreement

The existing v3 repair deliberately broadened coverage after a human diagnosis. To automate that choice, let several fitted explanations predict *observable contrasts* for a small menu of executable preparation experiments. A proposed test is informative if the explanations disagree by more than ordinary repeat variation.

### Define the menu before seeing outcomes

Each option $a$ specifies a small group of executions, with one controlled difference and a matched repeat. Examples are changing preparation height at a fixed commanded offset, redistributing guides with a fixed lip, or changing appearance without moving the collision surfaces. Use public setup commands to design the interventions. Keep their identifiers and values out of the neural inputs.

A predicted contrast must be computable **before** buying the test. The candidate reader would need an arrival that has yet to occur. Use a training-only library of previously observed comparable holds and nest images to estimate the expected response of each explanation. If a proposed preparation lacks support, either spend a separately counted qualification trial or mark it unknown. Do not consult its future hand image.

$$A(a)=\frac{\operatorname{Var}_{m}\,[\widehat{\Delta}_m(a)]}{(\hat\sigma^2_{\rm repeat}(a)+\epsilon)\,\mathrm{cost}(a)}.$$

$\widehat{\Delta}_m$ is the predicted difference in seating rate under explanation $m$. The numerator measures disagreement. The denominator penalizes irreproducibility and required executions. Estimate repeat noise on training blocks, with a positive floor $\epsilon$ set before testing. This is a proposed acquisition heuristic, not an information-gain guarantee.

### A fair test of the acquisition rule

Use the same starting archive and allowed interventions for a random, coverage-balanced scheduler. Each attempted execution consumes budget, including failed preparations. Reserve an equal share for repeats and nuisance controls in both arms. Store the pre-execution prediction made by each explanation. Compare improvement at matched costs and report actual collection time.

When the models agree everywhere, stop active selection or collect coverage under the declared fallback. When the intervention moves several realized grip properties together, retain the ambiguity. A successful change in guide geometry alone does not establish which hand property the reader learned.

<!-- PAGE New research proposal  /  Forecastability -->

## 18.3 Ask whether an old pickup could predict it

A detail can explain a failed placement after the fact and still be impossible to anticipate. A random slip after the last observable input is the simplest example. The distinction is central to choosing a better first grasp.

### Freeze, re-read and measure transfer

1. Select a small candidate family using grouped placement training and development only. Freeze the readers and record their hashes, sensor windows and normalization. Refit the selected reader on the designated training split before creating its final targets. Do not mix unaligned coordinates from separate folds.
2. For each eligible rack-free pickup, compute $r_m^*=r_m(h_A)$ from its archived arrival $h_A$. Train a small forecast $g_m(x,u,g)$ with a common architecture, optimizer, update count and seed schedule. The current G can provide the backbone. Do not fabricate a lift target if the proposed measurement is meaningful only at arrival.
3. Compare with training-mean, command-only and visual/kinematic predictors on reserved upstream sessions. Preserve reset groups. A useful result must predict within-command variation better than a command lookup, especially when the pickup stop changes the delivered hold.

### Quantify what is gained

One descriptive index is $F_m=1-\mathrm{MSE}(g_m,r_m^*)/\mathrm{MSE}(b_m,r_m^*)$, where $b_m$ is the strongest simple forecast selected on development data. If the denominator is negligible, the comparison is uninformative. Evaluate the error in seating-score differences as well. A low-variance feature may still matter close to a mechanical boundary.

The proposed full decision combines the old predicted code with the new term.

$$S_m(u)=p_Lp_A\,\sigma\!\left(q_0(\hat c_0,V(n))+a_m(V(n))^\top g_m(x,u,g)\right).$$

Here $q_0$ is written with its encoded nest input. The new term can be set to zero without rerunning the motor policy. That provides a paired removal test, provided the old scorer and score scales are frozen.

**Failure route.** If the detail is visible only after pickup, preserve it for execution monitoring or regrasp research. It cannot substantiate a first-grasp benefit. If relevant states are absent from Pool A, report a coverage failure and count any recollection separately.

<!-- PAGE New research proposal  /  Worked design -->

## 18.4 A complete example of a discovery test

The following is a **hypothetical design** for fresh simulator development. It is motivated by the v2 depth mismatch. None of its predicted patterns is a measured result.

Two prepared grips show a similar projected tab edge. A reader relying on that edge alone may confuse a shallower longitudinal hold with a deeper one. The other possibility is simpler. The existing reader distinguishes the holds, but the scorer has seen too few examples of a particular guide position. Both explanations can fit the first miss.

| Proposed intervention | If only the scorer needs repair | If the reader lacks a hand detail |
|---|---|---|
| Keep the existing grip code and refit the nest interaction | Correct order returns across held-out preparations | The same subset remains confused. |
| Cross two preparation heights with two offset commands | Old coordinates distinguish the relevant cases | Distinct outcomes remain within matched old-code neighborhoods. |
| Hold appearance fixed and reverse the obstructing guide | The fixture model should switch the ordering | A new hand feature may be needed to switch correctly. |
| Change color while retaining the collision surfaces | Predictions should remain stable | A physically useful measurement should also remain stable. |

*Table 16. These are rival predictions. Qualify the physical contrast from executed trials before using any row to support a learning claim.*

### What the robot would actually choose

Fit a fixture-only update, a richer decoder over the old code and a one-coordinate hand residual. If the decoder succeeds, keep the old reader. If the new coordinate helps only on familiar images, reject it. If it transfers across prepared holds and can be forecast on old sessions, lock the candidate before testing fresh upstream choices.

To name a recovered feature, independently vary commanded depth and longitudinal offset, measure realized motion from an independent calibrated view or evaluator-only simulator state, and test the reader’s response while the alternative is controlled. Assigning labels from simulator pose to fit the primary reader would change the supervision claim.

**A meaningful negative control.** Include one fixture change that merely alters the preferred end while preserving hold observability. The discovery method should keep the old forecast in that case. A system that always expands its representation has not learned when revision is necessary.

<!-- PAGE New research proposal  /  The direct baseline -->

## 18.5 Why a direct student might win

There is a principled reason to take direct score distillation seriously. Suppose $X$ collects the pre-contact features, command and carry goal, $H$ is the realized handoff and $n$ the nest. Let $T(H,n)$ be a fixed teacher’s seating score and $s(X,n)$ a sufficiently expressive direct predictor. For a soft target $t=T(H,n)$ its binary cross-entropy is

$\ell(s,t)=-t\log s-(1-t)\log(1-s).$

Taking the expectation conditional on $X,n$ and differentiating with respect to $s$ gives $(s-\mathbb E[t\mid X,n])/(s(1-s))$. At the population optimum inside the unit interval,

$s^*(X,n)=\mathbb E[T(H,n)\mid X,n].$

A direct student can therefore estimate the teacher’s expected decision score on the training distribution without naming a hold. A point-code student learns an approximation to a typical code. Even if it recovered the exact conditional mean of that code, applying a nonlinear scorer afterward could give a different result. The cosine component of the implemented regression objective further changes the optimum.

### Where the structured forecast could earn an advantage

**Reuse across restrictions.** If the distribution of delivered holds stays stable but the fixture changes how it evaluates them, the old forecaster can remain valid. A new seating head can be fitted from held-start placements. A direct comparator must be allowed to regenerate its soft labels on the same archive and refit. Measure placement trials, old-record passes and controller executions separately.

**Finite coverage.** With few examples per destination, sharing a hand representation might reduce estimation error. Alternatively, code regression may spend capacity on irrelevant details. Use matched learning curves at several fixed training budgets. Such curves must count unique physical observations separately from synthetic crossings.

### The assumption behind both approaches

Pairing a rack-free handoff with a fixture image presumes that the old hold remains plausible under that destination and that its conditional seating relation transfers. If a new approach path changes the delivered hold before the boundary, the cross can be invalid. Test this with reserved real arrivals, inspect support by condition, and flag unsupported combinations. Neither derivation makes an unobserved placement label into physical ground truth.

<!-- PAGE Proposed evaluation  /  First experiment -->

## 19. The smallest decisive comparison

**Start with the existing teacher and archive.** The raw question is whether a structured grip forecast improves first-pass decisions over learning the same teacher’s final answer. The published direct baseline is a useful template, but it was trained with the original teacher and 96 placement examples. Reusing it as the sole comparator for the 224-example repair leaves a data and teacher mismatch.

### Create identical supervision for the two students

For each original training pickup $i$ and eligible training nest $j$, compute the soft label $t_{ij}=\sigma(Q(R(h_i),V(n_j)))$ with the same frozen v3 teacher. Select training pairs and support rules before fitting. The complete 144 × 224 Cartesian grid gives at most 32,256 combinations, many sharing a nest or hold. These are model-generated labels with only 144 upstream and 224 downstream training records.

| Arm | Student target and information | Question answered |
|---|---|---|
| Structured forecast | Predict R’s code from the pickup and command. Use the frozen scorer with the nest. | Does preserving a transferable intermediate representation help? |
| Direct utility | Predict $t_{ij}$ from the same start, command, destination and nest. Use soft binary cross-entropy. | Can the student learn the final answer directly? |
| Frozen-reader repair | Keep the prior R/G and update only V/Q on identical practice. | Is a new hand target needed for this change? |
| Named geometry | Forecast camera-derived offset and depth. Fit a scorer to those measured quantities and a nest. | Does a predefined small state suffice? |

*Table 17. The first two arms form the primary matched comparison. The final two answer separate mechanism questions. The analytic RGB rule and fixed offsets remain reference decisions.*

The original direct path ranks its seating output alone. Use identical transport factors for both new students and report seat-only rankings for both. Match the number of optimization steps, target draws, tuning opportunities and model capacity as closely as practical. Publish both trainable and total parameters, teacher calls, wall time and memory. A second comparison can match real compute if fixed step counts have different costs.

**Do not rerun a full campaign first.** Use existing development data to detect implementation errors and mismatched teacher targets. A test of the research claim requires fresh held-out intervention blocks.

<!-- PAGE Proposed evaluation  /  Causal controls -->

## 19.1 Determine which information earned the gain

A direct-score comparison is the first decision point. If the structured forecast has an advantage, test what supplied it. If it ties, evaluate the narrower reuse claim only if the resource benefit was specified in advance.

### Three intervention families

**The old state already suffices.** Vary the target’s visible restriction while keeping the hold distribution familiar. Compare a new V/Q using the old reader with a capacity-matched richer decoder. Strengthen the base observation encoder by making the lift and arrival fusion layers trainable through an explicit observation objective. Report this as a new control. Preserve the historical result unchanged.

**The arrival distinction might be missing.** Search for two prepared holds that the old reader scores similarly but whose outcomes reliably diverge. Select them on development, then verify on new blocks. Compare a learned extra coordinate with an equal-width generic residual, a camera-derived geometry target and shuffled reader targets. Shuffle within command, side and compatible session strata while preserving enough variation to change the assignment. Report how many targets actually move.

**The underlying distinction is unpredictable.** Vary a post-contact perturbation independently of the public start. A student cannot infer the random draw. It may learn a distribution. Require the discovery mechanism to decline unsupported point predictions and distinguish this setting from a visible pickup stop.

### What would make the method fail?

| Finding | Interpretation |
|---|---|
| Direct utility ties with comparable calibration and cost | No demonstrated decision benefit from the structured intermediate target. |
| An old-state head with equal practice recovers the entire gain | Scorer adaptation explains this scene. |
| A command-only student matches the new forecaster | The test does not establish dependence on visual pickup details. |
| Shuffling has little effect despite adequate changes | Check for shortcuts, low target diversity or a redundant target. |
| The best measured branch is a failure | Retain the task failure. That start cannot demonstrate alternative-choice regret. |

*Table 18. Rejection criteria are part of the design. Each outcome leaves a narrower, testable explanation.*

<!-- PAGE Proposed evaluation  /  Measurement -->

## 19.2 Count physical evidence once

### Primary estimand

For independent starting block $b$, condition $i$ and candidate $u$, record the executed outcome $y_{biu}$. Let $u^M_{bi}$ and $u^D_{bi}$ denote choices of the revised and direct methods, sealed before execution. With $n_b$ conditions in block $b$, report

$$d_b=\frac{1}{n_b}\sum_i (y_{bi,u^M_{bi}}-y_{bi,u^D_{bi}}),\qquad \hat\Delta=\frac{1}{B}\sum_{b=1}^B d_b.$$

$B$ is the number of independent blocks. This estimand weights blocks equally. Publish the condition distribution and raw scene counts as well. For each seed show paired wins, losses, ties and unresolved labels. If averaging seeds, average their contrasts within each block first. Never multiply physical replication by the number of model seeds.

### Diagnostic measures

- **Executed regret.** Report $\max_u y_{biu}-y_{bi,u^M_{bi}}$ alongside the fraction of starts with any seated alternative. A zero on a universally failed set is zero regret and a task failure.
- **Correct direction.** Count the matched crossovers with both preferences correct. Also count unnecessary switches under physically verified nuisance edits. Separate a two-way switch from one lucky flip.
- **Absolute scores.** Use mean squared probability error over every branch, selected-action reliability, and a summary restricted to failed sets. Show positive and negative error rates. A low Brier score alone mixes discrimination and calibration.
- **Reuse cost.** Count new placements, repeated executions, upstream training recollections, verification trials, model updates and old-task regressions separately.

### Sample planning and stopping

The fresh A/B/C cohorts contain only 4, 4 and 6 reset blocks. Report their counts descriptively. For future confirmation, declare a smallest useful gain $\delta$ and estimate block variability $s_d$ on separate development data. A rough two-sided 5% level, 80% power planning value is $B\approx(2.8s_d/\delta)^2$. Validate by simulation with the observed discrete paired structure and precommit the final block count before test access. Use paired block resampling when enough independent blocks exist. With very few, show each block and avoid precise population claims.

<!-- PAGE Proposed evaluation  /  Implementation -->

## 19.3 An implementation plan with explicit stopping rules

### Stage 1 · Resolve the existing ambiguity

Create a new experiment directory. Reuse the published loaders, v3 model hashes and fixed motor library. Pin the same pickup and nest training IDs. Adapt the direct-ranker trainer to consume the repaired teacher through its actual R, V and Q interfaces. Cache only frozen teacher outputs, keyed by version, observation, augmentation policy and nest. Compare rankers on development, freeze them, then issue choices once for fresh starts.

### Stage 2 · Localize the deficit

When an error repeats, evaluate an observed-hold substitution for all alternatives. Train a same-reader scorer repair on placement training data. If that repair closes the deficit, leave the archive and forecaster unchanged. If a residual distinction remains, qualify a matched preparation intervention and collect the same allowed amount of evidence for each competing learner.

### Stage 3 · Admit one new target

The following pseudocode is a proposed protocol. It is not an existing autonomous loop.

~~~text
fit a strong old-state scorer on placement training groups
for each allowed observation family and added width
    estimate held-out placement improvement by training folds
    reject unsupported or unstable measurements
    freeze the candidate reader and record its identity
    read old pickup training arrivals and fit the forecast
    measure held-out forecast gain over command and sensor controls
select the smallest qualifying model on development data
freeze all arms, test starts, commands and scoring rules
seal every choice, execute shared alternatives, score after settling
report all first-pass outcomes, costs and retention
~~~

If no model qualifies, retain the last accepted system. If a new feature qualifies but adds no decision value on confirmation, record a useful retrospective measurement only. Do not return to the same confirmation labels for model selection.

### Preserve the project boundary

Do not reopen the stopped C splits to rescue the original hypothesis. Create a new named protocol with disjoint starts for a changed question. Keep the original C records as confirmation evidence. The reported software changes here consist of read-only analysis scripts and this report. The proposed new learner, collections and comparisons have not been executed.

<!-- PAGE Proposed evaluation  /  Pilot specification -->

## 19.4 A concrete starting configuration

These are **proposed engineering settings**, supplied to make the first comparison reproducible. They are separate from the archived protocol. Revise them on development data only and freeze the final configuration before confirmation.

| Component | Initial specification and reason |
|---|---|
| Reference teacher | Use the corresponding v3 seed for every student. Freeze R, V and Q. Record hashes and verify the 224 training IDs. Never generate teacher labels from a test nest. |
| Student inputs | Use 128-pixel crops, the same nine joints, kinematic tip, normalized command, goal and allowed base features. A direct student gets the nest as well. First match the frozen feature access of G. |
| Sampling | One pass over 144 training pickups per epoch, shuffled in batches of 16. Pair each with one training nest using a published seed. Reuse the same order in both arms. Record all rejected pairings. |
| Fit budget | Start at 45 epochs, 405 optimizer steps, AdamW at 0.001, weight decay 0.0001 and gradient norm limit 5. Log the parameter count and actual compute for each arm. |
| Loss | Keep the existing grip objective for the structured arm. Give the direct arm soft cross-entropy against the identical teacher. Compare the optional contrast term separately. |
| Selection | First compare the final checkpoints at fixed cost. For a secondary selected-checkpoint result, allow both arms the same number of validations against the same held-out teacher scores. Keep executed tests closed. |
| Candidate discovery | Compare no extra coordinate with one or two, using hand RGB, finger history or both. Use grouped internal folds, a constant observation cutoff and the same training budget for a generic residual. |
| Decision | Evaluate −12, +12 and +32 mm in that order with the fixed executor. Resolve exact ties toward the lower offset. Retain every alternative and log its outcome. |

For a first physical qualification, use two hold preparations, two guide settings and three repeated blocks, giving **12 placement attempts per tested contrast**. Repeat the design with a nuisance-only change if the first contrast is supported. This is a feasibility check. It has no power claim. Determine the confirmation budget from independent development variability as described in §19.2.

<!-- PAGE Synthesis -->

## 20. What ReviseWAM can claim

### RQ1 · What changed in the familiar skill?

The robot keeps its familiar pickup, carry and placement routines. What changes is the forecast used to select a command. A reader trained from placement outcomes supplies targets on historical pickups. A two-step adapter anticipates the grip before the object is touched. The recorded A example demonstrates why this can matter. When only the target guides change, the most useful grasp can reverse even though both alternatives transport the object.

### RQ2 · Where is the potential contribution?

Prior work anticipates placement, predicts displacement, chains learned skills, invents predicates, attributes failure and distills future information. The narrower contribution is the **source and reuse of the new prediction target**. A separately learned placement measurement can be read from a frozen upstream archive and forecast before another pickup. This works as a pipeline in simulation.

The evidence falls short of establishing why every update is necessary. A gap-aware rule ties the frozen model on B. Keeping the v2 reader and forecaster changes only two of 222 decisions relative to v3 across the audited panels. This comparison tests the last increment. The most direct test of the underlying architecture remains a student trained against the same revised teacher with equivalent data and compute.

### RQ3 · What would constitute new discovery?

A stronger robot would propose a missing distinction, select a physical test that separates it from a fixture-only explanation, recover that detail from previous experience, and show that it improves a decision before the detail is observed. The ability to keep the old forecast when no new detail is required is part of that claim.

> **Recommended research statement**  
> We study how a robot can learn what to predict about a familiar skill when a new scene changes which outcomes matter. Placement experience teaches a measurement of the delivered grip. Re-reading earlier pickups supplies targets for a forecast that can guide the next grasp, without collecting new pickup training trials for that revision.

**Next decision.** Compare structured grip prediction with direct utility distillation from the same teacher. That experiment can establish whether the reusable intermediate forecast earns its place. It also provides the baseline against which autonomous target selection should eventually be judged.

<!-- PAGE Evidence guide  /  Corrections -->

## A. What changed from the earlier review

This report replaces the earlier assessment’s local architecture and performance narrative. It preserves the question that motivated the study, then checks the proposed mechanisms against the software and measurements actually available.

| Earlier pages | Claim examined | Finding and replacement |
|---|---|---|
| 1–3, 9–12 | A frozen DINO backbone and vector-quantized skill planning | The rack path uses learned visual stems. V is the fixture encoder and Q the seating scorer. The grip code is continuous. The three commands are supplied. See §10. |
| 2–5, 10–11 | A recurrent visual-force policy replaced a TD-MPC2 rack controller | The historical cube study and fixed rack skills have different tasks. v3 changes training coverage and predictions. The rack controller uses calibrated vision, joint feedback and scripted commands. |
| 4–5, 13–15, 23 | A 300-trial success series from 42.0% to 98.3%, drift and torque curves, friction, depth noise and latency sweeps | Unsupported by the named runs. The first smoke gate stopped after eight trials. The v2 and v3 first-choice panels each contain 24 starts and 72 branches. No recovery radius follows. |
| 6, 11, 13–14 | A 120-trial label correction study, 17 specific corruptions and seat error falling from 3.42 to 0.68 mm | The actual focused audit uses 18 executions. The failed video and later audit are distinct. See §10.6. |
| 7–12, 18–22 | Guide reversal means rollback. Online adaptation already works. | The guides are physically repositioned to change which hold works. C stopped before updates. See §§11–12. |
| 14–22 | Three numbered questions attributed to the project’s discovery note | The note discusses candidate measurements, tracking, interventions and evidence for retaining a prediction. Sections 13–18 assess the five proposals independently. |

*Table 19. Page numbers refer to the supplied 27-page PDF “RelayWAM Novelty and Method Innovation.” The excluded measurements should not be reused in a manuscript.*

One additional comparison matters. The published TD-MPC2 evaluation includes sparse-reward tasks [36]. The weakness observed in an earlier local cube checkpoint cannot justify a general claim that the algorithm requires dense rewards.

<!-- PAGE Evidence guide  /  Source map -->

## B. Where to verify the implementation

The paths below are relative to the checkout root. The reproducibility folder includes a machine-readable source index with digests. Restore the accompanying experiment archive to inspect records excluded from Git. The source revision for this report is **87b841c6b1b996ee8610c92bac121f1b1ea9427f**.

| Key | What to inspect | Primary path or location |
|---|---|---|
| S1 | Tab, rack, pre-contact capture | `sim/rack_scene.py` · `training/fixture_b_zeroshot/scene_runner.py` |
| S2 | Original data and repair membership | `outputs/full-pool-collection-v2/collect.py` · `training/world_model/dataset.py` · `outputs/breakaway-hold-repair-v3/splits.json` |
| S3 | Base encoders and actual configuration | `training/world_model/models.py` lines 20–201 · `train.py` lines 113–171 · `outputs/wm-full-v1/train_summary.json` |
| S4 | R, V, Q and the joint objective | `models.py` lines 203–270 · `training/breakaway_hold_repair_v2/fit_downstream.py` function `vicreg` · corresponding v3 `fit` |
| S5 | G and its targets | `training/world_model/train.py` lines 341–401 · `training/breakaway_hold_repair_v3/fit_adapter.py` |
| S6 | Frozen motor routines and scoring | `training/rack_skills.py` · `outputs/mini-pilot-v2/breakaway.py` and `held_offset.py` · `training/fixture_seat_evaluation/terminal.py` |
| S7 | Guide study, known geometry and A choices | `outputs/guide-reversal-v1` · `outputs/known-geometry-vq-v1` · `outputs/breakaway-hold-repair-v3/prepickup` |
| S8 | Video exception and A terminal audit | `outputs/breakaway-hold-repair-v3-replay/TROUBLESHOOTING.md` · `outputs/fixture-a-terminal-gt-audit/summary.json` |
| S9 | Original transfer and later replay | `outputs/sealed-transfer-v1/REPORT.md` · `outputs/fixture-b-zeroshot-v1/diagnosis/archived_bc.json` |
| S10 | Repair history and selection | Each `outputs/breakaway-hold-repair-v1`, `v2` and `v3` results directory · v3 `protocol.py` and `pickup_review.py` |
| S11 | Fresh B and C decisions, branches and gates | `outputs/fixture-b-zeroshot-v1` and `outputs/fixture-c-milestone2-v1` · corresponding `training` packages |

Historical proposals in `docs/` and the development ledger explain intent. For current status use the corresponding sealed report, especially for the final two fixtures.

<!-- PAGE Evidence guide  /  Reproduction -->

## C. How to reproduce the new analyses

Use the recorded Linux checkout and its restored companion data. The reference audit used Python 3.11, PyTorch 2.7.0+cu128 on CPU, NumPy 1.26.0 and OpenCV 4.11.0. Follow `handoff/README.md` for the archive and offline dependencies. A Git-only checkout lacks the RGB, checkpoint and physical receipt data.

~~~bash
# Run from the checkout root in the existing offline environment.
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
audit=reports/ReviseWAM-2026-12-12/evidence
dest=$(mktemp -d)
python "$audit/replay.py" "$dest"
python "$audit/nest_swap.py" "$dest"
python "$audit/weights.py"
~~~

**D1 · Decision replay.** The companion `replay/choices.csv` contains 888 rows, one for each of 74 starts × three seeds × four checkpoints. `replay/branches.csv` has 2,664 command rows, with forecast and observed codes, outcomes and the original score when sealed. The v3, v2, original and frozen-reader models share outcomes. The control is explicitly marked retrospective on B and C. A uses the stored blind labels without re-annotating them.

**D2 · Nest substitution.** The 288 rows in `replay/nest_swap.csv` cover four models × three seeds × 24 directed A queries. The opposite and same-layout scores each reuse the source’s forecasts. No swapped input was sent to the simulator.

**D3 · Parameter check.** `weights.py` reconstructs same-seed initial base modules and checks stored tensors. The old fusion weights match initialization. This check does not measure the effect of changing their training.

### Numerical scope

All 222 primary choices matched. On A the maximum absolute v3 weighted-score difference was 0.000342 or less. CPU replay follows the original single-command shape. The historical launcher could select CUDA. Exact cause of the score differences was not isolated. The B/C sealed branch comparisons passed a tolerance of 0.000001. All 168 terminal verdicts checked from the distinct A audit and the B/C panels matched. Twenty targeted tests passed. The historical full-filesystem metadata snapshot test was outside this audit. The companion README records the command and limits.

<!-- PAGE References  /  1 of 4 -->

## Grasp selection and skill composition

**[1]** Jialiang Zhao, Daniel Troniak, Oliver Kroemer “[Towards Robotic Assembly by Predicting Robust, Precise and Task-oriented Grasps](https://proceedings.mlr.press/v155/zhao21c.html)” CoRL · PMLR 155 · 2021.

**[2]** Zhanpeng He et al. “[Pick2Place: Task-aware 6DoF Grasp Estimation via Object-Centric Perspective Affordance](https://arxiv.org/abs/2304.04100)” arXiv 2304.04100 · 2023.

**[3]** Tianyuan Liu et al. “[Execution-Aware Pre-Execution Ranking for Grasp-Conditioned Robotic Placement](https://arxiv.org/abs/2609.19946)” arXiv 2609.19946 · 2026.

**[4]** Xun Tu, Minghao Zou, Karthik Desingh “[Grasp-TAGS: Task-Aware Grasp Selection via Critic Distillation for Prehensile Loco-Manipulation](https://arxiv.org/abs/2611.09864)” arXiv 2611.09864 · 2026.

**[5]** Danfei Xu et al. “[Deep Affordance Foresight: Planning Through What Can Be Done in the Future](https://arxiv.org/abs/2011.08424)” arXiv 2011.08424 · 2020.

**[6]** Christopher Agia et al. “[STAP: Sequencing Task-Agnostic Policies](https://arxiv.org/abs/2210.12250)” arXiv 2210.12250 · 2022.

**[7]** Yuanpei Chen et al. “[Sequential Dexterity: Chaining Dexterous Policies for Long-Horizon Manipulation](https://proceedings.mlr.press/v229/chen23e.html)” CoRL · PMLR 229 · 2023.

**[8]** Avi Singh et al. “[Chaining Behaviors from Data with Model-Free Reinforcement Learning](https://proceedings.mlr.press/v155/singh21a.html)” CoRL · PMLR 155 · 2021.

**[9]** Yevgen Chebotar et al. “[Actionable Models: Unsupervised Offline Reinforcement Learning of Robotic Skills](https://proceedings.mlr.press/v139/chebotar21a.html)” ICML · PMLR 139 · 2021.

**[10]** Arthur Guez et al. “[Value-driven Hindsight Modelling](https://proceedings.neurips.cc/paper/2020/hash/9381fc93ad66f9ec4b2eef71147a6665-Abstract.html)” NeurIPS · 2020.

**[11]** Jinchang Xu et al. “[PlanWAM: Planning-Shaped Future Representations for End-to-End Autonomous Driving](https://arxiv.org/abs/2610.11382)” arXiv 2610.11382 · 2026.

<!-- PAGE References  /  2 of 4 -->

## Learned targets and failure attribution

**[12]** Vivek Veeriah et al. “[Discovery of Useful Questions as Auxiliary Tasks](https://papers.neurips.cc/paper_files/paper/2019/hash/10ff0b5e85e5b85cc3095d431d8c08b4-Abstract.html)” NeurIPS · 2019.

**[13]** Alex Kearney et al. “[What Should I Know? Using Meta-Gradient Descent for Predictive Feature Discovery in a Single Stream of Experience](https://proceedings.mlr.press/v199/kearney22a.html)” CoLLAs · PMLR 199 · 2022.

**[14]** Marcin Andrychowicz et al. “[Hindsight Experience Replay](https://arxiv.org/abs/1707.01495)” arXiv 1707.01495 · 2017.

**[15]** Anders Jonsson, Andrew G. Barto “[Automated State Abstraction for Options using the U-Tree Algorithm](https://papers.nips.cc/paper_files/paper/2000/file/596dedf4498e258e4bdc9fd70df9a859-Paper.pdf)” NIPS · 2000.

**[16]** Ziyi Yang et al. “[SkillWrapper: Generative Predicate Invention for Task-level Robot Planning](https://arxiv.org/abs/2511.18203)” arXiv 2511.18203 · 2025.

**[17]** Bowen Li et al. “[Recover, Discover, Plan: Learning Skills and Concepts from Robot Failures](https://arxiv.org/abs/2606.18328)” arXiv 2606.18328 · 2026.

**[18]** Yue Yu et al. “[ReTrace: Cross-Stage Failure Attribution for Self-Improving Robotic Manipulation](https://arxiv.org/abs/2610.15814)” arXiv 2610.15814 · 2026.

**[19]** Jiahao Xu et al. “[Grasp-Then-Plan with Failure Attribution: A Closed Two-Stage Framework for Precise and Generalizable Robotic Manipulation](https://arxiv.org/abs/2606.03385)” arXiv 2606.03385 · 2026.

**[20]** Rongzhe Wei et al. “[What Must a World Model Distinguish for Planning?](https://arxiv.org/abs/2609.33030)” arXiv 2609.33030 · 2026.

**[21]** Christopher Grimm et al. “[The Value Equivalence Principle for Model-Based Reinforcement Learning](https://arxiv.org/abs/2011.03506)” arXiv 2011.03506 · 2020.

**[22]** Claas Voelcker et al. “[Value Gradient weighted Model-Based Reinforcement Learning](https://arxiv.org/abs/2204.01464)” arXiv 2204.01464 · 2022.

<!-- PAGE References  /  3 of 4 -->

## Decision quality and world models

**[23]** Florian Strohm et al. “[Keeping JEPA World Models Plannable When Little of the Frame Moves](https://arxiv.org/abs/2610.03137)” arXiv 2610.03137 · 2026.

**[24]** Sajid Ansari, Antony Thomas, Girish Varma “[Auditing Grasp Feasibility Predictors with Planner-Verified Counterfactuals](https://arxiv.org/abs/2611.09130)” arXiv 2611.09130 · 2026.

**[25]** Zhiruo Zhou et al. “[A Case of Mistaken Identity: Repairing Consequence Identity in World Action Models](https://arxiv.org/abs/2611.39268)” arXiv 2611.39268 · 2026.

**[26]** Jiuyi Xu et al. “[World Models Dream of Success: Diagnosing and Repairing Failure Insensitivity in Robot World Models](https://arxiv.org/abs/2610.09134)” arXiv 2610.09134 · 2026.

**[27]** Quanquan Peng et al. “[FACT: Failure-Aware Causal Training for World-Action Models](https://arxiv.org/abs/2608.10232)” arXiv 2608.10232 · 2026.

**[28]** Junwon Seo, Kensuke Nakamura, Andrea Bajcsy “[Uncertainty-aware Latent Safety Filters for Avoiding Out-of-Distribution Failures](https://arxiv.org/abs/2505.00779)” arXiv 2505.00779 · 2025.

**[29]** Gaoyue Zhou et al. “[DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning](https://arxiv.org/abs/2411.04983)” arXiv 2411.04983 · 2024.

**[30]** Wancong Zhang et al. “[Hierarchical Planning with Latent World Models](https://arxiv.org/abs/2604.03208)” arXiv 2604.03208 · 2026.

**[31]** Xuezhou Xu et al. “[Vector-Quantized World Model: Latent Feedback Motion Planning for Robot Manipulation](https://arxiv.org/abs/2610.25600)” arXiv 2610.25600 · 2026.

**[32]** Haoyi Jiang et al. “[Rethinking Representations for World-Action Modeling](https://arxiv.org/abs/2609.38163)” arXiv 2609.38163 · 2026.

**[33]** Chao Xue et al. “[HiTac-WAM: A Hierarchical Tactile World Action Model for Contact-Rich Robot Manipulation](https://arxiv.org/abs/2608.19574)” arXiv 2608.19574 · 2026.

<!-- PAGE References  /  4 of 4 -->

## Sensing, adaptation and learning objectives

**[34]** Zijun Xu et al. “[ForceWAM: Decoupling Future and Response Learning from Demo and Play Data for Contact-Rich Manipulation](https://arxiv.org/abs/2610.18852)” arXiv 2610.18852 · 2026.

**[35]** Feihong Zhang et al. “[Utility-WAM: Correcting Future-Induced Action Changes](https://arxiv.org/abs/2610.39367)” arXiv 2610.39367 · 2026.

**[36]** Nicklas Hansen, Hao Su, Xiaolong Wang “[TD-MPC2: Scalable, Robust World Models for Continuous Control](https://arxiv.org/abs/2310.16828)” arXiv 2310.16828 · 2023.

**[37]** Rosanne Liu et al. “[An Intriguing Failing of Convolutional Neural Networks and the CoordConv Solution](https://arxiv.org/abs/1807.03247)” arXiv 1807.03247 · 2018.

**[38]** Adrien Bardes, Jean Ponce, Yann LeCun “[VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning](https://arxiv.org/abs/2105.04906)” arXiv 2105.04906 · 2021.

**[39]** Fabian Mentzer et al. “[Finite Scalar Quantization: VQ-VAE Made Simple](https://arxiv.org/abs/2309.15505)” arXiv 2309.15505 · 2023.

**[40]** Christopher Fifty et al. “[Restructuring Vector Quantization with the Rotation Trick](https://arxiv.org/abs/2410.06424)” arXiv 2410.06424 · 2024.

**[41]** Yushan Liu et al. “[OA-WAM: Object-Addressable World Action Model for Robust Robot Manipulation](https://arxiv.org/abs/2605.06481)” arXiv 2605.06481 · 2026.

**[42]** Heejeong Nam et al. “[Causal-JEPA: Learning World Models through Object-Level Latent Masking](https://arxiv.org/abs/2602.11389)” arXiv 2602.11389 · 2026.

**[43]** Kaipeng Fang et al. “[Data-Free Continual Learning for World Action Model with Rectified Generative Replay](https://arxiv.org/abs/2610.18038)” arXiv 2610.18038 · 2026.

**[44]** Vishal Thengane et al. “[What Do Continual World Action Models Actually Forget?](https://arxiv.org/abs/2612.13298)” arXiv 2612.13298 · 2026.


