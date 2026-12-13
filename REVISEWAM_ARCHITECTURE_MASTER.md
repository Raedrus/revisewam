<!-- page: cover -->

<a id="cover"></a>

# ReviseWAM

## Master architecture and research development specification

![Isaac Sim wrist view of a grasped tab approaching the rack](reports/ReviseWAM-2026-12-12/figures/wrist.png)

What should a robot learn to predict about a familiar skill when a new scene changes which details matter?

**Canonical specification · v1.30 · Markdown**  
13 December 2026 · Isaac Sim rack study · Code baseline 87b841c

<!-- page: scope -->

<a id="scope"></a>

## Status and reading guide

**Verified · Observed limitation · Proposed**

**Verified** · The current ReviseWAM system predicts which of three pickups will deliver a grip suitable for a particular rack. GRASP, CARRY and PLACE remain the same sensor-guided motor routines. Placement outcomes train a grip reader. Applying it to old, rack-free recordings gives a new training target for a prediction made before pickup.

**Observed limitation** · A control kept the earlier reader and forecaster and matched v3 on 220 of 222 choices. Those observations cover 74 starts read by three seeds. The last revision does not establish that a new hand measurement was necessary. The robot has yet to choose its own prediction target.

**Verified** · The [development pilot](#s21-5) fitted three students to the same teacher. The direct student with auxiliary grip supervision had the lowest average teacher error. The [follow-up](#s21-7) found that the rack can change the grip during pickup. The [offline selector](#s21-12) retained the incumbent. The [camera audit](#s21-13) and [revision test](#s21-14) separate forecast errors from starts with no winning grasp. The [internal comparison](#s21-15) and [encoder study](#s21-16) test how image features transfer. The [grip study](#s21-17) and [matched placement test](#s21-18) reproduce a scoring error after sliding pickup. [Sliding practice](#s21-19) repairs scoring on measured hands without improving the first choice. The [archive forecast test](#s21-20) restores the baseline choices with that scorer. The [frozen IO replication](#s21-21) confirms that a solvable release miss recurs. The [timing study](#s21-22) identifies a candidate warning during descent. The [fresh test](#s21-23) caught all 13 released +32 misses without a false alarm in 11 seats. The first choice stayed unchanged. The [pre-pickup comparison](#s21-24) found no reliable distinction between +12-only and +32-only wins. The [v1.0 implementation with DINOv2](#s21-25) found weak winner stability and retained v3 after testing six additional hand measurements. The [learning redesign](#s21-26) improved the two-coordinate DINOv2 model over its archive-only version and tied v3. The [frozen camera comparison](#s21-27) reduced execution variability without exposing a repeatable solvable v3 mistake. The [Pool A audit](#s21-28) found no additional hand measurement that met the prediction and representation criteria. The [Pool A2 pilot](#s21-29) found a predictable pitch shift but failed the color control and additional-detail checks. The [physical isolation study](#s21-30) resolved the color discrepancy under identical localization and found a depth-matched hold difference that the existing reader distinguished. The forecast barely changed. The [frozen placement study](#s21-31) traced two repeatable solvable misses to the grip forecast in retrospective scoring. The [independent replication](#s21-32) reproduced that error on two fresh draws at 16 mm. A fixed +12 mm choice still scored one more seat than the observed-grip replay. The [multi-regime panel](#s21-33) verified retention controls and a v3 advantage over fixed actions. Only one fresh IO 16 mm draw met the correction rule, below the two required. That phase tested the opportunity for a repair.

**Verified development result** · [Phase 3B](#s21-35) improved first-choice seating from 75/144 to 92–96/144 after rack-free practice. Sensor-only retrieval reached 96/144 in every seed. Two seeds lost ground at 4 mm and the other missed the IO 16 mm correction criterion. The earlier incumbent remained in place.

**Verified development result** · [Phase 3C](#s21-36) selected among three frozen forecasts and added 14–22 seats per 144 menus while retaining every protected win. Gated retrieval equaled or beat the full selector. Unconditional retrieval seated more often but lost three protected wins. Even measured grips led the scorer to prefer a command that never released on the 10 mm challenge. Keep v3 and investigate the reader and scorer separately.

### How to interpret every page

| Classification | What a future developer may infer |
|---|---|
| **Verified** | A cited source supports the statement within its stated setting. Code, a recorded result and an offline recalculation carry different evidence. |
| **Observed limitation** | An existing comparison, failure or inspection establishes a boundary. Its cause may remain open. |
| **Proposed** | A design, default or test for future work. Only the document structure and evidence conventions take effect here. |
| **Hypothesis** | A predicted advantage with a test that could refute it. |
| **Unresolved** | A missing check, evidence gap or decision. Retain the previous behavior unless separately justified. |

*Table 1. Status and reading guide.*

Section labels cover the text, tables and equations. Local labels narrow the claim. In Part III, “Original proposal” records the supplied PDF’s intent only. External paper numbers refer to the linked bibliography. S and D codes identify local sources in [§19](#s19).

**Start here** · [New session guide](#s21-4) · [Architecture](#s5) · [Next experiment](#s17) · [Build instructions](#s21-1). Sealed receipts govern completed runs. TheOneWAM and RelayWAM are historical names.

<!-- page: contents -->

<a id="contents"></a>

## Contents · Foundations and architecture

### Part I · Foundations and project status

- [1 When a successful grasp becomes a bad choice](#s1)
- [1.1 Scope and verification method](#s1-1)
- [2 Research gap and rival explanations](#s2)
- [2.1 Planning a grasp for the next constraint](#s2-1)
- [2.2 Combining separately learned skills](#s2-2)
- [2.3 Where prediction targets come from](#s2-3)
- [2.4 Attributing a later failure to an earlier decision](#s2-4)
- [2.5 Consequences, scores and decisions](#s2-5)
- [2.6 What transfers from other world models?](#s2-6)
- [3 Existing ReviseWAM architecture](#s3)
- [3.1 Two training pools and a shared handoff](#s3-1)
- [3.2 The two-step transport model](#s3-2)
- [3.3 The hand, destination and seating scorer](#s3-3)
- [3.4 Re-reading earlier pickups](#s3-4)
- [3.5 A decision traced from input to outcome](#s3-5)
- [3.6 Motor execution and terminal evaluation](#s3-6)
- [4 What changed in the repair studies](#s4)
- [4.1 Fitting v3 and selecting its checkpoints](#s4-1)
- [4.2 Three evaluation cohorts](#s4-2)
- [4.3 Limits of the transfer evidence](#s4-3)
- [4.4 Holding the earlier grip forecast fixed](#s4-4)
- [4.5 Changing only the destination image](#s4-5)
- [4.6 Confident choices when all grasps fail](#s4-6)

### Part II · Revised system architecture

- [5 Integrated architecture and decision boundary](#s5)
- [5.1 Which components belong in a run?](#s5-1)
- [6 Information flow, ownership and lifecycle](#s6)
- [6.1 Routing a failure to the next experiment](#s6-1)

<!-- page: contents2 -->

<a id="contents2"></a>

## Contents · Innovations and data

### Part III · Five research innovations

- [7 I1 · When one grip forecast is insufficient](#s7)
- [7.1 Model and training contract](#s7-1)
- [7.2 Inference and implementation](#s7-2)
- [7.3 Validation and scientific claim](#s7-3)
- [8 I2 · Which part of the fixture matters?](#s8)
- [8.1 Model and training contract](#s8-1)
- [8.2 Inference and implementation](#s8-2)
- [8.3 Validation and scientific claim](#s8-3)
- [9 I3 · Recognizing when every offered grasp fails](#s9)
- [9.1 Model and training contract](#s9-1)
- [9.2 Inference and implementation](#s9-2)
- [9.3 Validation and scientific claim](#s9-3)
- [10 I4 · Attributing error before revision](#s10)
- [10.1 Model and training contract](#s10-1)
- [10.2 Inference and implementation](#s10-2)
- [10.3 Validation and scientific claim](#s10-3)
- [11 I5 · Forecast accuracy where choices change](#s11)
- [11.1 Model and training contract](#s11-1)
- [11.2 Inference and implementation](#s11-2)
- [11.3 Validation and scientific claim](#s11-3)

### Part IV · Training data and supervision

- [12 Training inventory and sample identity](#s12)
- [12.1 Field dictionary and legal observation times](#s12-1)
- [12.2 A concrete training pair and its provenance](#s12-2)
- [13 New data, eligibility and leakage controls](#s13)
- [13.1 Additional evidence each branch requires](#s13-1)

<!-- page: contents3 -->

<a id="contents3"></a>

## Contents · Engineering and evidence

### Part V · Architecture development specification

- [14 Engineering boundaries and module ownership](#s14)
- [14.1 Interfaces and compatibility tests](#s14-1)
- [14.2 Training loop and matched supervision](#s14-2)
- [14.3 Run states, receipts and recovery](#s14-3)
- [14.4 Acceptance tests and observability](#s14-4)
- [15 How to test for a missing prediction target](#s15)
- [15.1 Find a measurement that explains residual errors](#s15-1)
- [15.2 Choose placements that distinguish explanations](#s15-2)
- [15.3 Could an old pickup predict the detail?](#s15-3)
- [15.4 Worked design for a missing hand detail](#s15-4)
- [16 Why a direct score predictor might win](#s16)
- [16.1 Decision record for a candidate target](#s16-1)

### Part VI · Experiments and roadmap

- [17 First experiment and primary comparison](#s17)
- [17.1 Tests of what caused an improvement](#s17-1)
- [17.2 Count physical evidence once](#s17-2)
- [17.3 Development configuration and cost](#s17-3)
- [18 Order of development and stop rules](#s18)
- [18.1 Selection algorithm and test isolation](#s18-1)
- [18.2 What can change the project claim?](#s18-2)

### Part VII · Evidence and continuation

- [19 Evidence-to-claim register](#s19)
- [19.1 Source map for the verified implementation](#s19-1)
- [19.2 Offline diagnostics and reproduction](#s19-2)
- [19.3 Experiment reports and frozen directories](#s19-3)
- [20 Checkpoint registry and frozen configuration](#s20)
- [20.1 Original thresholds and stopping decisions](#s20-1)
- [20.2 Restore and verify a working research checkout](#s20-2)
- [21 Research decisions and version history](#s21)
- [21.1 How to maintain the two editions](#s21-1)
- [21.2 Corrections to the inherited proposals](#s21-2)
- [21.3 Rejected shortcuts and unresolved assumptions](#s21-3)
- [21.4 First session after handoff](#s21-4)
- [21.5 Matched-student development pilot](#s21-5)
- [21.6 Fresh development executions](#s21-6)
- [21.7 When the destination interferes with pickup](#s21-7)
- [21.8 Testing guide sensitivity and choosing the next experiment](#s21-8)
- [21.9 Can a different grasp rescue a short slide?](#s21-9)
- [21.10 Does the grip reader distinguish arrival alignment?](#s21-10)
- [21.11 Can the same grasp succeed and fail on a fixed rack?](#s21-11)
- [21.12 Can placement feedback choose a new prediction target?](#s21-12)
- [21.13 Do the cameras show enough to learn?](#s21-13)
- [21.14 Can the system choose which part to revise?](#s21-14)
- [21.15 Where does the grip forecast lose the effect of restricted travel?](#s21-15)
- [21.16 Do pretrained patch features improve grasp choice?](#s21-16)
- [21.17 Can the reader distinguish the two grips the scorer misranks?](#s21-17)
- [21.18 Does straight placement practice fix scoring after a sliding pickup?](#s21-18)
- [21.19 Does sliding practice improve the decision before pickup?](#s21-19)
- [21.20 Can the old pickups forecast what matters to the revised scorer?](#s21-20)
- [21.21 Does the right IO close-stop failure repeat?](#s21-21)
- [21.22 When do successful and failed +32 placements diverge?](#s21-22)
- [21.23 Does the three-second warning repeat on fresh starts?](#s21-23)
- [21.24 Can the starting observations distinguish the winning grasp?](#s21-24)
- [21.25 What did the v1.0 design achieve with DINOv2?](#s21-25)
- [21.26 Did feedback through the archive improve the first grasp?](#s21-26)
- [21.27 Did sharing the decision images expose a repeatable grasp mistake?](#s21-27)
- [21.28 Does Pool A expose a predictable detail the grip reader missed?](#s21-28)
- [21.29 Did rack-free Pool A2 produce a qualifying new hold distinction?](#s21-29)
- [21.30 Does the hold difference survive matched depth and shared localization controls?](#s21-30)
- [21.31 Does the grip forecast cost a repeatably successful choice?](#s21-31)
- [21.32 Does the forecast error replicate and does switching beat a fixed command?](#s21-32)
- [21.33 Which regimes qualify for a forecast revision and retention study?](#s21-33)
- [21.34 Can pickup practice improve first choices beyond retrieval?](#s21-34)
- [21.35 Did the practiced forecast beat retrieval and preserve old choices?](#s21-35)
- [21.36 When should the robot keep its original forecast?](#s21-36)
- [22 References · Grasp selection and skill composition](#s22)
- [22.1 References · Learned targets and failure attribution](#s22-1)
- [22.2 References · Decision quality and world models](#s22-2)
- [22.3 References · Sensing, adaptation and learning objectives](#s22-3)

<!-- page: s1 -->

# Part I · Foundations and project status

<a id="s1"></a>

## 1 When a successful grasp becomes a bad choice

**Verified · Unresolved**

A Franka Panda must move a 90 × 24 × 12 mm tab into a keyed opening. The motor routines know how to lift, carry, lower and withdraw. A pickup can pass both transport checks yet leave the jaws beside a guide. Nothing in the two positive transport labels tells the learner which of these apparently successful pickups will permit a flush placement.

![Pre-pickup workspace showing a tab, a close green stop and a receiving rack](reports/ReviseWAM-2026-12-12/figures/workspace.png)

*Figure 1. Archived pre-pickup view, Fixture A, reset 0. The green stop changes the slide during pickup. The gray guides and brass lip constrain placement. The policy sees crops and robot readings. Source S1.*

#### Three questions govern the report

**RQ1 · What changes?** Can separate placement experience expose a useful property of a familiar grasp, and can the robot forecast it before contact using its old observations?

**RQ2 · What is distinctive?** Which part goes beyond placement-aware grasping, ordinary skill composition, hindsight learning and direct prediction of downstream utility? Which simpler explanation survives the actual comparisons?

**RQ3 · What would count as discovery?** Can a robot decide whether to update its fixture interpretation, revise an existing forecast or introduce a new measurable detail, then validate that choice on fresh decisions?

The distinction matters in practice. A robot that already represents the necessary grip can learn a new constraint cheaply. A robot that discarded the critical distinction must return to its old sensor records. If those records never captured it, a new learning objective alone cannot recover it.

<!-- page: s1-1 -->

<a id="s1-1"></a>

### 1.1 Scope and verification method

**Verified**

#### Source reconstruction

The audit follows the deployed data path from the production collectors through the saved split manifests, fitted modules, frozen inference, executions and evaluator. Commit **87b841c** anchors the code. Local archived models, RGB files and outcome records under the historical project directory supply evidence beyond the Git checkout. Dated design notes describe intent. The later per-run receipts resolve differences in status, including the completed B test and stopped C adaptation.

The 27-page source PDF supplied claims to check. Its SHA-256 and the local file hashes are in `evidence/source-index.json` under the December report directory. Its component names and plots carry no independent evidentiary weight. Four different questions require different records.

| Question | Strong evidence available here | Limit |
|---|---|---|
| What did the model see? | Loaders, tensor calls, checkpoint configuration and CPU replay | A source audit cannot eliminate visual shortcuts. |
| Which command won? | Hash-sealed decisions joined to all three executed alternatives | Checkpoints share those outcomes. |
| Did the tab seat? | Blind terminal RGB for A, saved PhysX states for B and C | No hardware evaluation. The two label protocols differ. |
| Was a new target necessary? | Frozen controls, paired scores and sensor substitutions | A controlled intervention on the learning procedure is still needed. |

*Table 2. Scope and verification method.*

#### Literature search

The focused search covers **44 primary works from 2000 through 12 December 2026**. It combines the project reading list with title, method and citation-chain searches across arXiv, proceedings and author manuscripts. Search families included task-oriented grasp displacement, placement-aware ranking, chaining independent skills, hindsight features, predictive questions, predicate invention, cross-stage attribution, decision sufficiency, failure replay and world-action model calibration.

The selection criterion was concrete overlap with a method step, an alternative explanation or a proposed diagnostic. Full method sections were prioritized for close competitors. Secondary summaries were excluded as evidence. The bibliography links the inspected papers, including preprints. This is a targeted comparison, with no claim of exhaustive coverage or publication priority.

**Verification boundary.** The source audit reused recorded outcomes. The additional calculations ran on frozen weights. No new robot motion, policy training, fixture adaptation or hardware experiment was conducted.

<!-- page: s2 -->

<a id="s2"></a>

## 2 Research gap and rival explanations

**Verified · Hypothesis**

Imagine two robots choosing the same offset. One detects the lip and applies a rule. Another anticipates how the tab will sit in the gripper. A successful placement does not reveal which explanation is correct. The comparison needs to separate the source of the target, the prediction made before contact and the component allowed to change.

| Family | What the learner acquires | Closest alternative to ReviseWAM | Discriminating evidence |
|---|---|---|---|
| Task-aware selection | A placement-compatible grasp or its utility | Predict the answer directly or predict a specified displacement | Hold the teacher and trials fixed. Change the student target. |
| Skill composition | A transition, feasibility function or continuation value | Compose existing dynamics with a new placement scorer | Keep the old representation and retrain only the scorer. |
| Representation revision | A feature or predictive question selected for later usefulness | Learn a future feature and distill it into an earlier model | Change what later experience teaches while preserving the old recordings. |
| Failure-driven discovery | An explanation, predicate, recovery or missing distinction | Route failures to a targeted correction | Demand correct restraint when the old forecast is sufficient. |

*Table 3. A method can contribute to several columns. The grouping assigns each work to the mechanism that most closely challenges the present claim.*

#### Three standards of success

1. **Choice utility.** A better action is selected on fresh physical branches under identical candidate and controller budgets.
2. **Predictive revision.** The earlier model gains a distinct, forecastable target that contributes beyond a stronger scorer using the original state.
3. **Discovery.** Under a stated sensor and intervention budget, the system selects which additional distinction to preserve and demonstrates when it can leave the existing representation intact.

[Sections 2.1–2.4](#s2-1) examine these alternatives. [Sections 2.5–2.6](#s2-5) address how world models should be evaluated and which elements of recent visual or contact models transfer to this setting.

> A useful forecast can be learned without discovering a physical law. A successful choice can also be made without learning a new forecast. The experiments must distinguish those claims.

<!-- page: s2-1 -->

<a id="s2-1"></a>

### 2.1 Planning a grasp for the next constraint

**Verified · Proposed**

The closest assembly precedent is Zhao, Troniak and Kroemer [1]. Their grasp planner predicts lift success, forecasts a four-dimensional post-grasp displacement and evaluates insertion quality. The displacement comprises three translations and an in-plane rotation. Pick2Place [2] approaches the coupling through a representation of grasp and placement affordances. Both anticipate a downstream geometric constraint before committing to a grasp.

#### A change in where the prediction target comes from

In Zhao et al., a designer has already specified the displacement vector when lift data are recorded. In ReviseWAM, the four values are learned from placement outcomes. Their common dimension is incidental. Learning the target after collecting the lift observations could let a robot exploit a phenomenon it did not know to label at collection time. That possibility is valuable only when the old sensor trace actually contains the distinction.

Liu et al. [3] start with grasps that have passed pick–lift checks, then learn to rank them for a fixed placement target using planning and execution evidence. Grasp-TAGS [4] distills a privileged downstream critic into a lightweight selector. These papers establish strong alternatives to maintaining an explicit grip forecast. A placement-aware ranking result alone does not resolve the design choice.

| Method | Signal used to judge a grasp | Test it motivates |
|---|---|---|
| Zhao et al. [1], §§3.2–3.4 | Specified displacement and insertion quality | Predict camera-derived offset and depth from the same archive. |
| Pick2Place [2], method | Object-centric placement and grasp constraints | Use calibrated clearance or relative geometry. |
| Liu et al. [3], §§III–V | Execution-aware ranking of admitted candidates | Separate the candidate ceiling from the ranker. |
| Grasp-TAGS [4], §IV-D | Distilled target-conditioned utility | Give a direct student the same revised teacher and examples. |

*Table 4. Each alternative is a concrete mechanism. The proposed local controls adapt its central idea to the rack sensors and data budget.*

**Implication for ReviseWAM.** The most defensible comparison asks what it buys to forecast a reusable hold when another student can predict the teacher’s final score in a single step.

<!-- page: s2-2 -->

<a id="s2-2"></a>

### 2.2 Combining separately learned skills

**Verified · Proposed**

Deep Affordance Foresight [5] learns dynamics that preserve what future skills can do. STAP [6] uses skill-specific dynamics and value functions to coordinate separately learned policies. Both make a future skill’s feasibility relevant to an earlier decision. They therefore narrow the question to the mechanism by which a new distinction enters an existing transition model.

Sequential Dexterity [7, §4.2] learns a transition feasibility function from a history near a skill boundary and uses it to fine-tune earlier policies. This is a particularly close example of changing what happens upstream when a later skill is difficult. ReviseWAM holds the actual motor routines fixed. Its intervention concerns the model and the grasp selected from the same bank.

#### Independent datasets do not settle novelty

Singh et al. [8] connect prior experience to new tasks through offline value propagation. Actionable Models [9, §4.2] exploit goal relabeling and chaining across episodes. Both can recover value from disconnected data where the states and coverage permit the connection. ReviseWAM instead uses a shared observation interface. A separately learned function of wrist RGB and finger readings becomes a target on the old trajectory.

| Mechanism | What crosses the skill boundary | Main assumption |
|---|---|---|
| Future affordances [5] | Predicted skill feasibility | Training covers useful skill sequences. |
| Composed skill values [6] | Success values at predicted states | The predicted successor is within support for the next evaluator. |
| Transition feasibility [7] | A signal for earlier policy improvement | Earlier policy updates are possible. |
| Offline chaining [8, 9] | Goal-directed value across trajectories | Old and new data connect in a suitable state space. |
| ReviseWAM | A learned hold target applied to earlier observations | The prepared-hold reader remains meaningful after free pickup. |

*Table 5. Different methods depend on different kinds of overlap. ReviseWAM shifts the burden to the comparability of handoff observations.*

A strong challenge is a frozen, expressive base model with a placement head. If it succeeds with matched supervision, the new scene may have changed only the interpretation of an existing state. The case for revising upstream targets would then require another constraint.

<!-- page: s2-3 -->

<a id="s2-3"></a>

### 2.3 Where prediction targets come from

**Verified · Proposed**

Value-driven Hindsight Modelling [10, §§3.1, 3.3] learns future features that inform a value estimate and predicts them from current information. PlanWAM [11, §§3.3–3.5] trains a planning-shaped representation with future observations and distills it into a history-conditioned predictor for driving. Both challenge the claim that learning a useful future representation and forecasting it earlier is by itself a new learning principle.

#### Outcome relevance and predictability can diverge

Veeriah et al. [12] use meta-gradients to discover predictive questions that help a primary learning task. Kearney et al. [13] connect learned predictions directly to decision making in a stream of experience. Their treatment of utility makes a difficult case for any manually chosen feature family. It is possible to learn what to predict without the specific placement supervision used here.

Hindsight Experience Replay [14] changes which achieved goal an old trajectory is trained to reach. The rack protocol makes a different use of hindsight. An old wrist frame supplies a newly learned target for the hold actually observed. It cannot reveal how that old episode would have seated in a rack that was absent.

| Comparison | Learned from the future | What is available earlier |
|---|---|---|
| Hindsight modelling [10] | A return-relevant feature | A prediction of that feature |
| PlanWAM [11] | Planning-shaped future tokens | History-conditioned latent predictions |
| Question discovery [12, 13] | Targets optimized for downstream learning or use | Estimated answers |
| Hindsight replay [14] | Achieved goals used for relabeling | A goal-conditioned policy or value |
| ReviseWAM | A placement-trained function evaluated on old holds | A candidate-specific forecast before pickup |

*Table 6. All five reuse information acquired after an action. The source and timing of supervision differ.*

**The narrower opportunity** is to teach a reader on a second collection, return to fixed upstream data gathered without the new constraint, and demonstrate a better first decision without collecting new upstream training examples. That protocol separates acquisition of the new target from the records used to forecast it.

<!-- page: s2-4 -->

<a id="s2-4"></a>

### 2.4 Attributing a later failure to an earlier decision

**Verified · Proposed**

Jonsson and Barto [15] already tested state distinctions for temporally extended options using stored transitions. SkillWrapper [16] and ReSYNC [17] revisit the representation itself through symbolic invention or failure-recovery experience. They establish that an agent can use inconsistent outcomes to refine abstractions for planning. A useful difference here would be the requirement that a proposed distinction also be visible in the old archive and predictable before a new action.

#### The plug-insertion example is direct prior art

ReTrace [18, Fig. 1 and §3] explicitly traces an insertion collision back to a successful but unsuitable earlier grasp. It refines candidate corrections through experience memory. GTP-FA [19, §§4.2–4.4] assigns weakly supervised failure modes and routes optimization between grasping and planning. Both already address downstream failures that motivate an upstream change.

| Explanation for a failed placement | Minimal response | Evidence still required |
|---|---|---|
| The current fixture view is misread | Repair the fixture encoder or scorer | The same old grip codes now suffice on fresh fixtures. |
| The delivered hold was mispredicted | Repair its transition forecast | Substituting the observed code rescues ranking repeatedly. |
| The hold representation merges consequential differences | Learn an extra measurable feature | Richer observed evidence helps a matched scorer and can be forecast. |
| No offered grasp works reliably | Inspect candidate coverage and execution | Repeat the alternatives before assigning a prediction error. |

*Table 7. These are competing explanations proposed for diagnosis. The [offline selector](#s21-12) screens a bounded set. Causal attribution remains open.*

**A correction to the earlier review.** The +31.3 and +54.0 percentage-point PPO and BC gains in GTP-FA v1 refer to the original policy, arm 00. Arm 11 is the naive joint update. The revised paper gives +31.5 and +54.1 against 00 [19, Table 1]. A comparison against an unchanged system and a comparison against joint optimization answer different questions. The same distinction applies to the original and repaired ReviseWAM bundles.

<!-- page: s2-5 -->

<a id="s2-5"></a>

### 2.5 Consequences, scores and decisions

**Verified · Proposed**

Wei et al. [20] distinguish preserving physical mechanisms, candidate costs and the selected decision. The Value Equivalence Principle [21] explains why agreement on relevant value computations can be sufficient. VaGraM [22] puts this intuition into model training by weighting prediction errors according to value gradients. Together they suggest that measuring grip reconstruction alone cannot settle the robotics claim.

For example, a function that maps every score above 0.5 to a value near one can preserve the winner while damaging the interpretation of its confidence. A model can also be accurate on many easily rejected grasps while misordering the two that matter. These cases need separate measurements.

| Claim | Appropriate readout | Failure it would otherwise miss |
|---|---|---|
| The forecast responds to the command | Within-start change across alternatives | Copying the current observation |
| It attributes the outcome to the right command | Signed ordering on executed discordant pairs | A large response in the wrong direction |
| It chooses well | First-pass seating and paired losses | Good average discrimination with poor top choice |
| It identifies an unsuitable set | Selected-score reliability and all-failed cases | Confident selection when every alternative fails |

*Table 8. A test becomes more informative when it uses executed alternatives from the same start.*

Strohm et al. [23] study when low action sensitivity warns that a model is hard to plan with. Ansari et al. [24] compare obstructing and harmless edits, and Zhou et al. [25] examine whether a predicted consequence belongs to the right action. A useful pre-deployment probe therefore needs both a positive response and an invariant control. [Section 4.5](#s4-5) applies that logic to actual fixture crops.

CureWM [26, Table 5] reports a value gap of 0.124 versus 0.014 for two matched-count failure sources on its LIBERO evaluation. FACT [27] separates learning from failure outcomes from copying failed behavior. Neither result measures ReviseWAM grasp success. UNISafe [28] also makes the exchangeability assumption behind calibration explicit. A threshold learned on Fixture A alone has no automatic guarantee on a shifted fixture.

<!-- page: s2-6 -->

<a id="s2-6"></a>

### 2.6 What transfers from other world models?

**Verified · Proposed**

DINO-WM [29] predicts visual features under actions. HWM [30] decomposes planning across time scales. VQ-WM [31] combines quantized states, a controller-dependent distance and discrete search. They address a real difficulty of long-horizon control. The present rack task fixes the GRASP → CARRY → PLACE sequence and enumerates three scalar offsets. Changing that action space would change the scientific comparison.

ReWAM [32] studies how action learning shapes a representation. HiTac-WAM [33] forecasts tactile quantities and verifies the chosen execution against its forecast. ForceWAM [34] learns from demonstrations and play to separate desirable futures from action-conditioned contact responses. Utility-WAM [35] tests whether generating a visual future changes an action beneficially. Their transferable idea is to ask which prediction changes the decision, under which observation contract.

| Design axis | What can be adapted now | What would require another system |
|---|---|---|
| Temporal hierarchy [29–31] | Compare predicted and observed states at a fixed boundary | Learning a code graph, subgoal planner or new controller |
| Representation shaping [32] | Control which losses update the reader | Transplanting a pretrained video architecture |
| Tactile and force forecasting [33, 34] | Compare the expected hold to the measured hold | Wrench feedback, tactile sensing or learned compliance |
| Conditional computation [35] | Ask when an additional prediction changes ranking | Savings from skipping a video generator absent here |

*Table 9. Transfer the experimentally relevant question together with the test needed to answer it.*

#### The precise novelty hypothesis

Among the studies inspected, the closest mechanisms occur in different combinations. The question worth testing is whether a placement-trained measurement can revise an earlier, action-conditioned forecast by reusing an independent archive, then improve actual first choices over direct scoring, specified geometry and a repaired scorer using the original state. Finding no exact match in this search cannot establish priority.

The next sections separate that hypothesis into an implemented mechanism, evidence about its decisions and a proposed method for learning when another detail is necessary.

<!-- page: s3 -->

<a id="s3"></a>

## 3 Existing ReviseWAM architecture

**Verified**

ReviseWAM uses two views of the same boundary. At training time, a reader sees how the object actually arrived. Before pickup, a forecaster must estimate that reading separately for each possible command. A common seating scorer can therefore be used at two different times. This gives the system a way to check whether the error arose before or after the hold was observed.

![The three stages of learning and the decision made before pickup](reports/ReviseWAM-2026-12-12/figures/method.svg)

*Figure 2. Solid paths show executed observations or model computations. The dashed path supplies training targets. Each candidate retains its own forecast and score until selection. The motor routines receive the winning command. Sources S2–S6.*

#### What “revision” changes in the actual model

The original transport model remains intact during the repair. Training adds a parallel path that sees the original pickup images and the base model’s predicted lift state. This is important for interpretation. The adapter can extract visual information that the frozen transport state discarded. It can also learn to bypass some base features. Improvement alone does not establish that the old latent dynamics were indispensable.

The rack implementation uses **1,495,071 parameters** across five modules in the primary model. This count includes the training-time reader and auxiliary heads, and excludes separate controls. The pre-pickup decision does not run the reader on the future. No pretrained visual foundation model is loaded by this path. See [§5](#s5) for the proposed integration.

<!-- page: s3-1 -->

<a id="s3-1"></a>

### 3.1 Two training pools and a shared handoff

**Verified**

**Pool A** records pickup and transport without the receiving rack. The tab may move relative to the jaws during a light-close slide. **Pool B** records placement practice on Fixture A. A preparation routine physically picks and transports the tab into a selected hold before PLACE. The downstream learner receives the handoff and destination observations. “Pickup-free” describes the learner’s inputs. The simulator still executes the preparation.

| Training source | Records | Seated / missed | Role in a v3 batch |
|---|---:|---:|---:|
| Original Fixture A | 96 | 32 / 64 | 6 draws |
| Known 24/35 mm guide settings | 64 | 32 / 32 | 3 draws |
| Extreme prepared holds | 32 | 0 / 32 | 3 draws |
| Deeper prepared grasps | 32 | 17 / 15 | 4 draws |
| **Total downstream training** | **224** | **81 / 143** | **16 draws** |

*Table 10. Counts from the published split IDs joined to the blind labels. Sampling is stratified with replacement. Development comprises 48 original, 32 nominal four-hold and 16 deep examples. Source S2.*

Pool A contains ten sessions. Eight supply 144 training examples and two supply 36 development examples. Its 180 records include the three grasp commands, two destinations and free, near-stop and far-stop conditions. Lift and arrival flags come from encoders. There is no rack-seating label on an old pickup. The original Pool B split uses four training sessions and two development sessions.

#### Sensor contract

Images are 1280 × 960 before cropping. RGB crops are area-resized to 128 × 128, arranged channel-first and scaled to [0, 1]. The pickup crop spans pixels (260,260) to (620,620). The start wrist crop uses fractional bounds (0.15,0.30) to (0.85,0.90). The later hand crop uses (0.30,0.32) to (0.70,0.56) to keep the rack out of view.

A calibrated perspective transform around the commanded goal extracts a 384 × 256 nest image over a 160 × 104 mm patch at height 8.5 mm, then resizes it. This uses known camera geometry. Numeric stop gaps, guide settings, hand offsets, depth estimates, trial IDs and terminal verdicts are excluded from the primary decision tensors.

<!-- page: s3-2 -->

<a id="s3-2"></a>

### 3.2 The two-step transport model

**Verified · Observed limitation**

Let $x$ denote pickup workspace and wrist RGB, nine joint readings and a three-coordinate tip position from forward kinematics. Let $u$ be the grasp offset divided by 32 mm and $g$ the commanded destination $(x_g,y_g,\theta_g)$. The base encoder and transitions produce 64-dimensional states.

$$z_0=E_0(x),\quad \hat z_L=F_G(z_0,u),\quad \hat z_A=F_C(\hat z_L,g).$$

Here $L$ marks lift and $A$ marks arrival. Each transition is a two-hidden-layer network of width 128 with layer normalization, SiLU and 0.05 dropout. SimNorm applies softmax to each group of eight coordinates, following the normalization used in TD-MPC2 [36]. This path predicts at skill boundaries. It does not run the earlier cube experiment’s TD-MPC2 planner.

#### The visual stem

Four stride-two 3 × 3 convolutions produce 32, 64, 96 and 128 channels. A CoordConv-style branch [37] appends normalized coordinates, projects to 24 maps and pools to a 4 × 4 grid. Another branch obtains 24 pairs of spatial soft-argmax coordinates. The combined 432 values feed a linear projection, layer normalization and SiLU. Each base image stem outputs 48 features.

#### Objective and a checkpoint finding

Let $D$ be mean squared error, $B$ binary cross-entropy on logits, $t$ the arrival tip, $w$ the finger gap and $y_L,y_A$ the encoder flags. $z_L,z_A$ encode recorded lift and arrival observations. The operator $\mathrm{sg}$ stops the gradient.

$$\mathcal L_0=D(\hat z_L,\mathrm{sg}(z_L))+D(\hat z_A,\mathrm{sg}(z_A))+B_L+B_A+10D(\hat t,t)+10D(\hat w,w).$$

The two classification terms use the respective flags. AdamW runs for 35 epochs at 0.001. Checkpoint selection minimizes the sum of both latent errors, 0.01 times mean tip error in mm and arrival Brier score.

**Observed limitation.** The separate lift and arrival fusion layers occur only on detached target paths in this stage. All six parameter tensors in each match same-seed initialization in all three base checkpoints. Shared image stems and both transitions changed. The target features can still change through those stems. Sources S3 and D3. **Proposed** · Test trained fusion as a stronger base-state comparator.

<!-- page: s3-3 -->

<a id="s3-3"></a>

### 3.3 The hand, destination and seating scorer

**Verified**

The arrival reader $R$ receives one hand-focused wrist image $I_h$ and four consecutive finger readings $f$. Each tick supplies left position, right position and their sum. A 48-dimensional visual feature joins a 12-to-24 finger projection. A width-64 head produces a four-dimensional, layer-normalized continuous code $c$. The fixture encoder $V$ maps the requested nest image $I_n$ to 32 values $v$.

$$c=R(I_h,f),\qquad v=V(I_n),\qquad m=(W_c c+b_c)\odot(W_v v+b_v).$$

The two affine projections have width 32. Elementwise multiplication gives the interaction $m$. The scorer combines a 68-input multilayer network of width 96 with a direct compatibility term.

$$Q(c,v)=\mathrm{MLP}([c,v,m])+\frac{\sum_{j=1}^{32}m_j}{\sqrt{32}},\qquad p_S=\sigma(Q(c,v)).$$

The saved configuration disables the optional arrival-state input. Neither the requested grasp offset nor the nominal preparation depth enters $R$. The four axes carry no prescribed unit or fixed interpretation across seeds.

#### The loss used in the v3 joint arm

Two augmented views yield $(c_1,v_1)$ and $(c_2,v_2)$. Let $H_i$ sum the two encodings’ mean positive standard-deviation shortfalls below 0.5. Let $C_1$ sum their squared off-diagonal covariance penalties, averaged over each matrix with its diagonal zeroed. Let $I$ be the sum of grip and fixture view-to-view MSE. The code adapts VICReg [38].

$$\mathcal L_B=B(Q(c_1,v_1),y_S)+0.25H_1+0.10C_1+0.75(I+0.5H_2).$$

$y_S$ is the blind visual seating label. The wrist augmentation changes brightness and translates by up to three pixels. The nest augmentation also changes channel gains and scale. The objective discourages constant codes while retaining outcome information. It does not force the code to encode motion relative to the jaws.

The original reader trains for 50 effective epochs (45 requested, with a floor of 300 steps over six batches per epoch). AdamW starts at 0.0015 with cosine decay. Its clipped negative-to-positive weight is 2. The joint v3 repair uses unweighted cross-entropy with stratified batches. This distinction affects how probability-like scores should be interpreted. Source S4.

<!-- page: s3-4 -->

<a id="s3-4"></a>

### 3.4 Re-reading earlier pickups

**Verified**

An old tabletop recording reveals two facts the robot could not know when choosing the grasp. It shows the grip immediately after lift and again after transport. Once the placement reader is frozen, the training pipeline can compute both labels without replaying physics.

$$c_L^*=R(I_L,f_L),\qquad c_A^*=R(I_A,f_A).$$

$I_L,I_A$ are the corresponding hand crops. The lift record has one finger vector, tiled four times. Arrival uses four measured ticks. The early code is therefore an auxiliary application of an arrival-trained reader to another observation distribution. It is not an independently verified lift measurement.

#### Candidate-specific transition

A pickup image stem of width 48, a wrist stem of width 32 and nine joints feed a 48-value hidden state $h_0$. The adapter $G$ takes a residual grasp step, predicts a lift code and uses the base model’s **predicted** lift state for its carry step.

$$h_L=h_0+G_G(h_0,z_0,u),\quad \hat c_L=P_L(h_L),\quad \hat c_A=G_C(h_L,\hat z_L,g).$$

An auxiliary carry head $G_O$ uses an observed lift code and lift state. Define $\tilde c_A=\mathrm{LN}(c_L^*+G_O(c_L^*,z_L,g))$, where LN is layer normalization. The regression distance combines mean squared error with a cosine penalty.

$$d(p,q)=\mathrm{MSE}(p,q)+0.5(1-\cos(p,q)).$$

$$\mathcal L_G=d(\hat c_A,c_A^*)+0.25d(\hat c_L,c_L^*)+0.50d(\tilde c_A,c_A^*).$$

Only $G$ trains here. The observed-lift path supplies training and diagnostic evidence. Deployment uses $\hat c_A$ from the pre-contact path. Source S5.

#### Why the same archive has to be read again

Changing $R$ changes the coordinates of its targets. Feeding an old $G$ into a new $Q$ can silently mix incompatible representations. The saved v3 adapter binds its reader checkpoint and original model by hash. The frozen-reader arm instead preserves the compatible v2 pair. A meaningful comparison keeps these pairings intact.

<!-- page: s3-5 -->

<a id="s3-5"></a>

### 3.5 A decision traced from input to outcome

**Verified**

The two scenes below share the close pickup stop, reset block 0, the right destination and a +32 mm lip. The guides trade their inward and outward positions. The code evaluates each candidate separately. Its decision is the offset with the largest transport-weighted seating score.

$$S(u)=p_L(u)\,p_A(u)\,\sigma\!\left(Q(\hat c_A(u),V(I_n))\right),\qquad u^*=\arg\max_u S(u).$$

The three candidates correspond to −12, +12 and +32 mm. $p_L,p_A$ are the base lift and arrival outputs. The product is a ranking rule. The data do not establish a calibrated joint probability or conditional independence.

![Two actual nest crops with the inward guide on opposite ends](reports/ReviseWAM-2026-12-12/figures/nests.svg)

*Figure 3. OI has the positive end inward. IO has the negative end inward. The brass obstruction stays at the same longitudinal location. Sources S1 and S7.*

| Nest | Command | Transport | Seat score | Weighted score | Blind outcome |
|---|---:|---:|---:|---:|---|
| OI | −12 | 0.8904 | 0.0036 | 0.0032 | Missed |
| OI | **+12** | 0.8903 | 0.9967 | **0.8874** | Seated |
| OI | +32 | 0.8901 | 0.0117 | 0.0104 | Missed |
| IO | −12 | 0.8904 | 0.0158 | 0.0141 | Missed |
| IO | +12 | 0.8903 | 0.0675 | 0.0601 | Missed |
| IO | **+32** | 0.8901 | 0.9932 | **0.8841** | Seated |

*Table 11. Seed 0. Transport and seating columns use CPU replay. Weighted scores use the original decision files. Scene identifiers begin b9bb026e and e8d76e9b.*

For +12 mm, the forecast on OI is approximately (−1.282, −0.191, 1.368, 0.116). The corresponding IO forecast is nearly identical. The seating score changes by about 0.93. [Section 4.5](#s4-5) tests whether the nest crop alone suffices to switch the decision.

<!-- page: s3-6 -->

<a id="s3-6"></a>

### 3.6 Motor execution and terminal evaluation

**Verified · Observed limitation**

#### The motor routines remain fixed at evaluation

At reset, calibrated workspace and wrist RGB locate the tab by color and triangulation. A steel-body contour locates the nest. The breakaway pickup approaches the commanded offset, lightly closes to a 10.7 mm per-finger target, moves 28 mm along the negative tab axis, clamps and lifts. A close stop at 0.8 mm can change the realized hold. A far stop is 40 mm away. Free pickup has no stop.

The motion routine estimates the longitudinal correction from the lifted tab’s visible edges, hand kinematics and assumed 90 mm length and 12 mm thickness. It searches candidate depths and uses the span error to select the correction. CARRY and PLACE use this estimate. This existing geometric feedback is a strong reason to compare against an explicit geometry forecast. It also limits any claim of geometry-free execution.

PLACE descends under joint feedback. It can release when tip height is at most 24 mm, lateral deflection at most 4.5 mm and jaw gap at least 16 mm. Otherwise it withdraws retaining the tab. These are controller conditions. They do not certify a flush placement.

![The recorded perched replay alongside the separately seated archive branch](reports/ReviseWAM-2026-12-12/figures/perch.png)

*Figure 4. Left, a later video replay remained raised at the post. Right, the original archived branch was visually seated. The replay lacks the precise final pose. Source S8.*

#### The outcome is measured after withdrawal

After 45 control ticks at 30 Hz, the PhysX evaluator transforms the eight bottom vertices into world coordinates. It checks each clearance within ±1.5 mm and height spread at most 1.5 mm, footprint tolerance 0.5 mm, keyed orientation, linear speed at most 10 mm/s and angular speed at most 0.20 rad/s. The tip must be at least 90 mm up and the fingers at least 45 mm apart. A partial seat counts as failure.

The focused A audit found six seats in 18 fresh executions across commands. All six repetitions of the selected commands seated. Neither that success nor the simulator state can retrospectively certify the earlier filmed failure. Sources S6 and S8.

<!-- page: s4 -->

<a id="s4"></a>

## 4 What changed in the repair studies

**Verified · Observed limitation**

The history contains two informative stops and a change in the training distribution. Reading it as a single improvement curve would erase both the intervention and the changing evaluation cohorts.

#### Initial transfer and guide redistribution

The original model obtained a placement-reader area under the ROC curve (AUROC) of 0.967–1.000 on the original development split. On separate, sealed first-grasp tests it seated 6, 7 and 9 of 16 B scenes and zero of six C scenes. Both use blind RGB. A later offline replay of v3 on these same small archives scored 10/16 on B and 5/6 on C for each seed. The latter choices were retrospective. Source S9.

The team moved the two guide ends independently. OI uses absolute magnitudes 35/24 mm and IO uses 24/35 mm on the negative and positive ends. At a +32 mm lip, the reversal occurred in three of four confirmation blocks. In development at 25/34 mm, the required physical reversal occurred in zero of four blocks. The geometry-disjoint run stopped before fitting. Its locked 27/32 mm result cannot be inferred.

#### Return to a verified geometry

At 24/35 mm, freezing the base, reader and forecaster while updating V and Q restored the correct joint ordering for seven of eight locked blocks. All seven physically supported reversals were captured. The original and original-data-only controls each achieved zero of eight. Yet fresh first-pass choices seated 6, 6 and 10 of 12 scenes, while constant +12 seated eight. A model that reads a delivered hold well can still select a poor pickup. Source S7.

| Diagnostic stage | Specific evidence | Decision taken |
|---|---|---|
| Repair v1 | Eight smoke trials. Both +4 and +8 seated in both guide settings. | Stop. Neither intermediate hold yielded the required contrast. |
| Repair v2 | Added 32 extreme holds. All 24 selections seated per seed. Two seeds barely separated a failed alternative. | Investigate support for a lower-in-finger grasp. |
| Repair v3 | Added 32 deep training holds plus 16 deep development holds. | Refit the reader and scorer, then forecast the updated code from old pickups. |

*Table 12. These stages change practice coverage. They are not controller robustness trials. Sources S7 and S10.*

<!-- page: s4-1 -->

<a id="s4-1"></a>

### 4.1 Fitting v3 and selecting its checkpoints

**Verified**

With a close pickup stop, the +32 mm command delivered a grip unlike the original prepared examples. At OI close, two v2 seeds gave missed +32 branches seating scores near one. Replacing the forecast by the observed grip left the small margins in place. That localized the issue to the observation and scoring path, while leaving its exact cause unresolved.

#### Change one part of the practice distribution

The v3 smoke test crossed 16.5, 17.5 and 18.5 mm preparation heights with ±12 mm holds and both guide settings. All three heights qualified. The prescribed closest match to −11.5 mm mean RGB-estimated depth selected **17.5 mm**, with mean depth −11.11 mm. The 12 smoke trials were excluded from model splits. Preparation height and measured depth informed acquisition. Neither is a neural input.

The joint arm starts from the original bundle and trains R, V and Q. Its control starts from the v2 reader and head, freezes that reader and updates V and Q. Both use the same draws and 600 AdamW steps at 0.0003 with weight decay 0.0001. Evaluate every 50 updates, including step zero. Rank by total passing nominal and deep blocks, then mean Brier across old, nominal and deep data, then earlier step.

| Seed | Selected step | Nominal / deep blocks | Old Brier | Arrival cosine | Arrival MSE |
|---|---:|---:|---:|---:|---:|
| 0 | 600 | 4/4 · 3/4 | 0.00028 | 0.99859 | 0.00365 |
| 1 | 600 | 4/4 · 3/4 | 0.00884 | 0.99848 | 0.00346 |
| 2 | 550 | 4/4 · 3/4 | 0.00369 | 0.99799 | 0.00453 |

*Table 13. The first four columns concern the placement stage. The final two measure forecasting against R on the 36 held-out tabletop records. Source S10.*

For the joint arm, a fresh G trains for 45 epochs with batch size 16, AdamW at 0.001 and weight decay 0.0001. It selects minimum development arrival MSE. Base and reader tensor hashes remain fixed. The old 144 training records suffice for this fit. High cosine similarity is internal agreement with the learned teacher. It is neither a measurement in millimeters nor an end-to-end success rate.

<!-- page: s4-2 -->

<a id="s4-2"></a>

### 4.2 Three evaluation cohorts

**Verified**

The study recorded one start for scoring, sealed the choices, and executed each candidate from a corresponding reset. Seeds and methods share physical outcomes. Each count below is the number of scenes where the selected command seated. The ceiling is the number with any seated command.

![Seated first choices versus a fixed positive offset and the executed ceiling](reports/ReviseWAM-2026-12-12/figures/panels.svg)

*Figure 5. A uses blind RGB, B and C use terminal PhysX. The shared ceiling is specific to three executed alternatives. It is not an estimate of the best physically possible controller. Sources S7, S9 and S11.*

| Policy or comparator | A · 24 scenes | B · 32 scenes | C · 18 scenes |
|---|---:|---:|---:|
| Original revision | 8 / 8 / 8 | 12 / 16 / 20 | 1 / 1 / 1 |
| Direct RGB, original teacher | — | 10 / 10 / 10 | 1 / 1 / 1 |
| Joint fine-tune, original data | — | 20 / 19 / 20 | 1 / 3 / 14 |
| v2 | 24 / 24 / 24 | 24 / 24 / 24 | 8 / 3 / 14 |
| **v3** | **24 / 24 / 24** | **24 / 24 / 24** | **14 / 14 / 14** |
| Gap-aware image rule | — | 24 | 1 |

*Table 14. Triples are seeds 0, 1 and 2. A dash means the fresh cohort lacks that published comparison.*

**A** has four reset blocks crossed with six conditions. All three v3 seeds clear the prescribed selection and margin checks. **B** has four blocks crossed with eight cells. The frozen model passes the transfer criteria. The calibrated RGB rule chooses the same command on all 32 starts. **C** has six blocks crossed with three pickup conditions. Its prespecified error failed to recur. The team stopped before adaptation.

<!-- page: s4-3 -->

<a id="s4-3"></a>

### 4.3 Limits of the transfer evidence

**Verified · Observed limitation**

#### On A, v3 improves the scores of alternatives

On the same 24 A starts, v2 and v3 each made 24 successful choices per seed. The primary difference was separation. For a selected command, the study subtracts the highest weighted score of a missed branch. At OI close, the median margins changed from **0.005 / 0.866 / 0.014** to **0.878 / 0.870 / 0.683**. The threshold was 0.25. The frozen-reader control achieved 0.155 / 0.876 / 0.844. The test also required at least 20 seats, at least three per cell, wins over fixed +12 and the earlier V/Q repair, and sufficient pooled IO free/far margin.

#### On B, a simple rule is a serious competitor

B changes the rack footprint from 132 × 69 to 142 × 78 mm and moves the symmetric guide centers to ±38 mm. It preserves a 94 × 28 mm receiving opening. The rule identifies a preferred offset from the brass lip in the nest image. It estimates the visible gap to the pickup stop, approximates slip by clipping 27 minus the gap to [0,24] mm, and selects the nearest compensating command. It requires calibrated camera and color assumptions.

The frozen evaluation required at least 85% of the executed ceiling, superiority over named original controls and constants, at least a tie with joint fine-tuning, and specified Brier thresholds. The gap rule was reported separately. Matching it satisfies the recorded milestone but provides no selection advantage over that rule. Only free pickup was used on the left side. Source S11.

#### On C, the planned error disappears

C shares the −24/+35 mm guide arrangement with A’s IO condition. Its near lip has a different width and center, and the finish changes. An earlier small archive included a close-stop case where +12 seated and the chosen +32 missed. The protocol required this pattern in at least two blocks for at least two seeds.

In fresh confirmation, +12 missed in every close-stop block. Only +32 seated, in blocks 1 and 4. Four blocks had no successful alternative. No seed qualified. The remaining training, development and locked C partitions stayed reserved. This is evidence for frozen performance on the tested composition. There is no measured C repair or retention result.

<!-- page: s4-4 -->

<a id="s4-4"></a>

### 4.4 Holding the earlier grip forecast fixed

**Verified · Observed limitation**

The most informative comparison available without fitting another model uses the archived **vq-v3-frozen-r** checkpoint. It updates the fixture encoder and seating head against the expanded practice set, keeps the v2 reader and continues using the v2 forecaster. This arm was sealed on A. The following B and C results are a new retrospective application of that same checkpoint.

| Fresh cohort | Control seats by seed | v3 seats by seed | Identical choices |
|---|---:|---:|---:|
| A · sealed control | 24 / 24 / 24 | 24 / 24 / 24 | 72 of 72 |
| B · retrospective control | 24 / 24 / 24 | 24 / 24 / 24 | 96 of 96 |
| C · retrospective control | 14 / 14 / 13 | 14 / 14 / 14 | 52 of 54 |

*Table 15. Each agreement compares the same seed and scene. The 222 comparisons are repeated model readings on 74 starts. Source D1.*

The two disagreements are both seed 2, far pickup on C. On reset 1, −12 and +12 both seated. On reset 2, v3 chose the successful +12 while the control chose −12 and missed. The other seeds had no such difference. The full model changed the outcome on **one** model–scene comparison. This is too small and dependent a contrast to claim a general advantage.

#### What the control can tell us

The result narrows the claim to the **incremental v2-to-v3 update**. The control already has a learned placement-relevant reader and an earlier distilled grip forecast. It cannot test whether learning any such forecast was necessary in the first place. Also, the two arms differ in initialization, augmentation loss and which parameters train. Equal data alone do not isolate a single gradient path.

Brier scores supply a second check. On C, the control’s weighted Brier scores are 0.063 / 0.083 / 0.222, compared with 0.077 / 0.087 / 0.078 for v3. v3 is more consistent across the three seeds. The control scores better on two of them. Selecting only one summary would obscure that distinction.

**Priority for the next comparison.** Replace the old teacher in the direct baseline with the v3 teacher and match data, training budget and candidate bank. [Section 17](#s17) specifies the contrast.

<!-- page: s4-5 -->

<a id="s4-5"></a>

### 4.5 Changing only the destination image

**Verified · Observed limitation**

The archived A panel permits a controlled change to one input at inference. For a given reset and pickup condition, keep the entire vector of three predicted grips and transport weights fixed. First score the original nest. Then substitute the opposite guide layout from the same reset. As a control, substitute the same layout from the next reset in cyclic order.

![Choice changes after the opposite and same-layout nest substitutions](reports/ReviseWAM-2026-12-12/figures/swaps.svg)

*Figure 6. Each seed supplies 24 directed queries over 12 matched pairs. Both directions of the same pair share evidence. The substitute does not trigger a new execution. Source D2.*

| Model | Switched with opposite guides | Switched with same guides | Choice seated in paired opposite scene |
|---|---:|---:|---:|
| Original | 0/24 | 0/24 | 8/24 |
| v2 | 24/24 | 0/24 | 24/24 |
| Frozen-reader v3 | 24/24 | 0/24 | 24/24 |
| v3 | 24/24 | 0/24 | 24/24 |

*Table 16. Each entry holds separately for all three seeds. Seated agreement uses the already executed alternative on the paired scene.*

For v3, carrying the original command over to the opposite layout without switching agrees with a seated branch on only 2/24 directed queries per seed. This makes the input substitution more informative than simply observing that logits moved. It also shows that the effect appeared before v3.

**Inference boundary.** This identifies use of the crop at the scorer interface. It leaves open whether the network encodes clearance, memorizes two visual templates or exploits another correlated detail. The same-layout substitution tests one source of variation. It does not independently manipulate finish, viewpoint, texture and collision geometry.

<!-- page: s4-6 -->

<a id="s4-6"></a>

### 4.6 Confident choices when all grasps fail

**Verified · Observed limitation**

The B and C panels have 12 starts on which no tested grasp seated. On those starts the policy had no opportunity to improve first-pass selection within its fixed bank. It still had an opportunity to predict low feasibility. The chosen grasp often received almost the same score as a successful one.

![Selected seating scores on successful and unsuccessful B and C scenes by seed](reports/ReviseWAM-2026-12-12/figures/confidence.svg)

*Figure 7. Each point is a selected command’s seating score before multiplying by transport. Dots are horizontally located by score and offset vertically to reveal repeats. All three checkpoints read the same physical starts. Source D1.*

| Selected scores on all-failed starts | Fixture B · 8 starts | Fixture C · 4 starts |
|---|---:|---:|
| Seating output across seeds | 0.980–0.997 | 0.836–0.983 |
| Full product across seeds | 0.862–0.889 | 0.735–0.871 |

*Table 17. Confident choices when all grasps fail.*

On B, six selected failures on the left had insufficient gripper clearance under the terminal rule. The two selected failures at right/far/close and the four C failures had open jaws but failed footprint and flushness checks. The endpoint flags do not reveal the exact sequence of contacts. All 150 B/C branches passed their lift and arrival checks.

Replacing G’s forecast with R’s actual observed grip yields 22 / 24 / 22 seats on B and 14 / 14 / 14 on C. Substitution can hurt because the observed and predicted code distributions differ. An observed code is a diagnostic, not an oracle for seating.

**Observed limitation** · The system ranks well on the tested alternatives, yet high scores on failures undermine a claim of reliable absolute feasibility. The twelve starts motivate a separate test of confidence. They cannot serve as proof that a different grasp was available.

<!-- page: s5 -->

# Part II · Revised system architecture

<a id="s5"></a>

## 5 Integrated architecture and decision boundary

**Proposed · Verified**

**Proposed** · Use the same teacher, public inputs and motor routines in both arms. Freeze the students before opening a new start. Solid arrows mark the required comparison. The dashed branch can use development outcomes only.

~~~mermaid
flowchart TB
    B["Prepared placements<br/>Fit R, V and Q"] --> T["Frozen teacher<br/>Generate training targets"]
    A["Old pickup archive<br/>Starts and arrivals"] --> T
    T --> G["Fit G<br/>Predict the grip"]
    T --> D["Fit direct student<br/>Predict the score"]
    G --> M["Lock both models<br/>No further training"]
    D --> M
    M --> P["Score both arms separately<br/>on the same three offsets"]
    X["New start and nest<br/>Base transport weights"] --> P
    P --> L["Seal both choices<br/>before motion"]
    L --> E["Run shared alternatives<br/>Score after settling"]
    E -.-> H["Development only<br/>Test one revision"]
    classDef train fill:#e4f2ef,stroke:#08736a,color:#123c3b
    classDef test fill:#fff2df,stroke:#b66c2e,color:#623617
    classDef audit fill:#e8edf7,stroke:#405e89,color:#223c5c
    class B,A,T,G train
    class D,H test
    class M,P,L,E audit
~~~

*Figure 8. Training uses old records and a frozen teacher (green). The direct alternative and optional revision appear in ochre. At evaluation (blue), G’s predicted grip passes through V/Q and the direct student predicts the seat score. Both use the same transport weights. The test ends at settlement.*

**Verified** · The structured path, sensors, controller and evaluation records exist [§3](#s3). The [matched students](#s21-5) ran on [fresh simulation starts](#s21-6). [§6.1](#s6-1) shows how development errors would select among the five research branches.

<!-- page: s5-1 -->

<a id="s5-1"></a>

### 5.1 Which components belong in a run?

**Proposed**

“Required” specifies the minimum experiment for the named claim. None of the optional modules is a prerequisite for reproducing v3. Freeze the experiment definition before enabling a branch.

| Role | Required component or condition | Consequence of omission |
|---|---|---|
| Historical replay | Exact source, capture, checkpoint pairing, crop code, candidate order, score and decision seal | No reproducibility comparison. |
| Structured student | Frozen base, R/V/Q, archived reader targets, trainable G, common ranker | Cannot test advance prediction of the delivered hold. |
| Matched alternative | Direct student, identical teacher version, compatible draw schedule, access to the same public features and transport | Cannot attribute a benefit to the explicit intermediate prediction. |
| Shared evaluation | New reset blocks, all alternatives, independent settled verdict, unchanged motor library, paired counts | Cannot establish first-choice utility or opportunity. |
| Mechanism controls | Frozen R/G scorer repair, stronger old-state decoder, command-only student, geometry rule, target shuffle and targeted removals | Restrict conclusions to comparative performance. |

*Table 18. Components required to interpret each experiment.*

#### Optional branches and experimental alternatives

| Route | Activation evidence | Default and fallback |
|---|---|---|
| I1 · Multiple forecasts | Repeats support distinct outcomes conditional on inputs. | Point forecast. Defer graph search. |
| I2 · Local fixture descriptors | Errors move with meaningful guide changes. | Existing V/Q. A richer old-code head is a rival. |
| I3 · Feasibility | Complete command sets include real failures of all actions. | Report confidence alongside forced choices. |
| I4 · Error attribution | Development failures recur under verified acquisition. | Offline comparison. Retain the incumbent when ambiguous. |
| I5 · Forecast objective | Code error and decision ordering disagree. | Uniform archived loss. Test direct distillation too. |

*Table 19. Optional research branches and their fallbacks.*

The **target-discovery question** spans these components. Apply the procedure in [§15](#s15) only when existing explanations leave a measurable residual. A run may validly end with the original representation.

<!-- page: s6 -->

<a id="s6"></a>

## 6 Information flow, ownership and lifecycle

**Proposed · Verified**

#### One choice has four time boundaries

| Phase | Accessible evidence | Producer → consumer | Forbidden dependency |
|---|---|---|---|
| Fit | Training pickups and prepared placements, including historical arrivals | Dataset → teacher → students | Evaluation branches, fixture-test labels |
| Lock | Start images, robot readings, public goal and action bank | Model → immutable score receipt | Future arrival, success, physical state |
| Execute | Locked offset and live controller observations | Fixed motor routine → trace | Replacing the first choice after contact |
| Evaluate | All archived branches, settlement and provenance | Independent evaluator → paired report | Fitting from confirmation outcomes |

*Table 20. Information flow, ownership and lifecycle.*

**Verified** · The simulator can use scene parameters to build a test. The ranker sees calibrated image crops and public commands. A downstream controller can use measurements made after grasping. Its access does not imply the ranker had them. The terminal evaluator uses additional privileged geometry. See [§3.6](#s3-6).

#### Version and invalidation rules

1. Freeze the base and record its hash, seed, command normalization, camera preprocessing and goal schema. Changing them requires a new compatibility check for every dependent model.
2. If only V/Q changes, the old R/G pair can remain compatible. Invalidate all teacher score caches, direct students and score thresholds. Check code meaning and dimensions again.
3. If R changes, recompute hand labels from original arrivals. Refit G or substantiate an exact conversion. Version the direct teacher and every dependent calibration. A four-vector with the same shape is insufficient evidence of compatibility.
4. If execution or scoring changes, create a new cohort or a visibly separate re-evaluation of existing receipts. Preserve original verdicts. Each record names its controller and label protocol.

**Unresolved** · Held-out performance under a new approach path is unknown. Physical availability of an equivalent handoff must be checked before using recorded crosses as a learning signal. New sensors change the scientific question and the data budget.

<!-- page: s6-1 -->

<a id="s6-1"></a>

### 6.1 Routing a failure to the next experiment

**Proposed · Hypothesis**

Use these branches for development. With locked evidence, describe a problem and register a fresh test. Preserve a complete forced-choice report even if an optional model warns against execution.

~~~mermaid
flowchart TB
    B{"Any tested grasp<br/>seated?"}
    B -->|No| C["I3 · Check risk<br/>and action coverage"]
    B -->|Yes| D["I4 · Inspect sensors<br/>Compare observed grip"]
    D --> P["Check forecast and scorer separately"]
    P --> E["Test scorer repair<br/>with old hand code"]
    P --> H["Test forecast error<br/>with a reliable scorer"]
    E -->|Sufficient| F["I2 · Keep R and G<br/>Adapt V and Q"]
    E -->|Insufficient| G["Test a new reading<br/>on old arrivals"]
    H -->|Variable grip| I["I1 · Model several<br/>possible outcomes"]
    H -->|Wrong order| J["I5 · Preserve<br/>score differences"]
    G --> K["Require prediction<br/>and first-choice gain"]
    classDef opt fill:#e4f2ef,stroke:#08736a,color:#123c3b
    classDef gate fill:#fcf0df,stroke:#ad6630,color:#643718
    class C,D,F,I,J opt
    class B,E,H gate
~~~

*Figure 9. Proposed decision tree. The forecast branch requires positive evidence from independently checked scores. More than one explanation can survive a substitution. Unsupported or conflicting tests end in an unresolved record.*

**Hypothesis** · A staged decision can avoid unnecessary model changes. Test it against always updating V/Q, always refitting the full model and doing nothing, under equal evidence budgets. Include cases where no update is appropriate. A failure detected after execution can guide a later version only.

<!-- page: s7 -->

# Part III · Five research innovations

<a id="s7"></a>

## 7 I1 · When one grip forecast is insufficient

**Proposed · Verified · Observed limitation**

#### 1 · Original proposal

**Proposed in the supplied PDF, pp. 14–15.** *Reachability-Calibrated Dual-Resolution Consequence Quantization*. Separate a coarse, reachable contact mode from a continuous local residual. Compare finite scalar quantization and rotation-based vector quantization. Cluster by controller effort and failure cost, then let a local feedback policy compensate within the chosen cell. The inherited proposal assumed that contact sensing and a measured recovery radius already existed.

#### 2 · Research problem

The same commanded pickup can slide or stick. If two delivered grips lie on opposite sides of a clearance boundary, their average may describe a grip that seldom occurs. Is lost uncertainty large enough to change the best first action?

#### 3 · Existing evidence

**Verified** · The saved reader emits four continuous coordinates. Three commanded offsets are supplied externally. The initial 180/180 transport flags cannot separate easy from precarious grips. Grip-dependent placement reversals exist [§3.5](#s3-5). The v3 point predictor attained the measured first-choice ceiling on A, B and C [§4.2](#s4-2).

#### 4 · Limits and assumptions

**Observed limitation** · The name V/Q denotes the fixture encoder and seating scorer. It contains no codebook. There is no archived sweep mapping an initial contact perturbation to a recovery probability. Distinct resets, or disagreements among model seeds, do not establish multiple outcomes for the same observable input.

#### 5 · Revised design and rationale

Keep R, V and Q fixed. First try a two-component predictive distribution alongside a one-component fit. Average the seating predictions before ranking. This directly tests the decision cost of collapsing several possible arrivals into one. Only qualify discrete modes if the action space later supports measured transitions such as withdrawal and re-entry.

<!-- page: s7-1 -->

<a id="s7-1"></a>

### 7.1 Model and training contract

**Proposed**

#### 6 · Mathematical formulation

For query $a=(x,u,g)$, let $G(a)$ produce $K$ logits and four-vectors. Use softmax weights $\pi_k$ and means $\mu_k$. A shared positive scale $\tau$ defines a kernel around each mean on the teacher's code coordinates.

$$\mathcal L_{\rm mix}=-\frac1N\sum_i\log\sum_k\pi_{ik}\,\mathcal N(c_i^*;\mu_{ik},\tau^2 I_4).$$

$$\bar p_S(a,n)=\sum_k\pi_k\,\sigma(Q(\mu_k,V(n))),\qquad S=p_Lp_A\bar p_S.$$

The second formula approximates each component by its center. Compare it to averaging sampled scores if within-component variance changes the decision. A weighted mean of logits gives a different estimator.

#### 7 · Architecture and data flow

Preserve the pre-contact encoder and grasp transition. Branch at the arrival prediction. Predict component means with the same normalization convention as R. Pool only after applying the nonlinear scorer. Do not feed the nest into G. Cache one fixture vector per image.

#### 8 · Inputs, outputs and representations

For $B$ candidate rows, return logits $B\times K$, means $B\times K\times4$, normalized weights and a scalar per candidate. Record entropy, effective component use, top-two margin and the deterministic prediction. Component labels may exchange order between fits. Cross-seed mode IDs have no intrinsic meaning.

#### 9 · Supervision and objective

Generate $c_i^*$ from the matching, frozen reader on recorded Pool A arrivals. Optimize by log-sum-exp. Fix a scale grid on training-only grouped residuals and select using development likelihood. Preserve the same lift and observed-carry losses in all arms. Include a one-component Gaussian comparison so switching from cosine regression to likelihood is separately identifiable. No seating result on an unexecuted cross is required.

<!-- page: s7-2 -->

<a id="s7-2"></a>

### 7.2 Inference and implementation

**Proposed · Verified**

#### 10 · Inference procedure

Use the same ordered command bank for each start. Capture all three component traces before reading any arrival.

~~~text
v = V(nest)
for u in [-12, +12, +32]:
    z, pL, pA = base_rollout(start, u, goal)
    logits, means = mixture_head(start, z, u, goal)
    weights = softmax(logits)
    p = sum(weights[k] * sigmoid(Q(means[k], v)) for k in modes)
    store(u, weights, means, pL * pA * p)
seal(first_argmax(stored_scores))
~~~

Fail closed on nonfinite parameters or an inconsistent head. Never choose the mode with the highest possible seat score independently of its probability.

#### 11 · Implementation to reuse

**Verified** · In `training/world_model/models.py`, inspect `GripTransitionAdapter.rollout`, `GripReader` and `SeatingScorer`. Start with `train_grip_adapter` and `_eval_adapter` in `train.py`. Use the pre-contact path of `score_sensors` in S11 to verify parity before changing the head.

#### 12 · New implementation

**Proposed** · Add `forecast_distribution.py` under the new package in [§14](#s14). Implement the head, stable loss, component diagnostics and expected-score reducer. Test that $K=1$ with an imported deterministic forecast exactly preserves choices. Permuting the component dimension must leave the score invariant.

#### 13 · Dependencies

No other branch is required. I4 can identify forecast-sensitive errors. I3 may later consume distributional entropy, but it must not label an ensemble of seeds as repeated physical outcomes. Keep I5 disabled in the first comparison.

#### 14 · Cost and scaling

For $U=3$ commands, evaluate $UK$ scorer rows and store $5UK$ raw head scalars per start. At $K=2$ this is six score rows and 30 scalars before derived quantities. $J$ samples per component raise scorer rows to $UKJ$. The shared visual backbone need only be encoded once where exact parity is established.

<!-- page: s7-3 -->

<a id="s7-3"></a>

### 7.3 Validation and scientific claim

**Proposed · Hypothesis**

#### 15 · Baselines, ablations and experiments

**Qualification** · On development, repeat matched starts and commands with a controlled distribution of nuisance perturbations. Record initial image distance, observed grip, controller and verdict. Estimate whether variation remains after conditioning on the visible stop, command and side. A single fitted component separating near and far stops can reflect a missing input.

| Arm | What the contrast isolates |
|---|---|
| Archived point G and a wider point G | Capacity and teacher agreement |
| One Gaussian and two fixed-scale components | Multiple centers under the same likelihood |
| Score of averaged code vs average of scores | Effect of the seating nonlinearity |
| Equal weights and shuffled mixture logits | Whether conditional probabilities matter |

*Table 21. I1 · validation and scientific claim.*

Report grouped negative log likelihood, component occupancy, selected success, paired regret, Brier error and elapsed time. Compare across unseen sessions with the same teacher. Inspect collapse separately for each seed.

#### 16 · Success, failure and alternatives

Advance only if multiple centers recur in independent groups, improve held-out predictive fit and deliver the predeclared decision or calibration gain at matched cost [§17.2](#s17-2). A likelihood gain without a decision gain supports a density model only. If a richer deterministic encoder resolves the problem, keep it.

**Unresolved** · A later discrete graph would need directed edges. For each edge measure attempted traversals, success, duration and failures under the same controller. Reject a cell when nearby points require incompatible continuations. Without such data, retain continuous forecasts.

#### 17 · Scientific contribution and novelty

**Hypothesis** · Uncertainty about the delivered hand state can change a choice *before* contact with a new rack. Quantization and reachability already have close precedents [31, 39, 40]. The defensible result here would show exactly when collapsing uncertainty alters downstream utility and how an old arrival archive can correct that error. No claim of a discovered contact topology is justified.

<!-- page: s8 -->

<a id="s8"></a>

## 8 I2 · Which part of the fixture matters?

**Proposed · Verified · Observed limitation**

#### 1 · Original proposal

**Proposed in the supplied PDF, pp. 16–17.** *Asymmetric Contact-Grounded and Fixture-Addressable Scene Representation Shaping*. Combine calibrated multi-layer visual features, addressable object and guide slots, task-specific gradient routing, inverse dynamics and an information bottleneck. Mask selected slots and probe sensitivity to commands before executing. The aim was to separate relational clearance from fixture identity.

#### 2 · Research problem

A new guide may change how an already predictable grip should be judged. Learning a new grip representation is unnecessary if a better destination model can expose that constraint. Conversely, a crop-sensitive score can respond to finish, location or background without understanding the guide.

#### 3 · Existing evidence

**Verified** · On A, changing only the nest crop switched every v3 choice in 24 directed substitutions per seed. The same-layout sham switched none. The earlier v2 and frozen-reader control also switched every time [§4.5](#s4-5). On B a gap-aware RGB rule tied the model. The v2 R/G pair plus repaired V/Q matched 220 of 222 v3 decisions [§4.4](#s4-4).

#### 4 · Limits and assumptions

**Observed limitation** · The substitutions reuse measured outcomes from other scenes. They isolate computational input dependence. The archive does not establish invariance to color or independence from fixture identity. The deployed model trains small visual stems. The [offline encoder study](#s21-16) tests a frozen visual backbone separately. Slot supervision and the online action audit remain absent.

#### 5 · Revised design and rationale

Keep R and G intact. Test two locally pooled end descriptors and one global descriptor against a stronger global V/Q. Use calibrated crop coordinates and measured image content. A nuisance intervention should leave the preference stable, whereas moving the obstruction into a relevant clearance region should reverse it. This is also the strongest inexpensive rival to a new hand target.

<!-- page: s8-1 -->

<a id="s8-1"></a>

### 8.1 Model and training contract

**Proposed**

#### 6 · Mathematical formulation

For a feature map $F=E(n)$, pool the two canonical end regions and the whole opening. Let $v_t$ be a projection of each pool, $t\in\{-,+,0\}$. A learned selector can condition on the current hand code $c$.

$$\alpha_t=\mathrm{softmax}_t\left((Wc)^\top v_t/\sqrt d\right),\quad v(c,n)=\sum_t\alpha_t v_t.$$

For two executed, comparable holds with unequal labels at one nest, set $\delta_j=Q(c_1,v(c_1,n_j))-Q(c_2,v(c_2,n_j))$.

$$L_{\rm pair}=\mathrm{softplus}(-\mathrm{sign}(y_{1j}-y_{2j})\,\delta_j).$$

#### 7 · Architecture and data flow

Compute the spatial map before final pooling, then aggregate three regions in a consistent crop orientation. Compare fixed concatenation to conditional pooling. Fit only V/Q and its new pooling projections. The hand-side query sees detached teacher codes during placement training and G forecasts at test.

#### 8 · Inputs, outputs and representations

Retain RGB $3\times128\times128$ and the four-dimensional delivered code. Start with $d=32$ per region, three attention weights and one fused 32-vector. Align the negative and positive ends to the existing crop convention via image fixtures in unit tests. Log sensitivity under end swaps. Guide coordinates, nominal gap and layout ID may be used for evaluation strata only.

#### 9 · Supervision and objective

Use binary cross-entropy for every readable placement. Add $\lambda_p L_{\rm pair}$ on qualified flips. For verified nuisance pairs penalize the change in $\delta$ with a robust loss weighted by $\lambda_n$. Start with both weights zero, then test one at a time. Equal binary outcomes supply ordinary labels, never a zero-margin target. Inverse command prediction is optional and must survive a command-shortcut control.

<!-- page: s8-2 -->

<a id="s8-2"></a>

### 8.2 Inference and implementation

**Proposed · Verified**

#### 10 · Inference procedure

~~~text
tokens = encoder.pool_regions(nest, orientation_version)
for u in ordered_commands:
    grip, pL, pA = frozen_forecast(start, u, goal)
    attention = softmax(dot(project(grip), tokens) / sqrt(d))
    v = weighted_pool(attention, tokens)
    score[u] = pL * pA * sigmoid(Q(grip, v))
seal(scores=score, winner=first_argmax(score))
~~~

The optional nuisance check runs on copies of the same input after the decision. It cannot use future outcomes to correct the chosen offset.

#### 11 · Implementation to reuse

**Verified** · `FixtureEncoder`, `CoordConvStem`, `SeatingScorer` and `GripReader` live in S3–S4. `training/guide_reversal/model_eval.py` wraps the scoring path in `SeatingHead`. The v3 `load_prior_rvq` function shows how to verify the previous R/G pairing. D2 supplies a fixed-forecast swap test.

#### 12 · New implementation

**Proposed** · Add `fixture_regions.py` with explicit crop version, feature map tap, mask tests and a `score_from_tokens` method. The current scorer wrapper takes images. Add a distinct token interface to avoid encoding the same crop twice. Build a keyed sampler over matched physical holds. Reject pairs if the action or label alignment cannot be reconstructed.

#### 13 · Dependencies

Independent of I1. Use I4 to check whether a scorer-only correction suffices. Refit downstream targets for I5 when V/Q changes. For I1 combinations compute attention for each component before averaging scores. Do not treat the attention map as the discovered hand measurement.

#### 14 · Cost and scaling

One feature map per distinct nest. Conditional pooling costs $O(UTd)$ for $T=3$ regions and $U$ actions. With three actions and 32 features that is 288 query–token products before reduction. Enumerating $m$ holds produces at most $m(m-1)/2$ unordered pairs per compatible group. Subsample by group to avoid overweighting dense grids.

<!-- page: s8-3 -->

<a id="s8-3"></a>

### 8.3 Validation and scientific claim

**Proposed · Hypothesis**

#### 15 · Baselines, ablations and experiments

Cross two interventions on fresh blocks. Move a relevant guide while preserving the intended grip distribution. Independently change finish or illumination while keeping geometry fixed. Add a visually similar guide motion well outside the operating clearance. Verify realized movement and effect physically. Evaluate the full command bank.

| Comparison | Diagnostic |
|---|---|
| Original V/Q, repaired V/Q and wider global encoder | Extra practice versus extra spatial structure |
| Global, two-end concatenation, conditional attention | Whether hand-dependent pooling helps |
| Pure BCE, paired loss, nuisance term | Which labels change ordering or invariance |
| One region masked or both ends exchanged | Sensitivity to local information and orientation |
| RGB geometry rule and command-only ranker | Whether a simple proxy already suffices |

*Table 22. I2 · validation and scientific claim.*

Count both-correct reversals, unnecessary switches, success and calibration by side and layout. Hold out entire guide families. Use the same R/G, public inputs and training records in the main causal comparison.

#### 16 · Success, failure and alternatives

Require the registered improvement over the strongest equal-data global scorer on qualifying interventions, with stable old-task performance and no excess nuisance switching. If the old-state scorer suffices, close the hand-target question for that shift. If a gain vanishes when backgrounds change, inspect crop registration and shortcuts.

**Unresolved** · A crop transform may entangle goal orientation and guide location. Qualify its sign with a physically identified test pair before fitting. If the end regions do not resolve the relevant feature, change visual resolution as a separately costed control.

#### 17 · Scientific contribution and novelty

**Hypothesis** · Separating fixture adaptation from changes to the delivered-state predictor can identify when an old skill remains sufficient. Object addressing, gradient routing and masking have prior art [32, 41, 42]. The useful evidence would be a controlled distinction between a clearance-sensitive fixture update and a genuinely missing hand measurement.

<!-- page: s9 -->

<a id="s9"></a>

## 9 I3 · Recognizing when every offered grasp fails

**Proposed · Verified · Observed limitation**

#### 1 · Original proposal

**Proposed in the supplied PDF, pp. 17–18.** *Counterfactual-Twin Settling and Conformal Epistemic Consequence Auditor*. Collect controlled success/failure pairs across depth, tilt, guide and release perturbations. Predict contact support, post-release motion and seat validity in order. Use an ensemble and a split-conformal threshold to reject unsupported cases. The original proposal tied the design to specific counts of occlusions and bounce errors.

#### 2 · Research problem

A ranking can be optimal among available actions while every command is physically unsuccessful. Can a model recognize this condition before pickup, and what measurements are needed for claims about settling?

#### 3 · Existing evidence

**Verified** · The 32 B and 18 C starts include eight and four all-failed sets respectively. Their selected v3 seat outputs reach 0.997 on B and 0.983 on C [§4.6](#s4-6). B/C branch outcomes were evaluated after withdrawal. A separate 18-execution terminal audit recorded six seats. A later video and a previously seated archive branch diverge [§3.6](#s3-6).

#### 4 · Limits and assumptions

**Observed limitation** · Final geometry can reveal a partial seat or insufficient gripper clearance. It cannot identify a transient wrench history. The alleged 17 annotated error causes lack supporting receipts. Isolated prepared placements do not label the outcome of a full pickup candidate set. Using B/C test labels to train a detector would spend the test.

#### 5 · Revised design and rationale

First measure forced-choice reliability and a separate warning about the command set. Collect disjoint grouped development and calibration trials. Compare a simple maximum-score rule with a learned set estimator. Add temporal settling heads only after time-aligned sensing is qualified. Every warning retains the original chosen action in the primary evaluation.

<!-- page: s9-1 -->

<a id="s9-1"></a>

### 9.1 Model and training contract

**Proposed**

#### 6 · Mathematical formulation

For condition $i$ let $y_{iu}$ be the settled label for each executed command. Define $b_i=\max_{u\in U} y_{iu}$ and failure event $f_i=1-b_i$. This describes the observed finite candidate set under its trial protocol.

$$r_i=1-\max_u S_i(u),\qquad \hat f_i=\sigma\!\left(H\left(\max_u\phi(w_{iu}),\frac1{|U|}\sum_u\phi(w_{iu})\right)\right).$$

$r$ is a warning score only. For the optional learned head, $w$ holds public command, predicted grip, transport and seating scores. Use the coordinatewise maximum. The set aggregation is permutation invariant.

#### 7 · Architecture and data flow

Lock the primary ranker. Fit or calibrate the detector on separate grouped data. It observes all candidate predictions, never any arrival or terminal state. A future contact-to-settling model would be a second, later decision with its own timestamps and objective. Keep the two scores in different columns.

#### 8 · Inputs, outputs and representations

Input is an ordered $U\times d$ matrix plus an explicit action mask. Output the immutable winner, optional risk, warning bit, coverage bucket and calibration version. Reject partial groups for set-label training. With only observed misses and an absent command, set status is unresolved. A known success already proves some action seated, but keep such groups out of the full-set comparison.

#### 9 · Supervision and objective

Fit binary cross-entropy to observed $f_i$ on new complete, grouped training starts. Compare with fixed $r_i$ on held-out development. Use a separate calibration split to set warning thresholds and a final independent evaluation. Terminal state labels constitute privileged training supervision if used for fitting. Keep an RGB-labelled main arm separate from any such variant. Settling delta would require both release and settled measurements.

<!-- page: s9-2 -->

<a id="s9-2"></a>

### 9.2 Inference and implementation

**Proposed · Verified**

#### 10 · Inference procedure

~~~text
u0 = locked_ranker.first_choice
require all candidate forecasts present and finite
risk = fixed_rule(scores) if use_rule else set_model(forecasts)
warn = risk > registered_threshold
record(u0, risk, warn, calibration_id)
after execution:
    if any verdict missing: mark set incomplete
    else: evaluate warning against 1 - max(verdicts)
~~~

The optional response policy needs a separate decision contract. Do not count abstentions, a second try or an alternative scripted motion as first-pass successes.

#### 11 · Implementation to reuse

**Verified** · S6 `training/fixture_seat_evaluation/terminal.py` is the endpoint authority. S11 `score_sensors` returns both seating and weighted scores. D1 `branches.csv` links physical verdicts to all commands and model seeds. The archived B/C groups are useful for report verification only.

#### 12 · New implementation

**Proposed** · Add `feasibility.py` with group coverage checks, a threshold-only baseline, invariant pooling and stratified reliability output. Partition by reset before joining model scores. Store flags for missing observations and failed preparations. For temporal research, add a separate time-synchronized capture schema and validate an event detector against annotated release frames.

#### 13 · Dependencies

It consumes the baseline unchanged. I1 can add predictive dispersion. I4 should detect impossible-in-bank starts before diagnosing a ranking fault. Any change in student or action set invalidates fitted thresholds. I2 and I5 are optional and must trigger recalibration.

#### 14 · Cost and scaling

A maximum costs $O(U)$. A width-$h$ feature projection costs $O(Udh)$ and pooled storage $O(h)$ when streamed. An ensemble of $M$ full learners multiplies model calls by $M$. The dominant collection cost is $U$ executions per complete starting condition, repeated to estimate variation. Count incomplete groups and confirmations.

<!-- page: s9-3 -->

<a id="s9-3"></a>

### 9.3 Validation and scientific claim

**Proposed · Hypothesis**

#### 15 · Baselines, ablations and experiments

Balance starts with viable and all-failed action sets during diagnostic collection, then report the real evaluation prevalence. For each perturbation vary one controllable quantity around a reference, include unchanged repeats and include same-outcome pairs. Call them matched resets unless an exact saved-state fork exists.

Compare raw seat maximum, weighted maximum, top-two gap, ensemble variance, ordinary calibration and the learned set head. Publish missed failures, unnecessary warnings on viable sets, selected misses on viable sets, branch Brier error and retained risk at a preregistered coverage. A strong set predictor can coexist with a poor ranker.

**Optional calibration** · For a threshold limiting warnings on viable starts, take the ordered risk score at rank $\lceil(n+1)(1-\alpha)\rceil$ among $n$ independent viable calibration units. If the rank exceeds $n$, use an infinite threshold. Fix the unit first, using block maxima for block-level control. This rank rule requires exchangeability with the target viable units [28]. It does not bound the chance of successful execution after acceptance.

#### 16 · Success, failure and alternatives

Advance only if the detector catches more all-failed starts at the fixed viable-retention target and transfers to fresh blocks. Publish uncertainty on both axes. If labels are too sparse for a stable threshold, keep descriptive reliability plots and collect new groups. If only later sensors help, restrict the claim to execution monitoring.

**Unresolved** · For shifted fixtures, calibration may fail. The new fixture requires its own coverage report. Recalibrating on it changes the evaluation regime.

#### 17 · Scientific contribution and novelty

**Hypothesis** · A learned test of the available choices can separate lack of opportunity from incorrect ranking. Failure pairs, outcome masking and calibrated rejection have close precedents [26, 27, 28]. A contribution would establish a measurable advantage under fixed alternatives and explicitly count interventions or abstention costs.

<!-- page: s10 -->

<a id="s10"></a>

## 10 I4 · Attributing error before revision

**Proposed · Verified · Observed limitation**

#### 1 · Original proposal

**Proposed in the supplied PDF, pp. 18–19.** *Online Forecast-Surprise Attribution Router and Null-Space Continual Revision*. Keep phase-specific forecasts during execution. Compare expected and observed contact, pose and sensor streams. Route anomalies to sensing, grasp adaptation or world-model repair. Restrict continual updates to low-rank directions of small weight energy and attempt recovery when possible.

#### 2 · Research problem

A failure can arise from bad input, a candidate set with no successful continuation, a wrong grip forecast, a misleading scorer, or a distinction lost by R. Which change is supported by evidence, and can the system retain earlier behavior?

#### 3 · Existing evidence

**Verified** · Substituting observed grip for forecast grip changed v3 seating on B from 24 per seed to 22/24/22. Earlier v2 on C changed from 8/3/14 to 14/1/14. A frozen-reader repair already accounts for nearly all v3 choices [§4.4](#s4-4). The planned C update stopped when the qualifying miss failed to recur [§4.3](#s4-3).

#### 4 · Limits and assumptions

**Observed limitation** · Observed-grip substitution can hurt. It is evidence about a model input, without identifying a physical cause. Guide reversal refers to changing the obstructing side. The recorded study supplies no live retreat router, wrench-comparison classifier or validated online low-rank repair. Updating on a new fixture ends frozen evaluation there.

#### 5 · Revised design and rationale

Start with reversible, offline comparisons. Preserve the exact incumbent. Triage physical support and input validity before proposing updates. Test an old-code scorer and same-target forecaster, then a richer measurement only when both are insufficient. Return “unresolved” when alternatives cannot be separated. No gradient is taken on a locked test incident.

<!-- page: s10-1 -->

<a id="s10-1"></a>

### 10.1 Model and training contract

**Proposed**

#### 6 · Mathematical formulation

For executed command $u$, define $s^F_u=t_u\sigma(Q(\hat c_u,v))$ and $s^O_u=t_u\sigma(Q(R(h_u),v))$ with identical transport $t_u$. On a complete group let the two winning actions be $u_F,u_O$.

$$d_{\rm sub}=y_{u_O}-y_{u_F},\quad e_G=\|\hat c_u-R(h_u)\|_2,\quad e_Q=(y_u-\sigma(Q(R(h_u),v)))^2.$$

A high $e_G$ matters when it affects a ranking. A high $e_Q$ may reflect noise, encoding gaps or scorer error. Neither constitutes a responsibility label.

#### 7 · Architecture and data flow

Join the locked forecast, observed hand and settled verdict by full identity. Produce per-command discrepancies, margins, sensor flags and $d_{\rm sub}$. Aggregate within independent blocks. For development evidence only, run predeclared alternatives on disjoint folds and recheck old-task behavior before selection.

#### 8 · Inputs, outputs and representations

Required records include model hash, controller and camera versions, seed, condition, reset, command, start digest, forecast, observed code, score, label method and missingness. Emit an incident table, competing explanations, test outcomes, selected update scope and previous version. If only the chosen action was executed, $u_O$ is unknown.

#### 9 · Supervision and objective

No learned routing labels are assumed. For each eligible action $a$ in {keep, repair V/Q, refit G, test new R}, estimate development risk and cost. Minimize

$$J(a)=L_{\rm new}(a)+\lambda \max(0,L_{\rm old}(a)-L_{\rm old}(0)-\epsilon)+\eta C(a).$$

Use block-averaged first-pass loss, fixed units for cost, an explicit retention cap and thresholds frozen on development. Near ties choose the cheaper change. A hard retention violation excludes a candidate regardless of $J$.

<!-- page: s10-2 -->

<a id="s10-2"></a>

### 10.2 Inference and implementation

**Proposed · Verified**

#### 10 · Inference procedure

~~~text
if hashes, timing or capture fail: return invalid_input
if alternatives incomplete: return partial_diagnosis
if no alternative seated: return coverage_incident
compare forecast and observed codes with fixed transport
evaluate keep, fixture_scorer_only and G_only on new development groups
if an inexpensive repair qualifies: recheck retention and stop
if independent hand evidence survives: test candidate measurement
otherwise: record unresolved and retain incumbent
~~~

Live inference still calls the last accepted ranker. This diagnostic is invoked after evidence collection. A promotion creates a new version.

#### 11 · Implementation to reuse

**Verified** · `arrival_batch`, `score_sensors` and `choices` in `training/fixture_b_zeroshot/diagnose_archived.py` implement the paired substitution. S10 has controlled frozen modules, digest checks and adapter refitting. `training/world_model/baselines.py` contains `evaluate_transport_retention`. Preserve task-level checks alongside it.

#### 12 · New implementation

**Proposed** · Add `diagnose.py` for receipts and contrasts, and `select_revision.py` for grouped candidates. Save read-only references to parent weights, explicit trainable-name lists, before/after module hashes, development counts and a rollback pointer. Test mismatched seeds, score scales, absent alternatives and scorer-only acceptance.

#### 13 · Dependencies

I3 aids the coverage branch. I2 is a candidate V/Q repair. I1 and I5 are alternatives on the forecast branch. The discovery procedure in [§15](#s15) requires its own evidence. No optional component needs to train just because a miss occurred.

#### 14 · Cost and scaling

With $N$ complete starts, $U$ actions and $M$ checkpoints, substitution adds up to $N\,U\,M$ hand reads and scorer passes. Cross-validation over $A$ repairs and $F$ folds costs up to $A\,F$ fits per seed. Reuse frozen codes only across compatible reader hashes. Save time and memory by eliminating unsupported routes before training.

<!-- page: s10-3 -->

<a id="s10-3"></a>

### 10.3 Validation and scientific claim

**Proposed · Hypothesis**

#### 15 · Baselines, ablations and experiments

Create controlled development families with a known *intervention*, without pretending the induced cause is unique. Include sensor degradation with unchanged mechanics, a visible guide edit, a stop that changes delivery, a post-contact random disturbance and an action set with no seat. Retain a no-change condition.

| Comparator | Claim under test |
|---|---|
| Keep weights and always repair V/Q | Is routing worth any complexity? |
| Always refit G or always refit the entire learner | Is selective revision cheaper or more reliable? |
| Forecast-error threshold and random routing | Does substitution add useful information? |
| Independent per-route upper envelope on development | How much routing opportunity exists? |

*Table 23. I4 · validation and scientific claim.*

Count unnecessary changes, missed repair opportunities, gain per placement, old losses, recovery time and unresolved cases. The upper envelope sees outcomes and cannot serve as a deployable baseline.

#### 16 · Success, failure and alternatives

Require better first-pass performance at equal evidence cost or fewer updates at a predeclared performance tolerance, while respecting retention. A detector that names the intervention correctly but selects a worse change fails the operational test. If every effective repair is the same, retain a fixed policy.

**Unresolved** · A low-rank branch would need full-rank and random-subspace controls at matched capacity and update norm. Small singular values alone do not bound behavioral forgetting. Any execution-time response needs separate sensing, action authority, timing and safety evaluation.

#### 17 · Scientific contribution and novelty

**Hypothesis** · The system can learn when to preserve an existing predictive question. Prior attribution and continual-learning work [18, 19, 43, 44] makes a generic router an insufficient novelty claim. The stronger contribution would connect a controlled cross-stage diagnosis to a cheaper, validated choice of revision under historical-data reuse.

<!-- page: s11 -->

<a id="s11"></a>

## 11 I5 · Forecast accuracy where choices change

**Proposed · Verified · Observed limitation**

#### 1 · Original proposal

**Proposed in the supplied PDF, pp. 19–20.** *Feasibility-Gradient-Weighted Consequence Learning with Phase-Aware Imagination Gating*. Reweight consequence errors by squared gradients of a feasibility critic. Train a phase gate from paired decisions with and without visual imagination, using high-level prediction at forks and handing terminal motion to a recurrent visual-force policy.

#### 2 · Research problem

Two equal errors in a learned grip code can have very different effects on ranking. Can supervision preserve precisely the differences that matter for a future placement, and would direct prediction of the teacher's score work just as well?

#### 3 · Existing evidence

**Verified** · The archived G loss combines squared error and cosine distance with auxiliary lift and observed-carry terms [§3.4](#s3-4). At matched OI/IO starts, +12 receives seat scores 0.9967 and 0.0675 despite almost identical forecasts. OI close margins changed materially during repair even when the success counts tied [§4.3](#s4-3).

#### 4 · Limits and assumptions

**Observed limitation** · The current learner emits no test-time video and makes one high-level choice. A phase gate has no alternative imagination path to switch off. The seating logit is learned from stratified data, and some all-failed cases receive high scores. Its gradients can reinforce a mistaken teacher.

#### 5 · Revised design and rationale

Freeze the seating teacher and compare uniform grip regression with sensitivity weighting and explicit preservation of score changes across destinations. The direct student receives the same teacher values and eligible pairings. This tests whether a reusable grip prediction is useful after correcting the historical teacher mismatch. Keep the motor controller identical throughout.

<!-- page: s11-1 -->

<a id="s11-1"></a>

### 11.1 Model and training contract

**Proposed**

#### 6 · Mathematical formulation

For frozen arrival code $c_i^*$ and eligible training nest $n_j$, let $q_j(c)=Q(c,V(n_j))$. Define positive weights from teacher logits at the observed reading.

$$b_{ik}=\epsilon+\mathbb E_{j\mid i}\left[(\partial_{c_k}q_j(c_i^*))^2\right],\quad w_{ik}=\mathrm{clip}(b_{ik}/\bar b_i,w_{\min},w_{\max}).$$

$\bar b_i$ is the mean across coordinates. Re-normalize after clipping to keep mean weight one. For the alternative loss let $\Delta_{jl}=q_j-q_l$ and use

$$L_{\rm contrast}=\mathbb E_{i,j,l}\rho\big(\Delta_{jl}(\hat c_i)-\mathrm{sg}(\Delta_{jl}(c_i^*))\big).$$

$\rho$ is a Huber penalty. A common shift cancels. Maintain pointwise supervision for score level and calibration.

#### 7 · Architecture and data flow

Read old arrivals once per teacher. Freeze the teacher parameters. In weight computation only the input code requires differentiation. In contrast training allow gradients through frozen Q to the predicted code. Detach target scores and weights. Preserve the signed order of the two destinations.

#### 8 · Inputs, outputs and representations

Cache four weights per pickup and optional ordered teacher logits per supported cross, with reader, scorer and preprocessing digests. G still emits one four-vector at deployment. A direct student emits one logit per destination. A synthetic cross is a soft teacher reading with no execution label.

#### 9 · Supervision and objective

Replace only the arrival MSE in $d$ with $\frac14\sum_k w_{ik}(\hat c_{ik}-c^*_{ik})^2$ for the weighting arm. Keep the cosine and auxiliary terms. In a separate arm add $\lambda L_{\rm contrast}$ to the archived objective. For a direct student use soft BCE plus the same logit-difference term. Start with uniform weights and zero contrast to establish parity.

<!-- page: s11-2 -->

<a id="s11-2"></a>

### 11.2 Inference and implementation

**Proposed · Verified**

#### 10 · Inference procedure

~~~text
for pickup i and supported training nests j, l:
    target = frozen_reader(arrival[i])
    teacher = detached_logits(target, j, l)
    pred = G(start[i], command[i], goal[i])
    loss = registered_grip_loss(pred, target, fixed_weights[i])
    loss += lambda * huber(score_gap(pred,j,l) - gap(teacher))
    update_only(G)
at decision: run ordinary G, V, Q and transport ranking
~~~

Use a separate arm with direct logits in place of the grip-to-score path. If only one nest is supported, use the registered point loss and log the absent pair. No lookahead gate is added.

#### 11 · Implementation to reuse

**Verified** · Inspect `_code_distill_loss`, `train_grip_adapter` and `_eval_adapter` in S5. `DirectRGBRanker` and `train_direct_rgb_ranker` in `training/world_model/baselines.py` provide the historical soft-target pattern. `SeatingHead` in `training/guide_reversal/model_eval.py` wraps the repaired scorer.

#### 12 · New implementation

**Proposed** · Add `teacher_cache.py` and `objectives.py`. Verify exact sign reversal when swapping the ordered nests, zero contrast at identical predictions, finite weights on flat teachers and unchanged R/V/Q tensors after backpropagation. Validate the direct and structured paths against the same cache. Do not detach the student-side score.

#### 13 · Dependencies

A revised I2 scorer invalidates the weights. For I1 use expected scores and a consistent contrast scale, testing this combination only after each isolated effect. I3 evaluates absolute reliability. I4 indicates when forecast-side repair is plausible.

#### 14 · Cost and scaling

Using $N$ pickups and $J$ eligible nests costs $NJ$ teacher evaluations and up to that many input gradients. A dense 144 × 224 logit grid uses 129,024 bytes in float32 before identifiers. A sampled pair adds two scorer paths per prediction. The structured inference path is unchanged. Measure actual backward time.

<!-- page: s11-3 -->

<a id="s11-3"></a>

### 11.3 Validation and scientific claim

**Proposed · Hypothesis**

#### 15 · Baselines, ablations and experiments

Use the matched design in [§17](#s17). Compare baseline regression, normalized sensitivity, shuffled weights within a pickup, contrast-only addition, and direct students with or without the paired term. Hold teacher IDs, eligibility, seeds, crop schedule and optimization opportunities fixed. Treat access to intermediate codes as an intentional difference.

| Diagnostic | Failure it can reveal |
|---|---|
| Executed crossover direction and paired first seats | Teacher fidelity without task utility |
| Teacher-logit change error versus absolute Brier | A common shift that preserves differences |
| Coordinate-weight concentration by seed | Dependence on arbitrary latent axes |
| Geometry rule, shuffled code and command-only student | Reproduction of an inexpensive shortcut |
| Refit under a new scorer and count old record passes | Whether retaining a grip forecast saves practice |

*Table 24. I5 · validation and scientific claim.*

The gradient rule depends on the code basis and teacher scale. Try a fixed orthogonal reparameterization with an exactly compensated first scorer layer where applicable. A decision-equivalent teacher giving different weights exposes the limitation of diagonal sensitivity.

#### 16 · Success, failure and alternatives

Advance the smallest variant with a reproducible improvement over matched uniform regression, acceptable reliability and retention. If only teacher agreement improves, record distillation fidelity. If the direct student matches task outcomes at equal cost, test a predeclared reuse advantage or retain the simpler learner. Do not attribute savings to video generation that never ran.

#### 17 · Scientific contribution and novelty

**Hypothesis** · Differences across receiving fixtures provide a more transferable signal than uniform latent accuracy. Value-aware models and decision-aware future use [22, 35] motivate the adaptation. A distinct contribution would demonstrate that later placement distinctions reweight the learning signal on *unchanged earlier pickups*, with a measurable advantage over direct utility prediction.

<!-- page: s12 -->

# Part IV · Training data and supervision

<a id="s12"></a>

## 12 Training inventory and sample identity

**Verified**

#### Reconstruct membership before loading tensors

Resolve paths from the repository root. The primary records are captured Isaac Sim images and encoder readings from executed routines. The reader targets and crossed teacher scores are generated afterwards. A pool is a source of learning records. A fixture is a physical arrangement. Pool B is practice on Fixture A.

| Source | Train | Development | Membership source |
|---|---:|---:|---|
| Rack-free pickups | 144 | 36 | `models/pool-a-membership.json` in v3. Match original `groups.json`. |
| Original prepared placements | 96 | 48 | `original_train` and `original_development` |
| Existing guides | 64 | — | `existing_24_35_train` |
| Extreme holds | 32 | — | `v2_extra_train` |
| Nominal four-hold check | — | 32 | `v2_dev_4hold` |
| Deep preparation | 32 | 16 | `deep_train` and `dev_deep` |
| **Placement totals** | **224** | **96** | v3 `splits.json`. Excludes smoke trials. |

*Table 25. Training inventory and sample identity.*

The exact v3 root is `outputs/breakaway-hold-repair-v3`. The original directories are `outputs/pool-a-v1` and `outputs/pool-b-fixture-a-v1`. Each has `manifest.json`, `groups.json`, `data.sha256`, `manifest.sha256`, audit records and a `trials` directory. The original model reads published group assignments. Regenerating a random percentage split does not reproduce this partition.

#### What counts as a new observation?

One trial ID identifies one execution in a source. Keep the source in the join key. A session or matched preparation block links related trials. One high-level evaluation start has three candidate executions. A model seed, augmented view, synthetic teacher query or diagnostic substitution adds no independent physical observations.

**Observed limitation** · Training labels include 81 seated and 143 missed placements, with all 32 extreme examples missed. The v3 sampler reweights these strata. Do not interpret the resulting sigmoid as an empirical base rate. See [§3.1](#s3-1) and [§4.1](#s4-1).

<!-- page: s12-1 -->

<a id="s12-1"></a>

### 12.1 Field dictionary and legal observation times

**Verified**

Use `training/world_model/dataset.py` as the source of record for preprocessing and `training/fixture_b_zeroshot/diagnose_archived.py` for candidate batching. Shapes below omit the batch dimension. Pixel processing follows [§3.1](#s3-1).

| Source field or file | Tensor or value | Permitted consumer |
|---|---|---|
| `start-workspace.png`, `start-wrist.png` | `ws_pickup`, `wr_start` each 3 × 128 × 128 | Base, G, direct student before pickup |
| `encoders.npz` at start | `q_start` 9 and `tip_start` 3 | Robot joints and kinematic tip for the base. G receives joints and base features. |
| Public offset and pose | `grasp_cmd` 1, `carry_goal` 3 | Offset in mm divided by 32. Preserve recorded pose order and units. |
| `prepickup-nest-crop.png` | `nest_crop` 3 × 128 × 128 | Fixture encoder, direct student. Absent in Pool A. |
| `lift-wrist.png`, `q_lift`, `tip_lift` | Lift wrist RGB, 9 joints, 3 tip values | Pool A training. Repeat one finger vector for auxiliary R at lift. |
| `arrival-wrist.png`, `q_arrival_hist` | `wr_arr` and `finger_arr` 4 × 3 | R targets on both pools. Post hoc substitution after evaluation. |
| `arrival-workspace.png`, `tip_arrival` | `ws_arr`, `tip_arr` | Observed base-state training path. No future access at pickup. |
| `record.json` | Commands, IDs and encoder flags by pool | Public command input, split keys, transport labels |
| `labels.json` | `visual_seat` | Placement BCE or archived RGB evaluation. No primary input. |

*Table 26. Field dictionary and legal observation times.*

The loader takes the last four joint rows, or repeats the earliest row on the left for short histories. Each row becomes columns 7, 8 and their sum, with zero-based indexing. An empty history is invalid. RGB is float32, channel-first, scaled to the unit interval. Preserve augmentation order when checking historical training.

**Observed limitation** · The dataset returns more fields than the live model consumes. The policy boundary is the exact forward call. Audit any change there, even if the value already exists in the loader.

<!-- page: s12-2 -->

<a id="s12-2"></a>

### 12.2 A concrete training pair and its provenance

**Verified · Proposed**

**Verified** · Two individual archived examples show why a joint trajectory cannot be assumed. They are separate executions. Their common destination does not imply that the first trial would have produced the second outcome.

| Field | Pool A example | Original Pool B example |
|---|---|---|
| Trial directory | `dce196d34861759aa319` | `d771468ef5aa4835a940` |
| Group | Session `e8d9955f38ec980ac6e7` | Hold group `1801327ff6d197b898e8` |
| Recorded goal | [0.34, −0.115, 0.0] | [0.34, −0.115, 0.0] |
| Command as visible to loader | −12 mm, normalized to −0.375 | No pickup offset input |
| Recorded labels | Lift and arrival true | Arrival true, visual seat missed |
| Available image at the common boundary | Arrival wrist | Arrival wrist |
| Training contribution if eligible | Predict what R reads | Learn R, V and Q from the miss |

*Table 27. These records illustrate the two schemas. They are independent executions.*

These are file-format examples under the two `trials` directories. Check their memberships before any use. They are not designated as a paired training draw.

#### Three records with different evidential meanings

1. **Measured outcome** · In a placement record $j$, a blind visual label $y_j$ refers only to the executed preparation and nest. A readable miss maps to 0, a seat to 1. The loader represents an unknown with −1. Never pass this sentinel into BCE.
2. **Derived target** · For old pickup $i$, $c_i^*=R(h_i)$ is a learned measurement from a recorded arrival. Save teacher hash, sensor window and crop version. It has no separately known physical unit.
3. **Proposed synthetic target** · For compatible $i,j$, compute $t_{ij}=\sigma(Q(c_i^*,V(n_j)))$. The miss in column three cannot be copied as the crossed label. A future execution on a corresponding start is required to evaluate the prediction.

**Proposed** · Give records distinct types `execution`, `reader_target` and `teacher_cross`. Reject a join that would let a derived label count as an executed seat.

<!-- page: s13 -->

<a id="s13"></a>

## 13 New data, eligibility and leakage controls

**Proposed · Unresolved**

#### Partition before learning

Define one immutable group map before drawing pairs. Keep all images, repeats, interventions and outcomes from a common reset or preparation block in its assigned partition. Keep the historical published splits for reproduction. For new collections, reserve unrelated blocks for training, model selection, optional calibration and final confirmation. Publish the IDs and hashes, including exclusions. Never tune on the earlier B/C test outcomes.

#### Build eligible crosses

1. Enumerate pickup training IDs and placement training IDs only. Require matching crop, handoff, tool, controller and public destination conventions. Start with same-side, same-goal compatibility unless a canonical mapping is independently qualified.
2. Use training-only measurements to establish arrival support. Compare within-stratum hand observations to the neighborhood of actual prepared holds. Fix the metric, tolerated distance and retained support on development using no confirmation outcome. Publish excluded counts by command and goal.
3. Draw a common seeded schedule. If any pickup lacks support, record the missing stratum and use the same eligible subset across arms. Recalculate step counts. Do not resample until a preferred outcome appears.
4. Keep validation and training nests disjoint by group. Derived rows inherit the stricter partition of their parents. Reject train–validation crosses outright. Freeze an ordered manifest of pickup ID, nest ID, augmentation seed and teacher digest.

#### Supervision firewall

| Evidence | Allowed | Excluded from the primary learned input |
|---|---|---|
| Camera calibration and public commands | Crop extraction and candidate enumeration | Authored distances, fixture ID and privileged state |
| Stop, guide, depth and hold measurements | Collection, stratification and independent checks | Input channels, filename features and lookup targets |
| Terminal geometry and velocities | Evaluation and post hoc error typing | Fitting or choosing the primary model |
| Final RGB verdict | Declared placement labels | Terminal pixels in the pickup policy |

*Table 28. New data, eligibility and leakage controls.*

**Unresolved** · Sufficient support cannot be guaranteed by similar embeddings alone. Compare recorded arrivals with a held-out physical sample. If the boundary distribution changes materially, qualify another source of practice or narrow the transfer claim.

<!-- page: s13-1 -->

<a id="s13-1"></a>

### 13.1 Additional evidence each branch requires

**Proposed**

#### Collection plan

| Question | New evidence required | When to stop |
|---|---|---|
| I1 · Uncertainty | Repeat the same command under matched visible conditions. Save initialization, camera and controller versions and observed R. | Variation is explained by an available input or fails to repeat. |
| I2 · Relative clearance | Cross a physically effective movement with a visible, harmless edit and lighting changes. | The proposed guide movement produces no reproducible change in outcomes. |
| I3 · Feasibility | Execute every candidate in fresh training, calibration and test groups. Add synchronized release and settle times only for a temporal arm. | Sets are incomplete or no informative positive and negative sets exist. |
| I4 · Attribution | Log all candidate predictions and corresponding observed readings. Preserve a no-change condition and an old-task retention panel. | The alleged error does not recur, or competing causes remain confounded. |
| I5 · Objective | Use the original pickup archive and eligible training nests. New decisions are needed to validate utility. | Cross support is absent or a teacher discrepancy remains unresolved. |

*Table 29. Additional evidence each branch requires.*

#### Required acquisition receipt

Record experiment and protocol hashes, partition and block, requested intervention, order, random seeds, attempt number, camera calibration, controller and scene version, timestamps, sensor file hashes and any exception. Record observed realization separately from the request. Save unreadable verdicts and unsuccessful preparation attempts in the cost ledger. Blind the visual reader to method, desired result and trial order.

A proposed contrast starts with two holds × two guide settings × three independent reset blocks, or **12 attempts** before failed preparations and controls. It only tests whether the intended contrast exists. A corresponding nuisance test costs another 12 attempts if run. Use fresh blocks for estimation. One condition in a new pickup comparison requires three physical simulator branches, shared across students and seeds.

**Unresolved** · How many independent blocks are needed to resolve a useful difference depends on development variation. Use [§17.2](#s17-2). For a fixed collection budget, reserve repeats and verification before comparing random and active acquisition.

<!-- page: s14 -->

# Part V · Architecture development specification

<a id="s14"></a>

## 14 Engineering boundaries and module ownership

**Proposed · Verified**

**Verified** · The [pilot](#s21-5) uses `training/revision_study/` and `outputs/revision-study-<run_id>/`. The table includes proposed later modules. Keep all archived training scripts and their sealed outputs unchanged. Put optional branches behind explicit configuration and fail on unknown names.

| New module | Responsibility and interface | Existing reference to reuse |
|---|---|---|
| `contracts.py` | Typed start, arrival, teacher, forecast and execution records. Reject unexpected features. | S2, S11 `start_batch` |
| `registry.py` | Load exact model tuples and check seals, dimensions, arm, seed and sensor version. | S11 `verify_archives`, `load_models` |
| `pairs.py` | Group partitions and supported schedule with deterministic hashes. | S2, v2 `published_data` |
| `teacher_cache.py` | Frozen reader targets, logits, optional sensitivities. Expose fixed read API. | S4 `SeatingHead`, S5 |
| `students.py` | Matched G and direct student with explicit public features. | `GripTransitionAdapter`, `DirectRGBRanker` |
| `objectives.py` | Versioned regression, soft BCE and I5 variants. | S5 `_code_distill_loss` |
| `fit.py` | Deterministic training and validation trace by arm. | S5 `train.py` |
| `decide.py` | Start-only scoring, receipt writing and one-time seal. | A `pickup_policy.py`, B `decide.py`, C `decision.py` |
| `evaluate.py` | Validate receipts, join labels and aggregate paired metrics. | S6, S11, D1 |
| `diagnose.py`, `select_revision.py` | Development-only comparisons, proposed changes and model lineage. | I4 and [§15](#s15) |

*Table 30. Engineering boundaries and module ownership.*

**Verified** · The listed reference components are separate implementations. `SeatingHead.forward(grip, nest)` returns a logit after computing fixture features internally. The bare Q module consumes encoded features. Distinguish those calls in wrappers. Candidate scoring must preserve the ordered three-command dimension.

<!-- page: s14-1 -->

<a id="s14-1"></a>

### 14.1 Interfaces and compatibility tests

**Proposed**

All tensor sizes omit the leading batch unless shown. Use floating point tensors with explicit type and device. Sensor joins use IDs outside forward functions. Do not serialize arbitrary Python objects as model inputs.

~~~text
Start  = (ws_pickup, wr_start, q_start[9], tip_start[3],
          carry_goal[3], nest_crop)
Hand   = (wr_arr, finger_arr[4,3])
Action = (offset_mm, normalized_offset[1])
Base   = (z0[64], zL_hat[64], p_lift, p_arrive)
read(Hand) -> code[4]
teacher(code[4], nest_crop) -> logit
forecast(Start_without_nest, Action, Base) -> code_hat[4]
direct(Start, Action, Base) -> logit
rank(transport[3], seat_logits[3]) -> scores[3], index
~~~

#### Contract tests before a fit

- **Shape and time** · Assert finite channel-first unit-range RGB, valid finger windows, consistent goal convention and the public action scale. Loading a start must succeed if all future files are inaccessible. Attempting to inject a final label must fail schema validation.
- **Identity** · Reject mismatched base, reader, adapter, arm or seed. Compare single-command A evaluation to its own numerical reference. Check the batched B/C path separately. A score discrepancy can coexist with the same winning action [§19.2](#s19-2).
- **Scorer** · Compare the repaired head applied to a recorded hand with an independently assembled R → V → Q calculation from the same checkpoint. Check that exactly one sigmoid is applied. A direct student returns a logit.
- **Ordering** · With a fixed seed, reorder candidates and restore by command ID. Untied scores must follow the commands. Exact ties select the first in canonical order. NaN, a missing command or a duplicate key invalidates issuance.
- **Immutability** · Rehash frozen module tensors before and after fitting. Verify no optimizer includes a frozen parameter. Set the teacher to evaluation mode. A disabled gradient does not disable dropout.

<!-- page: s14-2 -->

<a id="s14-2"></a>

### 14.2 Training loop and matched supervision

**Proposed**

#### Stage A · Establish a common teacher

Use the seed-matched v3 base, repaired reader and seating head. Verify all seals in [§20](#s20). Build a supported train schedule and independent development schedule. For teacher targets use either canonical images or declared seeded augmentations. Include the exact image transformation in the cache key. Do not let each student draw a different augmentation of the observed hand.

~~~text
for seed in [0, 1, 2]:
    base, R, head = verified_teacher(seed).freeze().eval()
    for batch in eligible_schedule(seed):
        images, action, goal, hand, nest = resolve(batch)
        code = R(hand).detach()
        logit = head(code, nest).detach()
        base_pred = frozen_rollout(base, images, action, goal)
        update_G(images, action, goal, base_pred, code, batch.lift_aux)
        update_direct(images, action, goal, base_pred, nest, sigmoid(logit))
        record_ids_steps_losses_and_cost()
    verify_unchanged(base, R, head)
    evaluate_fixed_budget_students()
~~~

Here `images` denotes approved start fields including robot readings. `lift_aux` covers only auxiliary training targets in [§3.4](#s3-4). If students train sequentially, restore the same schedule and isolate all RNG streams. Shared starts and teacher do not imply identical targets. The proposed comparison deliberately changes what each student must predict.

#### Stage B · Remove avoidable asymmetries

Use the same available base features, views and command representation. Match capacity by adjusting the direct hidden width and report the actual parameter counts. Give the direct student a second control with the same auxiliary information, for example a training-only code head removed at inference. This distinguishes structured prediction at deployment from the benefit of additional labels during training.

Save fixed-budget endpoints before inspecting any selected checkpoints. Where an unsupported cross is dropped, drop it symmetrically. Report epochs, actual optimizer steps, examples consumed, distinct teacher evaluations and memory. [§17.3](#s17-3) defines initial settings.

<!-- page: s14-3 -->

<a id="s14-3"></a>

### 14.3 Run states, receipts and recovery

**Proposed**

#### Write-once state transitions

| State | Durable output | Condition for progression |
|---|---|---|
| Planned | `protocol.json`, source index, splits, intervention schedule and costs | Scope, training access and stop rules explicit |
| Fit complete | `models/`, hashes, trainable names, full optimizer log, validation ledger | Frozen inputs match and tests pass |
| Locked | `lock.json` with model, control, controller, cohort, candidate order and evaluator digests | Independent readback before any test labels |
| Issued | Per-start features receipt and full-precision branch scores for each arm and seed | All scores finite, each start and arm present once |
| Executed | Shared trials, attempted actions and timing | Every command accounted for, including failures |
| Evaluated | Raw verdicts, algorithm version, joins and block metrics | Hash and denominator checks pass |
| Closed | Claim update, exceptions, unchanged incumbent or new model manifest | Independent reproduction of the aggregate |

*Table 31. Run states, receipts and recovery.*

Write a temporary file, flush it, calculate its digest and publish atomically with exclusive creation. On resume verify all parents. A cut-off write belongs in quarantine. A different model or cohort after lock requires a distinct run ID. Model promotion has no effect on old decisions.

#### Recovery by failure type

**Missing input** · Mark the start invalid before issuance. Follow the registered replacement rule. Retain original IDs and cost. **Missing execution** · Keep the locked score and incomplete branch. Only resume the same scheduled command if its execution status is unambiguous. Record any repeat as a new attempt.

**Label conflict** · Preserve both labels and trigger the predeclared review procedure. Report unresolved cases with worst- and best-case bounds. Never select the verdict that favors a model. **Digest mismatch** · Stop the affected path and restore from the matching archive in a separate location. Do not rewrite receipt files to make verification pass.

These are requirements for the proposed implementation. Historical drivers have their own sealing behavior. Do not invoke their issue paths on completed directories.

<!-- page: s14-4 -->

<a id="s14-4"></a>

### 14.4 Acceptance tests and observability

**Proposed**

#### Minimal test suite for the next implementation

| Test | Deliberate fault or comparison | Expected result |
|---|---|---|
| `test_pool_disjoint` | Copy one matched block into two splits. | Abort before fitting. |
| `test_cutoff` | Remove all arrival/terminal trees from a start-only fixture. | Scores are unchanged. |
| `test_pairing` | Swap the seed or attach a v2 adapter to a changed reader. | Reject before forward pass. |
| `test_cache` | Change image transform, nest ID or scorer hash. | Miss cache and recompute. |
| `test_gradients` | One update of each student and each optional head. | Only declared parameters change. |
| `test_reducer` | Equal scores, permuted actions, nonfinite output, duplication. | Stable tie behavior or explicit error. |
| `test_receipt` | Reissue a completed decision or edit a branch file. | Refuse overwrite or invalidate join. |
| `test_counts` | Duplicate the same outcome across seeds. | Execution count remains unchanged. |
| `test_missing` | Remove one failed-set branch or one model row. | No false all-failed label or silent denominator change. |
| `test_rollback` | Reject a candidate and reload parent. | Scores and parent hash reproduced. |

*Table 32. Acceptance tests and observability.*

#### Instrumentation for diagnosis

Keep a training stream of group, loss components, learning rate, gradient norm, parameter count, throughput and peak memory. At decision time record the weight hashes, candidate order, scalar outputs and winner before motion. Keep post-execution data in a separately permissioned or physically separate file tree. Fit jobs should not receive its path.

Generate one signed-margin row per physically comparable group, a paired table by reset and seed, calibration by outcome protocol and a ledger of model updates and simulator attempts. Rebuild metrics from disk in a fresh process. An aggregate log is insufficient when it cannot be joined to individual states and commands.

**Unresolved** · Numerical tolerances depend on dtype and backend. Establish fixed replay fixtures on the chosen execution environment. Do not loosen a tolerance after seeing a change of winner.

<!-- page: s15 -->

<a id="s15"></a>

## 15 How to test for a missing prediction target

**Proposed**

**Across the five branches.** Give the robot several ways to explain a changed outcome. It can leave its model alone, learn a new fixture constraint, correct a forecast it already makes, or introduce one new measurement of the delivered state. It must justify the most expensive change by showing what the cheaper explanations fail to predict. The [offline pilot](#s21-12) tested a bounded version. It retained the old forecast.

![Sequence of decisions for testing and retaining a new target](reports/ReviseWAM-2026-12-12/figures/revision.svg)

*Figure 10. Proposed selection procedure. A negative result can preserve the old forecast. Each test uses a different evidence source to avoid rewarding an explanation for fitting its own labels.*

#### The key quantity is a difference that matters conditionally

Consider two holds $h_1,h_2$ that the old reader treats as similar. A new measurement is useful when, for at least one feasible continuation, the difference between them changes the expected outcome. The strongest version is a crossover. Define $P_{ij}$ as the probability of seating after preparing hold $i$ at nest $j$ under the same controller. Then

$$D=(P_{11}-P_{21})-(P_{12}-P_{22}).$$

A large $D$ indicates an interaction. A strict reversal additionally requires opposite signs for the two within-nest differences. Estimate each probability from repeated executions and report the underlying counts. Do not assume that a commanded hold is the realized hold. Match or stratify the observed handoff and retain a record of failed preparations.

This definition avoids treating every visible change as a discovery. A new feature can be useful only on some constraints. A valid method must also recognize scenes where carrying the old forecast forward unchanged is the best decision.

<!-- page: s15-1 -->

<a id="s15-1"></a>

### 15.1 Find a measurement that explains residual errors

**Proposed · Unresolved**

#### Separate a missing distinction from a weak decoder

Start with the existing hold $c_0(h)$, the nest image $n$ and a flexible repaired scorer $q_0$. Fit on grouped training placements. Predict held-out groups in turn, keeping every view, repeat and label from one preparation block in the same fold. Define a residual $e=y-\sigma(q_0(c_0,n))$. Persistent residuals under the same observable conditions warrant investigation. A single failure does not.

#### A concrete candidate family that fits the archive

Use only modalities present in both data pools for the reader. Begin with the arrival hand crop, finger history and their combination. For a visual candidate, use one shared small feature map and a learned spatial weight over cells anchored to the two fingers. For a temporal candidate, compare opening, change and short-window variation across the four finger ticks. Offer zero, one and two extra coordinates. Include a generic same-size feature as a control.

The current data cannot support an unconstrained search across arbitrary handoff times. Pool A stores a lift wrist image, but the published Pool B examples do not expose an equivalent lift stream to this learner. Searching over lift-to-arrival optical flow would require a separately documented recording change. The initial claim should be **selection within available handoff evidence**.

#### Fit a residual interaction

For candidate $m$, let $r_m(h)$ extract the proposed detail independently of the nest. A small function $a_m(v)$ maps fixture features to the same dimension. With the old scorer frozen, fit

$$q_m(h,n)=q_0(c_0(h),n)+a_m(V(n))^\top r_m(h).$$

Train on observed binary labels plus the supported pair loss in [§8.1](#s8-1). Penalize unstable readings under benign view changes. Standardize features with training statistics only. Evaluate out-of-fold improvement over a same-capacity extension that sees $c_0$ and the nest alone. A flexible old-state model may learn the correction without a new reader.

**Interpretation.** The interaction can isolate a decision-relevant latent. It does not identify its physical units. Test an independently measured variable and a rival explanation before calling a coordinate insertion depth, tilt or slip.

<!-- page: s15-2 -->

<a id="s15-2"></a>

### 15.2 Choose placements that distinguish explanations

**Proposed · Hypothesis**

The existing v3 repair deliberately broadened coverage after a human diagnosis. To automate that choice, let several fitted explanations predict *observable contrasts* for a small menu of executable preparation experiments. A proposed test is informative if the explanations disagree by more than ordinary repeat variation.

#### Define the menu before seeing outcomes

Each option $a$ specifies a small group of executions, with one controlled difference and a matched repeat. Examples are changing preparation height at a fixed commanded offset, redistributing guides with a fixed lip, or changing appearance without moving the collision surfaces. Use public setup commands to design the interventions. Keep their identifiers and values out of the neural inputs.

A predicted contrast must be computable **before** buying the test. The candidate reader would need an arrival that has yet to occur. Use a training-only library of previously observed comparable holds and nest images to estimate the expected response of each explanation. If a proposed preparation lacks support, either spend a separately counted qualification trial or mark it unknown. Do not consult its future hand image.

$$A(a)=\frac{\operatorname{Var}_{m}\,[\widehat{\Delta}_m(a)]}{(\hat\sigma^2_{\rm repeat}(a)+\epsilon)\,\mathrm{cost}(a)}.$$

$\widehat{\Delta}_m$ is the predicted difference in seating rate under explanation $m$. The numerator measures disagreement. The denominator penalizes irreproducibility and required executions. Estimate repeat noise on training blocks, with a positive floor $\epsilon$ set before testing. This is a proposed acquisition heuristic, not an information-gain guarantee.

#### A fair test of the acquisition rule

Use the same starting archive and allowed interventions for a random, coverage-balanced scheduler. Each attempted execution consumes budget, including failed preparations. Reserve an equal share for repeats and nuisance controls in both arms. Store the pre-execution prediction made by each explanation. Compare improvement at matched costs and report actual collection time.

When the models agree everywhere, stop active selection or collect coverage under the declared fallback. When the intervention moves several realized grip properties together, retain the ambiguity. A successful change in guide geometry alone does not establish which hand property the reader learned.

<!-- page: s15-3 -->

<a id="s15-3"></a>

### 15.3 Could an old pickup predict the detail?

**Proposed**

A detail can explain a failed placement after the fact and still be impossible to anticipate. A random slip after the last observable input is the simplest example. The distinction is central to choosing a better first grasp.

#### Freeze, re-read and measure transfer

1. Select a small candidate family using grouped placement training and development only. Record fold-specific hashes, windows and normalization. Refit the selected reader on the training split, freeze it and record its final digest before creating targets. Do not mix unaligned coordinates from separate folds.
2. For each eligible rack-free pickup, compute $r_m^*=r_m(h_A)$ from its archived arrival $h_A$. Train a small forecast $g_m(x,u,g)$ with a common architecture, optimizer, update count and seed schedule. The current G can provide the backbone. Do not fabricate a lift target if the proposed measurement is meaningful only at arrival.
3. Compare with training-mean, command-only and visual/kinematic predictors on reserved upstream sessions. Preserve reset groups. A useful result must predict within-command variation better than a command lookup, especially when the pickup stop changes the delivered hold.

#### Quantify what is gained

One descriptive index is $F_m=1-\mathrm{MSE}(g_m,r_m^*)/\mathrm{MSE}(b_m,r_m^*)$, where $b_m$ is the strongest simple forecast selected on development data. If the denominator is negligible, the comparison is uninformative. Evaluate the error in seating-score differences as well. A low-variance feature may still matter close to a mechanical boundary.

The proposed full decision combines the old predicted code with the new term.

$$S_m(u)=p_Lp_A\,\sigma\!\left(q_0(\hat c_0,V(n))+a_m(V(n))^\top g_m(x,u,g)\right).$$

Here $q_0$ is written with its encoded nest input. The new term can be set to zero without rerunning the motor policy. That provides a paired removal test, provided the old scorer and score scales are frozen.

**Failure route.** If the detail is visible only after pickup, preserve it for execution monitoring or regrasp research. It cannot substantiate a first-grasp benefit. If relevant states are absent from Pool A, report a coverage failure and count any recollection separately.

<!-- page: s15-4 -->

<a id="s15-4"></a>

### 15.4 Worked design for a missing hand detail

**Hypothesis · Proposed**

The following is a **hypothetical design** for fresh simulator development. It is motivated by the v2 depth mismatch. None of its predicted patterns is a measured result.

Two prepared grips show a similar projected tab edge. A reader relying on that edge alone may confuse a shallower longitudinal hold with a deeper one. The other possibility is simpler. The existing reader distinguishes the holds, but the scorer has seen too few examples of a particular guide position. Both explanations can fit the first miss.

| Proposed intervention | If only the scorer needs repair | If the reader lacks a hand detail |
|---|---|---|
| Keep the existing grip code and refit the nest interaction | Correct order returns across held-out preparations | The same subset remains confused. |
| Cross two preparation heights with two offset commands | Old coordinates distinguish the relevant cases | Distinct outcomes remain within matched old-code neighborhoods. |
| Hold appearance fixed and reverse the obstructing guide | The fixture model should switch the ordering | A new hand feature may be needed to switch correctly. |
| Change color while retaining the collision surfaces | Predictions should remain stable | A physically useful measurement should also remain stable. |

*Table 33. These are rival predictions. Qualify the physical contrast from executed trials before using any row to support a learning claim.*

#### What the robot would actually choose

Fit a fixture-only update, a richer decoder over the old code and a one-coordinate hand residual. If the decoder succeeds, keep the old reader. If the new coordinate helps only on familiar images, reject it. If it transfers across prepared holds and can be forecast on old sessions, lock the candidate before testing fresh upstream choices.

To name a recovered feature, independently vary commanded depth and longitudinal offset, measure realized motion from an independent calibrated view or evaluator-only simulator state, and test the reader’s response while the alternative is controlled. Assigning labels from simulator pose to fit the primary reader would change the supervision claim.

**A meaningful negative control.** Include one fixture change that merely alters the preferred end while preserving hold observability. The discovery method should keep the old forecast in that case. A system that always expands its representation has not learned when revision is necessary.

<!-- page: s16 -->

<a id="s16"></a>

## 16 Why a direct score predictor might win

**Hypothesis · Proposed**

There is a principled reason to take direct score distillation seriously. Suppose $X$ collects the pre-contact features, command and carry goal, $H$ is the realized handoff and $n$ the nest. Let $T(H,n)$ be a fixed teacher’s seating score and $s(X,n)$ a sufficiently expressive direct predictor. For a soft target $t=T(H,n)$ its binary cross-entropy is

$\ell(s,t)=-t\log s-(1-t)\log(1-s).$

Taking the expectation conditional on $X,n$ and differentiating with respect to $s$ gives $(s-\mathbb E[t\mid X,n])/(s(1-s))$. At the population optimum inside the unit interval,

$s^*(X,n)=\mathbb E[T(H,n)\mid X,n].$

A direct student can therefore estimate the teacher’s expected decision score on the training distribution without naming a hold. A point-code student learns an approximation to a typical code. Even if it recovered the exact conditional mean of that code, applying a nonlinear scorer afterward could give a different result. The cosine component of the implemented regression objective further changes the optimum.

#### Where the structured forecast could earn an advantage

**Reuse across restrictions.** If the distribution of delivered holds stays stable but the fixture changes how it evaluates them, the old forecaster can remain valid. A new seating head can be fitted from held-start placements. A direct comparator must be allowed to regenerate its soft labels on the same archive and refit. Measure placement trials, old-record passes and controller executions separately.

**Finite coverage.** With few examples per destination, sharing a hand representation might reduce estimation error. Alternatively, code regression may spend capacity on irrelevant details. Use matched learning curves at several fixed training budgets. Such curves must count unique physical observations separately from synthetic crossings.

#### The assumption behind both approaches

Pairing a rack-free handoff with a fixture image presumes that the old hold remains plausible under that destination and that its conditional seating relation transfers. If a new approach path changes the delivered hold before the boundary, the cross can be invalid. Test this with reserved real arrivals, inspect support by condition, and flag unsupported combinations. Neither derivation makes an unobserved placement label into physical ground truth.

<!-- page: s16-1 -->

<a id="s16-1"></a>

### 16.1 Decision record for a candidate target

**Proposed**

Every proposal to change the hand representation carries a record. Keep the incumbent available throughout the test. The following fields define what another developer must be able to reconstruct.

| Record | Minimum information | Reject or narrow the claim when |
|---|---|---|
| Trigger | Repeated development failure, block IDs, action support and sensor checks | The alleged failure is singular, or all alternatives fail. |
| Rival explanations | Incumbent score, richer old-code head, same-target G, named geometry, matched direct predictor | A lower-cost rival accounts for the entire effect. |
| Candidate | Hand inputs, time window, width, normalization and missingness | The new measurement needs a future or unavailable stream. |
| Placement evidence | Grouped predictions and residual improvement, controls for appearance, preparation and capacity | It predicts only the identity of a training layout. |
| Archive evidence | Old trial IDs, reader hash, coverage, within-command errors, shuffled and no-vision baselines | The new detail cannot be forecast before the choice. |
| Utility evidence | Locked choices, paired departures, seated outcomes, costs and old-task retention | There is no qualifying gain under the prespecified comparison. |
| Decision | Keep, revise scorer, revise forecast, introduce reading, or unresolved | A missing gate cannot be counted as a pass. |

*Table 34. Decision record for a candidate target.*

#### What “discovery” would mean

Accept a *decision-relevant learned distinction* only when all three tests hold on appropriately separated evidence. First, a new reading improves downstream predictions beyond a flexible old-state control. Second, the old archive supports advance prediction of that reading. Third, removing the predicted term harms first-choice performance on new executed alternatives, beyond equally trained competitors.

A new latent coordinate has no intrinsic physical name. Identifying it as depth, offset or slip additionally requires an independent intervention with measured effects and competing properties controlled. A discovery procedure must also succeed on a case in which no change is needed. The research question remains open until those conditions are tested.

<!-- page: s17 -->

# Part VI · Experiments and roadmap

<a id="s17"></a>

## 17 First experiment and primary comparison

**Proposed · Verified**

**Verified** · The historical comparison used different teachers. The research question is whether a structured grip forecast improves first-pass decisions over learning the same teacher’s final answer. The published direct baseline is a useful template, but it was trained with the original teacher and 96 placement examples. Reusing it as the sole comparator for the 224-example repair leaves a data and teacher mismatch.

#### Proposed · Match the teacher and physical evidence

For each original training pickup $i$ and eligible training nest $j$, compute the soft label $t_{ij}=\sigma(Q(R(h_i),V(n_j)))$ with the same frozen v3 teacher. Select training pairs and support rules before fitting. The complete 144 × 224 Cartesian grid gives at most 32,256 combinations, many sharing a nest or hold. These are model-generated labels with only 144 upstream and 224 downstream training records.

| Arm | Student target and information | Question answered |
|---|---|---|
| Structured forecast | Predict R’s code from the pickup and command. Use the frozen scorer with the nest. | Does preserving a transferable intermediate representation help? |
| Direct utility | Predict $t_{ij}$ from the same start, command, destination and nest. Use soft binary cross-entropy. | Can the student learn the final answer directly? |
| Frozen-reader repair | Keep the prior R/G and update only V/Q on identical practice. | Is a new hand target needed for this change? |
| Named geometry | Forecast camera-derived offset and depth. Fit a scorer to those measured quantities and a nest. | Does a predefined small state suffice? |

*Table 35. The first two arms form the primary matched comparison. The final two answer separate mechanism questions. The analytic RGB rule and fixed offsets remain reference decisions.*

The original direct path ranks its seating output alone. Use identical transport factors for both new students and report seat-only rankings for both. Match the number of optimization steps, target draws, tuning opportunities and model capacity as closely as practical. Publish both trainable and total parameters, teacher calls, wall time and memory. A second comparison can match real compute if fixed step counts have different costs.

**Do not rerun a full campaign first.** Use existing development data to detect implementation errors and mismatched teacher targets. A test of the research claim requires fresh held-out intervention blocks.

<!-- page: s17-1 -->

<a id="s17-1"></a>

### 17.1 Tests of what caused an improvement

**Proposed**

A direct-score comparison is the first decision point. If the structured forecast has an advantage, test what supplied it. If it ties, evaluate the narrower reuse claim only if the resource benefit was specified in advance.

#### Three intervention families

**The old state already suffices.** Vary the target’s visible restriction while keeping the hold distribution familiar. Compare a new V/Q using the old reader with a capacity-matched richer decoder. Strengthen the base observation encoder by making the lift and arrival fusion layers trainable through an explicit observation objective. Report this as a new control. Preserve the historical result unchanged.

**The arrival distinction might be missing.** Search for two prepared holds that the old reader scores similarly but whose outcomes reliably diverge. Select them on development, then verify on new blocks. Compare a learned extra coordinate with an equal-width generic residual, a camera-derived geometry target and shuffled reader targets. Shuffle within command, side and compatible session strata while preserving enough variation to change the assignment. Report how many targets actually move.

**The underlying distinction is unpredictable.** Vary a post-contact perturbation independently of the public start. A student cannot infer the random draw. It may learn a distribution. Require the discovery mechanism to decline unsupported point predictions and distinguish this setting from a visible pickup stop.

#### What would make the method fail?

| Finding | Interpretation |
|---|---|
| Direct utility ties with comparable calibration and cost | No demonstrated decision benefit from the structured intermediate target. |
| An old-state head with equal practice recovers the entire gain | Scorer adaptation explains this scene. |
| A command-only student matches the new forecaster | The test does not establish dependence on visual pickup details. |
| Shuffling has little effect despite adequate changes | Check for shortcuts, low target diversity or a redundant target. |
| The best measured branch is a failure | Retain the task failure. That start cannot demonstrate alternative-choice regret. |

*Table 36. Rejection criteria are part of the design. Each outcome leaves a narrower, testable explanation.*

<!-- page: s17-2 -->

<a id="s17-2"></a>

### 17.2 Count physical evidence once

**Proposed · Verified**

#### Primary estimand

For independent starting block $b$, condition $i$ and candidate $u$, record the executed outcome $y_{biu}$. Let $u^M_{bi}$ and $u^D_{bi}$ denote choices of the revised and direct methods, sealed before execution. With $n_b$ conditions in block $b$, report

$$d_b=\frac{1}{n_b}\sum_i (y_{bi,u^M_{bi}}-y_{bi,u^D_{bi}}),\qquad \hat\Delta=\frac{1}{B}\sum_{b=1}^B d_b.$$

$B$ is the number of independent blocks. This estimand weights blocks equally. Publish the condition distribution and raw scene counts as well. For each seed show paired wins, losses, ties and unresolved labels. If averaging seeds, average their contrasts within each block first. Never multiply physical replication by the number of model seeds.

#### Diagnostic measures

- **Executed regret.** Report $\max_u y_{biu}-y_{bi,u^M_{bi}}$ alongside the fraction of starts with any seated alternative. A zero on a universally failed set is zero regret and a task failure.
- **Correct direction.** Count the matched crossovers with both preferences correct. Also count unnecessary switches under physically verified nuisance edits. Separate a two-way switch from one lucky flip.
- **Absolute scores.** Use mean squared probability error over every branch, selected-action reliability, and a summary restricted to failed sets. Show positive and negative error rates. A low Brier score alone mixes discrimination and calibration.
- **Reuse cost.** Count new placements, repeated executions, upstream training recollections, verification trials, model updates and old-task regressions separately.

#### Sample planning and stopping

**Verified** · The fresh A/B/C cohorts contain only 4, 4 and 6 reset blocks. Report their counts descriptively. **Proposed** · For future confirmation, declare a smallest useful gain $\delta$ and estimate block variability $s_d$ on separate development data. A rough two-sided 5% level, 80% power planning value is $B\approx(2.8s_d/\delta)^2$. Validate by simulation with the observed discrete paired structure and precommit the final block count before test access. Use paired block resampling when enough independent blocks exist. With very few, show each block and avoid precise population claims.

<!-- page: s17-3 -->

<a id="s17-3"></a>

### 17.3 Development configuration and cost

**Proposed**

These are **proposed engineering settings**, supplied to make the first comparison reproducible. They are separate from the archived protocol. Revise them on development data only and freeze the final configuration before confirmation.

| Component | Initial specification and reason |
|---|---|
| Reference teacher | Use the corresponding v3 seed for every student. Freeze R, V and Q. Record hashes and verify the 224 training IDs. Never generate teacher labels from a test nest. |
| Student inputs | Use 128-pixel crops, the same nine joints, kinematic tip, normalized command, goal and allowed base features. A direct student gets the nest as well. First match the frozen feature access of G. |
| Sampling | If all 144 qualify, one pass per epoch, shuffled in batches of 16. Pair each with one training nest using a published seed. Reuse the same order in both arms. Record all rejected pairings. |
| Fit budget | Start at 45 epochs, 405 optimizer steps, AdamW at 0.001, weight decay 0.0001 and gradient norm limit 5. Log the parameter count and actual compute for each arm. |
| Loss | Keep the existing grip objective for the structured arm. Give the direct arm soft cross-entropy against the identical teacher. Compare the optional contrast term separately. |
| Selection | First compare the final checkpoints at fixed cost. For a secondary selected-checkpoint result, allow both arms the same number of validations against the same held-out teacher scores. Keep executed tests closed. |
| Candidate discovery | Compare no extra coordinate with one or two, using hand RGB, finger history or both. Use grouped internal folds, a constant observation cutoff and the same training budget for a generic residual. |
| Decision | Evaluate −12, +12 and +32 mm in that order with the fixed executor. Resolve exact ties toward the lower offset. Retain every alternative and log its outcome. |

*Table 37. Development configuration and cost.*

For a first physical qualification, use two hold preparations, two guide settings and three repeated blocks, giving **12 placement attempts per tested contrast**. Repeat the design with a nuisance-only change if the first contrast is supported. This is a feasibility check. It has no power claim. Determine the confirmation budget from independent development variability as described in [§17.2](#s17-2).

<!-- page: s18 -->

<a id="s18"></a>

## 18 Order of development and stop rules

**Proposed**

#### Spend evidence in the order that resolves uncertainty

| Order | Work and artifact | Go, stop or redirect |
|---|---|---|
| 0 · Reproduce | Restore seals. Match 54 C choices, then D1 when available. Write a clean inventory. | Stop on a changed winner or unexplained lineage mismatch. |
| 1 · Match students | Build the common teacher interface, schedule, direct control and baseline G. Save parity checks, development losses and actual costs. | Resolve unequal information or unsupported pairs before collection. |
| 2 · Diagnose | Run the I4 offline comparisons and I3 descriptive checks on development. Lock the competing explanations. | If the bank has no opportunity, study coverage. A ranking fix cannot recover that miss. |
| 3 · Qualify | Test a controlled guide and a nuisance change. Include held-out repeats. Attempt I2 scorer-only repair. | If it suffices, report fixture adaptation. Keep the old R/G. |
| 4 · Localize | Test I5 if the teacher is sound but forecasts distort margins. Test I1 only for supported multimodality. | Retain the smallest version that meets the registered goal. |
| 5 · Test the question | Only for residual hand ambiguity, run [§15](#s15) with new development evidence and no new pickup training data. | If the detail is unavailable or unpredictable, document the limit. |
| 6 · Confirm | Freeze the best eligible method, direct and mechanism controls. Execute fresh blocks. Publish raw outcomes and retention. | A failed comparison remains a result. Retire the cohort for selection. |

*Table 38. Order of development and stop rules.*

**First development unit** · Create a new package with contracts, a teacher loader and one paired batch. Check two fixtures from permitted training data, one command normalization, one hand target and the direct logit. Hash parent tensors before and after a learner update. Only then scale to the pilot.

**Conditional work** · A learned motor controller, new action family, hardware transfer, camera replacement, new sensor or continual deployment changes the comparison. Study each under a distinct protocol after the first-choice question is resolved.

<!-- page: s18-1 -->

<a id="s18-1"></a>

### 18.1 Selection algorithm and test isolation

**Proposed**

#### Stage 1 · Resolve the existing ambiguity

Create a new experiment directory. Reuse the published loaders, v3 model hashes and fixed motor library. Pin the same pickup and nest training IDs. Adapt the direct-ranker trainer to consume the repaired teacher through its actual R, V and Q interfaces. Cache only frozen teacher outputs, keyed by version, observation, augmentation policy and nest. Compare rankers on development, freeze them, then issue choices once for fresh starts.

#### Stage 2 · Localize the deficit

When an error repeats, evaluate an observed-hold substitution for all alternatives. Train a same-reader scorer repair on placement training data. If that repair closes the deficit, leave the archive and forecaster unchanged. If a residual distinction remains, qualify a matched preparation intervention and collect the same allowed amount of evidence for each competing learner.

#### Stage 3 · Admit one new target

The [offline selector](#s21-12) implements the candidate screen. Promotion on fresh physical decisions remains proposed.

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

#### Preserve the project boundary

Do not reopen the stopped C splits to rescue the original hypothesis. Create a new named protocol with disjoint starts for a changed question. Keep the original C records as confirmation evidence. The [offline pilot](#s21-5) used archived records only. A [separate development study](#s21-6) executed new starts. Target discovery remains open.

<!-- page: s18-2 -->

<a id="s18-2"></a>

### 18.2 What can change the project claim?

**Proposed · Unresolved**

#### Register the decision before seeing confirmation results

Identify one primary contrast, one independent unit and the smallest worthwhile improvement $\delta$. Choose one of two claims before the test. For superiority require a positive paired effect with the registered uncertainty criterion and a point estimate at least $\delta$. For reuse efficiency predeclare a noninferiority margin, a cost unit and a minimum cost reduction. A nonsignificant difference alone establishes neither equality nor noninferiority.

| Result on fresh data | Warranted statement | Next action |
|---|---|---|
| Direct student matches with equivalent cost and adequate precision | Explicit hand forecasting has no established decision advantage in this setting. | Retain the simpler method or test a separately registered reuse benefit. |
| Scorer-only repair matches | A new constraint was learned with the previous grip information. | Test a different, physically qualified ambiguity. |
| New reading helps placement but fails prediction | A downstream observation was identified. | Restrict it to later monitoring or study the missing pre-contact cue. |
| Prediction improves without a changed decision | Teacher fidelity improved. | Inspect the action bank and crossover opportunity. |
| Gain survives removal, geometry, direct and retention tests | Evidence for a useful change of predictive target within the tested family. | Replicate with new constraints and disclose the scope. |
| Calibration improves on failed sets only | Reliability improved at registered coverage. | Keep success and risk claims distinct. |

*Table 39. Interpretation of the possible outcomes on a fresh test.*

#### Open registration fields

**Unresolved** · Choose target fixture family, independence of reset blocks, uncertainty method, numeric gain or noninferiority margin, retention cap, nuisance tolerance, minimum data support and test size using development evidence. Record them, with exclusions and costs, in the locked protocol. The historical A/B/C thresholds in [§20.1](#s20-1) have different purposes.

Archive negative outcomes with the same branch-level records and decision rationale as a positive result. A new post hoc hypothesis starts a new experiment. Preserve the earlier denominator.

<!-- page: s19 -->

# Part VII · Evidence and continuation

<a id="s19"></a>

## 19 Evidence-to-claim register

**Verified · Observed limitation**

Evidence identifiers lead to [§19.1](#s19-1) and [§19.2](#s19-2). Claim IDs remain stable when section numbers change. Each status change needs linked evidence and a version entry.

| ID and status | Claim and scope | Evidence or missing test |
|---|---|---|
| C01 · Verified | The motor routines are fixed. The learned decision selects an offset before contact. | S1, S3–S6, S11. Inspect the actual scorer and command path. |
| C02 · Verified | A placement-trained measurement can label old handoff observations. G learns from the 144 earlier pickup training records. | S2, S4, S5, S10. Reader and adapter checksums constrain the pairing. |
| C03 · Verified | On the fresh simulated panels v3 selected a seat whenever a tested command seated. | S7, S11, D1. 24/24, 24/32, 14/18 per seed. RGB and PhysX endpoints differ. |
| C04 · Verified | Changing the destination crop can change the command at fixed forecast. | D2. Directed substitutions on A, with a matched sham. |
| C05 · Observed limitation | The last reader and forecaster update is weakly identified. | D1. Frozen pair agrees on 220/222 readings. B/C control application is retrospective. |
| C06 · Observed limitation | High absolute scores persist when every tested command fails. | D1 and S11. Twelve B/C starts. |
| C07 · Observed limitation | The proposed adaptation failure on C failed its repeatability criterion. | S11. No C training or locked adaptation result. |
| C08 · Verified in part | Selective forecasting preserved protected wins. A simpler gated lookup matched or beat it. No new target qualified. | [§21.5](#s21-5)–[§21.36](#s21-36). Development only. |
| C09 · Hypothesis | A learned missing hand distinction improves first decisions and survives simpler controls. | Require placement evidence, advance prediction, paired benefit and retention. |
| C10 · Unresolved | Generalization beyond these fixtures, learned motor skills and hardware. | Requires new protocols, actions and evidence. |

*Table 40. Evidence-to-claim register.*

The primary scope is simulated manipulation under a fixed command bank. Keep task success, ranking opportunity, calibration, learned representation and controller validity as separate claims.

<!-- page: s19-1 -->

<a id="s19-1"></a>

### 19.1 Source map for the verified implementation

**Verified**

The paths below are relative to the checkout root. The report folder under `reports/ReviseWAM-2026-12-12/evidence/` includes a machine-readable source index with digests. Restore the accompanying experiment archive to inspect records excluded from Git. The source revision for this specification is **87b841c6b1b996ee8610c92bac121f1b1ea9427f**.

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
| S11 | Fresh B and C decisions, branches and gates | `outputs/fixture-b-zeroshot-v1` and `outputs/fixture-c-milestone2-v1` · `training/fixture_b_zeroshot` and `training/fixture_c_milestone2` |

*Table 41. Source map for the verified implementation.*

Historical proposals in `docs/` and the development ledger explain intent. For current status use the corresponding sealed report, especially for the final two fixtures.

<!-- page: s19-2 -->

<a id="s19-2"></a>

### 19.2 Offline diagnostics and reproduction

**Verified · Observed limitation**

D1–D3 live under `reports/ReviseWAM-2026-12-12/evidence/`. Use the recorded Linux checkout and its restored companion data. The reference audit used Python 3.11, PyTorch 2.7.0+cu128 on CPU, NumPy 1.26.0 and OpenCV 4.11.0. Follow `handoff/README.md` for the archive and offline dependencies. A Git-only checkout lacks the RGB, checkpoint and physical receipt data.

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

**D1 · Decision replay.** `replay/choices.csv` contains 888 rows, one for each of 74 starts × three seeds × four checkpoints. `replay/branches.csv` has 2,664 command rows, with forecast and observed codes, outcomes and the original score when sealed. The v3, v2, original and frozen-reader models share outcomes. The control is explicitly marked retrospective on B and C. A uses the stored blind labels without re-annotating them.

**D2 · Nest substitution.** The 288 rows in `replay/nest_swap.csv` cover four models × three seeds × 24 directed A queries. The opposite and same-layout scores each reuse the source’s forecasts. No swapped input was sent to the simulator.

**D3 · Parameter check.** `weights.py` reconstructs same-seed initial base modules and checks stored tensors. The old fusion weights match initialization. This check does not measure the effect of changing their training.

#### Numerical scope

All 222 primary choices matched. On A the maximum absolute v3 weighted-score difference was 0.000342 or less. CPU replay follows the original single-command shape. The historical launcher could select CUDA. Exact cause of the score differences was not isolated. The B/C sealed branch comparisons passed a tolerance of 0.000001. All 168 terminal verdicts checked from the distinct A audit and the B/C panels matched. Twenty targeted tests passed. The historical full-filesystem metadata snapshot test was outside this audit. See the companion README for the exact exclusions.

<!-- page: s19-3 -->

<a id="s19-3"></a>

### 19.3 Experiment reports and frozen directories

**Verified**

All paths in this table start at `outputs/`. The archive index in `handoff/rack-archive-paths.txt` lists other prerequisites. For the seven named studies ending in a results directory, open `results/REPORT.md` under each root. Inspect flags in the corresponding code before interpreting a pass.

| Study root | First evidence to open | Decision or boundary |
|---|---|---|
| `wm-full-v1` | `train_summary.json`, `split_verification.json` | Original split, configuration, teacher and controls |
| `sealed-transfer-v1` | `REPORT.md`, `freeze.json`, `decisions.sha256.json` | Original smaller B/C tests |
| `guide-reversal-v1` | Results report and `training/guide_reversal` | Geometry-disjoint study stopped at development |
| `known-geometry-vq-v1` | Results report and `models/selection.json` | V/Q repair under known geometry |
| `breakaway-hold-repair-v1` | Results report | Eight-trial smoke stop |
| `breakaway-hold-repair-v2` | Results report and `models/rvq` | Extreme holds added, close margins remain |
| `breakaway-hold-repair-v3` | Results report, `results/commands.log`, `results/prepickup.json` | Deep holds, R/V/Q repair and G refit |
| `fixture-b-zeroshot-v1` | Results report, `results/fixture_b.json` | Fresh B transfer. Rule tie. |
| `fixture-c-milestone2-v1` | Results report, `results/fixture_c.json` | Only confirmation completed |

*Table 42. Experiment reports and frozen directories.*

For v3 A, `prepickup/` contains `manifest.json`, `starts/`, `decisions.json`, `decisions.sha256.json`, `trials/` and `scoring/`. For fresh B/C these live directly under their respective roots. Each has its own precommit record. Preserve both the start and branch evidence.

The A video discrepancy is documented separately in `breakaway-hold-repair-v3-replay/TROUBLESHOOTING.md`. The later terminal audit lives in `fixture-a-terminal-gt-audit/summary.json`. These records cannot replace the original 72 A visual labels.

<!-- page: s20 -->

<a id="s20"></a>

## 20 Checkpoint registry and frozen configuration

**Verified**

All model paths below are relative to `outputs/`. Replace the final `s` placeholder with seed 0, 1 or 2. Preserve punctuation in directory names. The fingerprints are the first 12 hex digits of SHA-256 for identification. Verify complete digests through the original seals.

| Alias | Parent folder or bundle |
|---|---|
| Base | `wm-full-v1/seed_s/bundle.pt` |
| v2 | `breakaway-hold-repair-v2/models/rvq/` |
| v3 | `breakaway-hold-repair-v3/models/rvq-v3/` |
| Frozen-reader control | `breakaway-hold-repair-v3/models/vq-v3-frozen-r/` |

*Table 43. Model directories relative to the checkout output root.*

| File or component | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Base bundle | `99d3674bcf6f` | `157d9e5c8fae` | `24097ad3dc5e` |
| v2 R/V/Q | `cc911123ff39` | `b629aab975a9` | `2f302930d276` |
| v2 G | `814fb2d709a7` | `77998705b7c7` | `56fbebcec736` |
| v3 R/V/Q | `0e9cec94eec2` | `444316f2d0fc` | `9d84e400f219` |
| v3 G | `a9a0a900cd4f` | `ccb0f7889a87` | `b6a93053e5c1` |
| Control head file | `e96cb567e13b` | `fe3bac40ad12` | `687751be0bf4` |

*Table 44. Checkpoint digest prefixes by seed.*

Read `seed-s.pt` for a repair head and `adapter-seed-s.pt` for its forecast. The control uses the v2 adapter and frozen reader with the control's own repaired head. Check `base_bundle_sha256`, `reader_checkpoint_sha256`, arm tag and seed on the appropriate pair. Load the control through the v3 control path. Never pair its filename with the v3 adapter by convention.

#### Seals and split identities

Verify `wm-full-v1/checkpoint_verification.json`. In the repair roots use `results/verification.json`, `models/downstream-seal.json` and `models/adapter-seal.json`. The v3 `splits.json` begins `446bebefb865` and `models/pool-a-membership.json` begins `fe3d633ff675`. `verify_archives` checks the corresponding sources and outputs. The control's retrospective B/C use is documented by D1.

<!-- page: s20-1 -->

<a id="s20-1"></a>

### 20.1 Original thresholds and stopping decisions

**Verified**

#### Training and development

The original bundle uses latent widths 64, 4 and 32 for base, hand and fixture. Batch size is 16, augmentation is enabled and `use_base_z` is false. Training uses 35 base epochs, 45 requested reader epochs with a minimum of 300 steps, 45 adapter epochs, 35 baseline epochs and 20 replay epochs. Read actual ID files even when a generic split fraction appears in the saved config.

For v3 use `training/breakaway_hold_repair_v3/protocol.py`. Smoke, deep train and deep development use schedule seeds 473000, 473001 and 473002. The frozen training strata draw 6/3/3/4 per batch. Evaluate steps 0 to 600 by 50. Require three qualifying blocks per nominal and deep test, old Brier at most 0.08 and minimum relevant reader distances of 0.50. The corresponding margins are 0.20 and 0.25. Adapter gates use cosine at least 0.95, MSE at most 0.08 and minimum predicted close-pair separation 0.50. Two seeds must pass the relevant gates.

#### Decision evaluation

| Panel | Recorded requirements | Result |
|---|---|---|
| Fresh A | At least 20/24, at least three per cell, beat +12 and prior V/Q, OI-close and IO-free/far median margins at least 0.25. Two qualifying seeds. | Passed. All three seeds seated 24. |
| Fresh B | At least 16 viable starts and 90 lift/arrival branches. Reach 85% of the measured ceiling rounded up, beat original, no-grip, direct and constants, match or beat joint, Brier ≤0.15 and better than original and joint. Two seeds required. | Passed. Ceiling 24 implies at least 21. RGB rule tied. |
| C confirmation | At least 51 transport outcomes and 12 viable starts. On close starts require +12 seat, +32 miss, both transported, selected +32 on at least two resets for each of at least two seeds. | Physical support passed. No seed qualified for revision. |

*Table 45. Original thresholds and stopping decisions.*

C split seeds 475001–475004 identify six confirmation, four adaptation-training, two adaptation-development and six locked-test blocks respectively. Only confirmation was evaluated. Do not convert planned blocks into reported trials.

<!-- page: s20-2 -->

<a id="s20-2"></a>

### 20.2 Restore and verify a working research checkout

**Verified · Observed limitation**

#### What a new machine needs

Obtain the repository at revision `87b841c6b1b996ee8610c92bac121f1b1ea9427f` or a later revision that preserves those sealed paths. Keep these two master files and the 12 December research package with the checkout. The separate `handoff/rack-research-2026-12-11.tar.zst` is 5,103,563,055 bytes. Its SHA-256 is

~~~text
92d34939661592b764a8bb499a83358eab13f51719cbbc4a57590c567bb0f06a
~~~

It contains selected ignored outputs, model weights, simulation assets and reading material. The smaller `reports/ReviseWAM-2026-12-12.zip` carries the original audit evidence, graphs and scripts. It cannot supply the simulation archive.

#### Fresh checkout only

Use an isolated Linux Python 3.11 environment. Inspect `handoff/README.md` and verify free disk for both compressed and extracted data. Extract into a clean checkout before any edits. Archive entries overlap some tracked collectors. Preserve mtimes. Skip extraction entirely on an already restored working tree.

~~~bash
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r handoff/requirements-offline.txt
(cd handoff && sha256sum -c rack-research-2026-12-11.sha256)
tar --zstd -xf handoff/rack-research-2026-12-11.tar.zst
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m handoff.replay_choices
~~~

**Verified** · The companion checksum matched and the CPU command reproduced 54 sealed grasp choices across 18 C scenes on the restored research host. This does not rerun physics. If seals fail, compare the exact paths and restore the matching version separately.

**Observed limitation** · This edition did not reproduce installation on a clean machine. New capture needs an RTX-capable environment. The reference stack uses Isaac Sim 5.1.0.0, Isaac Lab 2.3.2 and PyTorch 2.7.0+cu128. See `handoff-runtime-2026-12-11.json`. Historical launchers may contain absolute paths.

<!-- page: s21 -->

<a id="s21"></a>

## 21 Research decisions and version history

**Verified · Proposed**

#### Why the design changed

| Record | Decision and supporting reason | Consequence for continuation |
|---|---|---|
| 5 Dec 2026 · `docs/consequence-discovery.md` | Distinguish choosing a known consequence, repairing a decision and discovering a missing measurement. | Treat discovery as an open objective. Historical scores are discussion shorthand. |
| Design stage · `docs/architecture-review/` | Study how later placement feedback could affect the earlier grasp. A clearance-transfer pilot was also proposed. | Read proposals as intent. Follow actual study receipts for execution status. |
| Initial transfer · S9 | Original C failed all six first choices despite a seated +12 alternative in each. | Check a conditional change in which grip works. |
| Guide studies · S7 | A proposed new geometry failed to produce the required reversal. A known-geometry repair recovered observed ordering. | Separate the feasibility of a physical task from the quality of the learner. |
| Repairs · S10 | The first intervention failed its smoke test. Extreme holds and deeper preparations changed support in successive studies. | Keep aligned controls and record train versus diagnostic evidence. |
| 11 Dec 2026 · S11 | B passed and tied a geometry rule. C lacked its required repeated miss. | Preserve the frozen record. A fresh intervention needs independent blocks. |
| 11 Dec · `7e3827c`, `87b841c` | Packaged the rack pipeline and introduced the ReviseWAM name. | Retain historical paths and hashes. |
| 12 Dec · D1–D3 | Replayed choices, tested the earlier grip pair, changed only the crop and inspected base tensors. | Prioritize the matched teacher comparison. |

*Table 46. Research decisions and version history.*

#### Editions of 12 December 2026

**1.0** consolidated the verified report, five proposals and development reference. Discovery spans the five innovations. **1.1** added the [matched pilot](#s21-5). **1.2** added [executions](#s21-6).

**1.3** added [coverage](#s21-7) and [qualification](#s21-8). **1.4** tested [paired clearances](#s21-9). **1.5** audited [arrival](#s21-10). **1.6** tested [alignment](#s21-11). The reader and routines stayed fixed.

**1.7** added [target selection](#s21-12) and [camera checks](#s21-13). **1.8** added the [revision test](#s21-14). **1.9** added [internal diagnostics](#s21-15). **1.10** added the [encoder comparison](#s21-16). **1.11** added [grip diagnostics](#s21-17). **1.12** added [matched placement practice](#s21-18). **1.13** added [sliding practice and the inference audit](#s21-19). **1.14** added the [archive forecast test](#s21-20). **1.15** added the [frozen IO replication](#s21-21).

#### Editions of 13 December 2026

**1.16** added [sensor timing](#s21-22). **1.17** added the [prospective warning test](#s21-23). **1.18** added the [pre-pickup comparison](#s21-24). **1.19** added the [v1.0 implementation with DINOv2](#s21-25). **1.20** added the [learning redesign](#s21-26). **1.21** added the [frozen camera comparison](#s21-27). **1.22** added the [Pool A audit](#s21-28). **1.23** added the [Pool A2 pilot](#s21-29). **1.24** added the [physical isolation study](#s21-30). **1.25** added the [frozen placement study](#s21-31). **1.26** added the [independent replication](#s21-32). **1.27** added the [multi-regime qualification](#s21-33). **1.28** added the [proposed Phase 3B blueprint](#s21-34). **1.29** added the [G-only comparison and retention decision](#s21-35). **1.30** adds the [selective revision test](#s21-36) to Markdown only. The PDF stays at v1.8. These studies extend C08. The incumbent remains unchanged.

The v1.0 archive is `outputs/revision-study-baseline-20261212/`. The v1.1 editions are in the [execution study](#s21-6) under `parent-edition/`. For v1.2 through v1.14 use `outputs/revision-study-baseline-v1.X-20261212/` with the corresponding minor version. The v1.15 and v1.16 archives are `outputs/revision-study-baseline-v1.15-20261213/` and `outputs/revision-study-baseline-v1.16-20261213/`. The v1.17 archive is `outputs/revision-study-baseline-v1.17-20261213/`. The v1.18 archive is `outputs/revision-study-baseline-v1.18-20261213/`. The v1.19 archive is `outputs/revision-study-baseline-v1.19-20261213/`. The v1.20 archive is `outputs/revision-study-baseline-v1.20-20261213/`. The v1.21 archive is `outputs/revision-study-baseline-v1.21-20261213/`. The v1.22 archive is `outputs/revision-study-baseline-v1.22-20261213/`. The v1.23 archive is `outputs/revision-study-baseline-v1.23-20261213/`. The v1.24 archive is `outputs/revision-study-baseline-v1.24-20261213/`. The v1.25 archive is `outputs/revision-study-baseline-v1.25-20261213/`. The v1.26 archive is `outputs/revision-study-baseline-v1.26-20261213/`. The v1.27 archive is `outputs/revision-study-baseline-v1.27-20261213/`. The v1.28 archive is `outputs/revision-study-baseline-v1.28-20261213/`. The v1.29 archive is `outputs/revision-study-baseline-v1.29-20261213/`.

<!-- page: s21-1 -->

<a id="s21-1"></a>

### 21.1 How to maintain the two editions

**Verified · Proposed**

The authoritative text is `REVISEWAM_ARCHITECTURE_MASTER.md` in the checkout root. Its generated reading copy is `REVISE_ARCHITECTURE_MASTER.pdf`. Keep these spellings. The generator in `docs/build_revisewam_master.cjs` is tooling only. Never edit the PDF directly.

#### Edit and build

1. Keep each `page` marker with its section anchor and heading. Preserve existing claim IDs. Add a new local source or linked primary reference for any new verified claim. Use a specific observation when recording a limitation. Leave a proposed setting classified as proposed until implemented and checked.
2. Link every numbered section in the contents with its exact heading. Keep the figures under `reports/ReviseWAM-2026-12-12/figures/` available. The two proposed flow diagrams are editable Mermaid code in this Markdown. Use dollar delimiters for math. Split long material at a logical boundary.
3. From the repository root use Node 24 with Poppler’s `pdfinfo` and Chrome or Chromium. Set `CHROME_BIN` if the executable is elsewhere. The following installs the print dependencies outside the project tree.

~~~bash
build_env=$(mktemp -d)
npm install --prefix "$build_env" --ignore-scripts --no-audit --no-fund \
  markdown-it@14.1.1 katex@0.16.47 mermaid@11.12.2 playwright-core@1.56.1
export NODE_PATH="$build_env/node_modules"
node docs/build_revisewam_master.cjs
node docs/build_revisewam_master.cjs --check
~~~

#### Review before distributing

The generator validates headings, targets, math, figures and page fit, and includes a fingerprint of the canonical source. Use `--check` to compare inputs with the generated edition. Review rendered diagrams, dense tables, equations, hyperlinks and the final page. Publish both files in the same change. The PDF can be read independently. Rebuilding requires the generator, report figures and the listed packages.

**Unresolved** · If a future design conflicts with a sealed run, preserve both versions and their scopes. The master specifies what to build next. The run protocol states what was actually tested.

<!-- page: s21-2 -->

<a id="s21-2"></a>

### 21.2 Corrections to the inherited proposals

**Observed limitation · Verified**

This specification replaces the earlier assessment’s local architecture and performance narrative. It preserves the question that motivated the study, then checks the proposed mechanisms against the software and measurements actually available.

| Earlier pages | Claim examined | Finding and replacement |
|---|---|---|
| 1–3, 9–12 | A frozen DINO backbone and vector-quantized skill planning | The rack path uses learned visual stems. V is the fixture encoder and Q the seating scorer. The grip code is continuous. The three commands are supplied. See [§3](#s3). |
| 2–5, 10–11 | A recurrent visual-force policy replaced a TD-MPC2 rack controller | The historical cube study and fixed rack skills have different tasks. v3 changes training coverage and predictions. The rack controller uses calibrated vision, joint feedback and scripted commands. |
| 4–5, 13–15, 23 | A 300-trial success series from 42.0% to 98.3%, drift and torque curves, friction, depth noise and latency sweeps | Unsupported by the named runs. The first smoke gate stopped after eight trials. The v2 and v3 first-choice panels each contain 24 starts and 72 branches. No recovery radius follows. |
| 6, 11, 13–14 | A 120-trial label correction study, 17 specific corruptions and seat error falling from 3.42 to 0.68 mm | The actual focused audit uses 18 executions. The failed video and later audit are distinct. See [§3.6](#s3-6). |
| 7–12, 18–22 | Guide reversal means rollback. Online adaptation already works. | The guides are physically repositioned to change which hold works. C stopped before updates. See [§4](#s4). |
| 14–22 | Three numbered questions attributed to the project’s discovery note | The note discusses candidate measurements, tracking, interventions and evidence for retaining a prediction. Sections 7–11 assess the five proposals independently. |

*Table 47. Page numbers refer to the supplied 27-page PDF “RelayWAM Novelty and Method Innovation.” The excluded measurements should not be reused in a manuscript.*

One additional comparison matters. The published TD-MPC2 evaluation includes sparse-reward tasks [36]. The weakness observed in an earlier local cube checkpoint cannot justify a general claim that the algorithm requires dense rewards.

<!-- page: s21-3 -->

<a id="s21-3"></a>

### 21.3 Rejected shortcuts and unresolved assumptions

**Observed limitation · Unresolved**

#### Decisions to retain unless new evidence changes them

| Approach | Why it was set aside | Evidence that would reopen it |
|---|---|---|
| Read V/Q as a discrete policy | Stored modules exchange continuous features and scores. | A separately implemented discrete transition experiment with directed reach tests. |
| Treat the last v3 update as proof of discovery | The frozen pair almost always ties it. Practice coverage, initialization and objective also changed. | Controlled held-out hand interventions and a matched old-state repair. |
| Train on confirmation misses to rescue C | The gate failed and those labels have already been inspected. | A new design with disjoint blocks and an explicit adaptation split. |
| Count all-failed sets as successes because regret is zero | No candidate successfully seated. | A new action bank warrants a separate evaluation. |
| Infer physical cause from latent dimensions or attention | Multiple transformations and visual shortcuts fit the same labels. | Controlled variation and independent measurement of the named quantity. |
| Claim safe rejection after a fixture shift | Calibration data do not establish target exchangeability. | An appropriate new calibration or robustness study. |
| Infer a stationary intervention from matching reset ID alone | Realized contacts and initial state can vary. | State, timing and repeat checks at the actual branch point. |

*Table 48. Rejected shortcuts and unresolved assumptions.*

#### Open research questions

**U1** · Does the reusable grip target outperform matched direct utility or save placement practice when the destination changes? Test [§17](#s17) first.

**U2** · Can a new hand detail survive equal-capacity scorer repair and still be predicted from the old observations? A positive downstream residual is only the first test.

**U3** · Are current failures primarily due to action coverage, partial observability or learnable miscalibration? Separate failure opportunity from confidence before collecting.

**U4** · Which intervention changes only the intended physical factor while leaving the handoff comparable? Qualify both the requested and realized state. No current evidence settles the hardware or arbitrary-geometry question.

<!-- page: s21-4 -->

<a id="s21-4"></a>

### 21.4 First session after handoff

**Verified · Proposed**

#### Read in this order

1. **Identify the checkout.** Record `git rev-parse HEAD` and `git status --short`. Locate `README.md`, `DEVELOPMENT.md`, this specification and the archive inventory. Treat early project names as path aliases. Keep newer work intact.
2. **Recover the mechanism.** Read [§3](#s3) through the worked example, [§4.4](#s4-4) through [§4.6](#s4-6), and the integration diagram in [§5](#s5). Follow a single candidate through `start_batch`, `score_sensors`, `choices`, the controller and the evaluator.
3. **Establish provenance.** Use [§20.2](#s20-2). If original data are unavailable, use `python3 evidence/summarize.py evidence/replay` inside the smaller report folder. Label that work as a table check. It does not establish checkpoint or physical reproduction.
4. **Choose one unit of work.** Check the table below against the live tree. Start at the first incomplete step. Use separate output locations. Avoid changing historical files verified by the handoff. Decide how each result could falsify its motivating claim.
5. **Close the session.** Record changed code and protocol hashes, artifacts, sample counts, missing evidence, results, tests run or skipped, the next decision and any claim-status change. Update [§21](#s21) and rebuild the synchronized editions.

| Work item at v1.30 | Status | Immediate continuation |
|---|---|---|
| Archived pathway and seals | Verified on the restored host | Reconfirm the matching environment. |
| Frozen-reader contrast and crop test | Verified retrospectively where indicated | Use as diagnostics only. |
| Matched students | [Executed](#s21-6) | Keep both direct controls and the incumbent. |
| Arrival alignment | [Tested](#s21-11) | Keep the reader and motors fixed. Qualify winning alternatives before training. |
| Target selection | [Screened](#s21-12) | No candidate qualified. Keep the [§16.1](#s16-1) criteria. |
| Revision choice | [Tested](#s21-14) | Keep v3. Separate forecast repair from lack of a successful command. |
| Internal transfer | [Replayed](#s21-15) | Retain the RGB and frozen-base comparisons. |
| Encoder transfer | [Replayed](#s21-16) | Keep both DINOv2 candidates as frozen references. |
| Grip scoring and forecasting | [Phase 3C executed](#s21-36) | Keep v3. Test whether the existing code supports predicting a failure to release on independent data. Three-way attribution remains unresolved. |

*Table 49. Development status after the controlled fixture studies.*

**Primary question** · Can a detail learned from a later placement make a better first grasp possible using the same old pickup records, after simpler explanations have been given the same evidence?

<!-- page: s21-5 -->

<a id="s21-5"></a>

### 21.5 Matched-student development pilot

**Verified · Observed limitation**

The [pilot report](reports/revision-study-pilot-20261212/README.md) records the first implementation of [§14](#s14). A paired 16-example update passed for each arm and seed. All 138 frozen tensors per seed remained unchanged. The 38 package tests passed. A fresh process reloaded all nine fitted endpoints and reproduced the development scores.

#### What the students learned

The support screen retained 103 of 144 training pickups and 27 of 36 development pickups. All six side and command combinations remained present. Each arm took 315 updates over 45 epochs. Development used one compatible nest per retained pickup and seed. Each target is the frozen teacher’s score for the recorded hand and a separately recorded nest.

| Student | Seed 0 MSE | Seed 1 MSE | Seed 2 MSE | Mean MSE |
|---|---:|---:|---:|---:|
| Structured grip forecast | 0.03391 | 0.00002 | 0.19025 | 0.07473 |
| Direct utility | 0.21174 | 0.16596 | 0.21150 | 0.19640 |
| Direct with auxiliary grip loss | 0.12926 | 0.00022 | 0.04720 | 0.05890 |

*Table 50. Squared error against the teacher’s seating probability. Lower is closer. The 27 pickups come from two development sessions.*

#### Limits of the offline pilot

A post hoc check varied the nest image over every compatible development combination. Direct utility chose −12 mm on 4,215 of 4,248 queries across seeds. Both grip-supervised arms changed their preferred command for every pickup under at least one substitution. No crossed command was executed.

Keep the incumbent and both controls. The smaller average error of the auxiliary direct arm and the variation across seeds leave the value of explicit forecasting open. The [next study](#s21-6) executed fresh three-command panels with independent settled verdicts. The earlier B/C cohorts remain closed.

**Local evidence** · `outputs/revision-study-pilot-20261212-v1/` · Protocol SHA-256 prefix `0f9e5b692aae` · [Readback](reports/revision-study-pilot-20261212/readback.json) · [Branch scores](reports/revision-study-pilot-20261212/coverage.json)

<!-- page: s21-6 -->

<a id="s21-6"></a>

### 21.6 Fresh development executions

**Verified · Observed limitation**

The [Stage 2 study](reports/revision-study-stage2-20261212/README.md) used three fresh reset blocks on the known B geometry. Each block covered six conditions. All choices were sealed and independently reproduced before the first motion. The 54 simulated executions were shared by every method. All lifted and arrived. The evaluator recomputed every verdict 45 ticks after withdrawal.

| First-choice seats out of 18 starts | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| Structured grip forecast | 11 | 11 | 7 |
| Direct utility | 4 | 4 | 4 |
| Direct with auxiliary grip loss | 11 | 11 | 11 |
| Prior v3 incumbent | 11 | 11 | 11 |

*Table 51. Development only. Exactly 11 starts had a successful command. The gap-aware RGB rule selected all 11 and matched the auxiliary student and incumbent on every choice.*

#### I3 · Can any command succeed?

Seven starts had no seated alternative. Five were on the left. The structured model still gave its preferred command a weighted score between 0.811 and 0.889 across those starts and seeds. All 21 affected branches failed the flushness check. Seventeen also had insufficient jaw opening at the terminal reading. No warning threshold was fitted.

#### I4 · Did the forecast cause a missed opportunity?

Replacing the structured forecast with the measured arrival code rescued all four avoidable misses for seed 2 on right-side close-stop starts. The same substitution lost one left-side success for seeds 0 and 2. Seed 1 was unchanged. A separate process reproduced the results from disk.

Keep the incumbent. The [follow-up study](#s21-7) checked placement and release on fresh matched starts. The three reset blocks do not establish a benefit from explicit grip forecasting at deployment. Earlier B/C tests remain closed.

**Evidence** · [Executions](reports/revision-study-stage2-20261212/executions.csv) · [Choices](reports/revision-study-stage2-20261212/choices.csv) · [Protocol](plans/revision-stage2.md) · Decision seal prefix `be69fa9a44df`

<!-- page: s21-7 -->

<a id="s21-7"></a>

### 21.7 When the destination interferes with pickup

**Verified · Observed limitation**

The [coverage study](plans/revision-coverage.md) compared free pickups on both sides and both lip positions in three new blocks. All 36 commands arrived. Nine seated. On the other 27, PLACE withheld release above its 24 mm height limit. The descent stopped on 24 vertical stalls and three lateral deviations. All 5,902 PLACE commands replayed exactly from recorded joint readings.

Two left, far-lip starts had a successful +32 mm alternative. The incumbent chose +12 mm in every seed. Substituting the measured grip recovered these two seats, although it cost one seat elsewhere for seeds 0 and 2. Three other starts had no seated alternative.

#### Shorten the base while keeping the seat fixed

The left rack lies in the path of the tab’s light-close slide. On three fresh paired resets we changed the base length symmetrically. The lip, guides, seat, stops and controller stayed fixed. All three commands ran for both lengths. The incumbent always chose +12 mm.

| Left rack, +12 mm command | Standard 142 mm | Short 104 mm |
|---|---:|---:|
| Measured fingertip travel | 24.8–25.1 mm | 27.1 mm |
| Tab travel during the slide | 8.2–13.2 mm | 27.1 mm |
| Wrist-estimated arrival offset | −4.4 to +1.7 mm | +12.5 to +12.8 mm |
| Seated starts | 0/3 | 3/3 |

*Table 52. The base edge moved 19 mm. Tab positions came from simulator logs isolated from scoring inputs, control and learning. None of the three commands seated on the standard base in this contrast.*

The measured arrival codes changed by 1.63–2.58 in Euclidean distance across matched pairs and seeds. The forecast changed by at most 0.024. The existing reader captured a difference the pre-pickup predictor missed. No contact force was measured.

[Interactive comparison](reports/revision-qualification-20261212/comparison.html) · [Executed branches](reports/revision-qualification-20261212/guide-executions.csv) · [Clearance probe](reports/revision-qualification-20261212/clearance-probe.csv)

<!-- page: s21-8 -->

<a id="s21-8"></a>

### 21.8 Testing guide sensitivity and choosing the next experiment

**Verified · Observed limitation · Proposed**

On the right, we held the lip at +32 mm and moved the two guide ends from (−24, +35) to (−35, +24) mm. The only successful command changed from +12 to −12 mm in all three paired blocks. The +32 command never seated. Both layouts had comparable measured grips for each of the two winning commands.

Three fresh blocks repeated the comparison with an outer rim guide present. We changed the finish of the working guides or moved the rim guide by 11 mm. The winning command reversed in all nine guide pairs. Across the 12 finish or rim comparisons, all three outcomes stayed the same. No method changed its choice unnecessarily.

| First-choice seats on the right | Guide study | With rim, all finishes and positions |
|---|---:|---:|
| Incumbent, structured and both historical scorers | 6/6 | 18/18 |
| Direct with auxiliary grip loss | 3, 6, 6 of 6 | 9, 18, 18 of 18 |
| Direct alone and gap-aware RGB rule | 3/6 | 9/18 |

*Table 53. Counts are per seed, shown separately when they differ. Each study used three reset blocks including a reserved repeat. Guide positions have precedents on A. These are development results on B.*

#### Decision under §18

Keep the incumbent. Even the original v2 scorer and reader handled these guides. No additional scorer was fitted. The left contrast in [§21.7](#s21-7) challenges the assumption in [§16](#s16) that a rack-free grip transfers unchanged when a destination is added.

The [144 archived training pickups](reports/revision-qualification-20261212/archive-training.csv) include free pickups and stop gaps of 0.8 and 40 mm. For all 18 left arrivals in the coverage study, the nearest training grip for the same side and command was farther away than the largest between-session nearest distance in training. This held for each reader seed. [Pooling commands](reports/revision-qualification-20261212/archive-pooled.csv) weakened that finding.

Test an RGB clearance predictor of the same grip code using the old archive alone. First establish fresh paired starts where +12 and +32 each win at different clearances. Report any new pickup training separately.

[Study report](reports/revision-qualification-20261212/README.md) · [Guide protocol](plans/revision-guide-qualification.md) · [Nuisance protocol](plans/revision-nuisance-qualification.md)

<!-- page: s21-9 -->

<a id="s21-9"></a>

### 21.9 Can a different grasp rescue a short slide?

**Verified · Observed limitation**

On the left far-lip rack, change only the centered base length within a reset pair. Keep the seat, guides, fasteners, lighting and controller fixed. Seal and independently reproduce choices before executing all three grasps. A pair qualifies if all six arrive, only +32 mm seats with less room and only +12 mm seats with more. Require two of three pairs including the reserved third.

| Study | Longer base | Shorter base | Qualifying pairs |
|---|---|---|---|
| [Initial design](plans/revision-clearance-design.md) | 154 mm · no seats | 104 mm · +12 alone on 3/3 | 0/3 |
| [Restricted replication](plans/revision-clearance-replication.md) | 142 mm · no seats | 104 mm · no seats | 0/3 |

*Table 54. Each study used six fresh starts and 18 Isaac Sim executions. The replication sampled near the two earlier +32 wins in [§21.7](#s21-7). Keep these development samples separate.*

#### What changed during pickup?

The tab moved 5.33–5.82 mm along the stroke on the 154 mm base, 8.43–8.74 mm on the 142 mm base and about 27.13 mm on both sets of short bases. An RGB edge measurement distinguished these regimes. All 36 branches arrived.

All three v3 seeds chose +12 throughout. Replacing predicted grip codes with observed arrivals changed the longer-base choices to +32. All six released. All six failed the footprint and flushness checks. In the [reserved repeats](reports/revision-clearance-20261212/repeat-timing.csv), both longer-base tabs were already tilted by about 3.8° before the fingers opened.

#### Decision under §18

The existing policy reached the three available wins. A better grip forecast cannot improve first-choice seating on these starts. Keep the reader, placement scorer and motor routines fixed. By descent tick 80 the [two earlier +32 wins](reports/revision-clearance-20261212/descent-comparison.csv) had leveled while both failed repeats tilted further. Test whether recorded wrist images, joints and the frozen reader distinguish alignment at arrival. Require independent physical qualification before fitting G. Neither confirmation nor new training opened.

[Report and video](reports/revision-clearance-20261212/README.md) · [Terminal measurements](reports/revision-clearance-20261212/terminal-pos32.csv)

<!-- page: s21-10 -->

<a id="s21-10"></a>

### 21.10 Does the grip reader distinguish arrival alignment?

**Verified · Observed limitation**

At the last observation before PLACE, the frozen reader sees a 128 × 128 wrist crop and four ticks of finger readings. Across 63 archived arrivals, the [audit](reports/revision-arrival-20261212/README.md) reproduced all 189 codes and scorer logits exactly. Isolated replays supplied pitch and horizontal displacement for evaluation only.

#### What survived in the four values?

For each released grasp, find its closest match from another study with the same command and base length. Use the match’s arrival pitch as an estimate. Compare with the median pitch of all eligible matches.

| Base and command | Releases | Median | Wrist pixels | Reader seeds 0 / 1 / 2 |
|---|---|---|---|---|
| 142 mm · +32 | 6 | 0.57° | 0.28° | 0.20° / 0.35° / 0.24° |
| 104 mm · +12 | 9 | 0.93° | 0.89° | 0.60° / 1.05° / 0.52° |

*Table 55. Mean absolute pitch errors. Lower is better. The same seeds 0 and 2 also improved the horizontal estimate in both groups. With all nine 142 mm arrivals including withheld releases, only seed 1 improved both estimates.*

#### What did the scorer do with it?

On the six 142 mm releases, two seated and four failed. The frozen scorer gave all six about 0.99. Across eight success–failure pairs, the three seeds ranked the success higher 0, 0 and 4 times. Using one common nest image at a time gave 5, 6 and 5. Small visual differences can change ordering without resolving overconfidence.

Both wins came from one study. Tilt and horizontal displacement varied together. These results support a local distinction at arrival. They leave its physical meaning and predictability before pickup open. Keep R, V/Q and all motors fixed. Check matched fixture images and overlapping alignment ranges before revising a target. The [physical qualification](#s21-9) still applies.

[Inspect wrist observations](reports/revision-arrival-20261212/inspect.html) · [Protocol](plans/revision-arrival-audit.md) · [Control results](reports/revision-arrival-20261212/controls.csv)

<!-- page: s21-11 -->

<a id="s21-11"></a>

### 21.11 Can the same grasp succeed and fail on a fixed rack?

**Verified · Observed limitation**

Yes. In one development study, both commands produced wins and misses on their respective fixed racks. We matched 12 new resets across two base lengths and executed all three grasps on each start. All 72 branches arrived. Seventeen of 24 starts had no winning action.

#### What separated the outcomes?

Within each group of releases, compare every seated tab with every miss. Count cases where the winner arrived closer to the seat center along x, had less absolute tilt, or received a higher seat score using the observed grip.

| Base and grasp | Seated / released | Closer in x | Less tilt | Higher score by seed 0 / 1 / 2 |
|---|---|---|---|---|
| 142 mm · +32 | 2/9 | 14/14 | 11/14 | 14 / 9 / 0 of 14 |
| 104 mm · +12 | 5/12 | 35/35 | 34/35 | 35 / 21 / 4 of 35 |

*Table 56. Pairs share resets. Three more +32 grasps on 142 mm withheld release. The simulator supplied pose measurements only for diagnosis.*

The grip codes retained some positional information. On the 142 mm releases, matching by wrist image reduced horizontal error from 0.65 to 0.43 mm relative to the median. The three reader errors were 0.53, 0.59 and 0.75 mm. All seat scores for the two released groups were near 0.99. Holding nest pixels constant changed no 142 mm win–loss ordering and only two for one seed on 104 mm.

#### Decision under §18

Tilt and displacement still varied together. Neither rack supplied two independent pairs isolating one coordinate. Keep the reader, scorer, forecaster and motors fixed. Check whether wrist and joint measurements can rank horizontal error across studies using only public inputs.

The incumbent chose +12 on all 24 starts and seated five. Substituting later grip readings would have selected the two additional wins. Only one matched reset had opposite winners. The forecast qualification in [§21.9](#s21-9) remains open.

[Study and scope](reports/revision-alignment-20261212/README.md) · [Inspect arrivals](reports/revision-alignment-20261212/inspect.html) · [Protocol](plans/revision-alignment.md)

<!-- page: s21-12 -->

<a id="s21-12"></a>

### 21.12 Can placement feedback choose a new prediction target?

**Verified · Observed limitation**

We implemented a bounded offline search in `training/revision_discovery/`. Each candidate learns one or two values from wrist pixels, finger history or both. The hand extractor cannot see the nest. Its output interacts with fixture features to explain placement errors. Neither horizontal displacement nor tilt was supplied as a target. The prior reader, scorer, base, forecaster and motor routines stayed fixed.

#### What the system selected

The selector retained the incumbent. Five candidates beat the simple archive forecasting controls. None passed the placement comparison. The two-value finger model had the lowest development loss but performed worse in the grouped training check.

| Model | Grouped training check | Separate development |
|---|---|---|
| Incumbent | 0.00886 | 0.02305 |
| Decoder over existing state | 0.00954 | 0.02284 |
| Two learned finger values | 0.01275 | 0.01980 |
| One learned wrist value | 0.01675 | 0.02610 |

*Table 57. Session-averaged Brier loss, lower is better. Three seeds. Four folds over 224 training placements and a separate 96 development placements. The incumbent had already learned from the 224 records.*

#### Limits of the result

We used 144 archived training pickups and 36 development pickups to test advance prediction. No candidate improved on the incumbent’s five first-choice seats when replaying the 24 recorded starts from [§21.11](#s21-11). Seventeen starts had no winner. Only one paired reset had opposite winners. These retrospective choices provide no independent physical confirmation.

The selector ranks supported follow-up preparations and can reject every update. It has yet to demonstrate beneficial discovery, active collection or promotion on fresh starts. Keep the [§16.1](#s16-1) criteria.

[Protocol](plans/revision-discovery.md) · [Development report](reports/revision-discovery-20261212/README.md) · [Screens](reports/revision-discovery-20261212/screen.json)

<!-- page: s21-13 -->

<a id="s21-13"></a>

### 21.13 Do the cameras show enough to learn?

**Verified · Observed limitation**

The two camera questions occur at different times. Before pickup, can the robot see what will affect the slide? After carrying, can it read the resulting grip without using the rack as a shortcut?

#### Before pickup

Both production start crops contained the detected tab on all 180 archived pickups and 24 matched development starts. We recomputed the incumbent forecast on 36 archive development pickups, replacing one or both views with images from the other session at the same command and carry goal. We retained the original encoders and targets.

| Original views | Swap workspace | Swap start wrist | Swap both |
|---|---|---|---|
| 0.00388 | 0.63462 | 0.00388 | 0.63463 |

*Table 58. Mean squared error against the measured four-value grip code. Three seeds, with three donors per pickup. Swaps reuse records.*

The incumbent uses workspace RGB on the archive. Across the 12 [matched rack resets](#s21-11), the gap visible in that crop averaged 9.43 and 28.28 mm. Changing both views moved the forecast code by 0.016 on average. The measured code moved by 2.29. The gap is visible, yet the forecast barely responds.

#### At arrival

The production reader crop cuts the tab at its lower edge on all 72 recent arrivals. It retains a median 45% of the orange pixels detected in the full image. Extending the crop also exposes the rack. A wider wrist probe did not improve the separate placement result. The crop may lose useful detail, but these tests do not establish camera framing as the reason learning failed.

Keep the existing input contract. Test alternate views separately and preserve a control that excludes fixture pixels.

[Inspect real crops](reports/revision-discovery-20261212/views.html) · [Visibility](reports/revision-discovery-20261212/view-summary.csv) · [Matched responses](reports/revision-discovery-20261212/clearance-response.csv)

<!-- page: s21-14 -->

<a id="s21-14"></a>

### 21.14 Can the system choose which part to revise?

**Verified · Observed limitation**

A development rule compared repairs using first choices on earlier reset blocks. It saw the outcomes of competing choices, with no fault label. It could keep the current model, suggest a repair, flag missing opportunities or leave the choice unresolved. Recommendations and predictions were locked before motion.

#### Right rack

| Starting condition | Recommendation | Seated first choices by seed |
|---|---|---|
| Current model, including finish changes | Keep | 12, 12, 12 |
| Historical model before guide adaptation | Unresolved, keep | 6, 6, 6 |
| Two predicted grips swapped deliberately | Repair forecast | 12, 12, 12 |
| Grip information deliberately erased | Learn a hand measurement | 6, 12, 10 |

*Table 59. Each row reuses the same 12 starts and 36 simulated executions. The last two rows are artificial controls.*

The historical scorer repair improved just one seed. The intact v3 and structured student both seated all 12 in every seed. A positive response to erased information cannot show that a new measurement is needed in v3.

#### Left rack

The original alternatives left the real failure unresolved. A separate, human-designed correction used visible travel to look up the frozen forecast score for an equivalent grasp. It recovered four archived misses. When supplied with this option in a retrospective check, the rule recommended forecast repair.

On three new local pairs, the correction selected two winners in six starts versus one for v3. Only the last pair had opposite winners. The other four starts had no seated command. Each had one release that failed both footprint and flushness checks. The requirement of two qualifying pairs including the last failed.

**Decision** · Keep v3 and all routines fixed. A better ranking alone cannot recover starts without a successful alternative. Autonomous target discovery remains open.

[Report](reports/revision-routing-20261212/README.md) · [Recorded views](reports/revision-routing-20261212/inspect.html) · [All executions](reports/revision-routing-20261212/executions.csv)

<!-- page: s21-15 -->

<a id="s21-15"></a>

### 21.15 Where does the grip forecast lose the effect of restricted travel?

**Verified · Observed limitation**

The forecaster predicts how a familiar pickup stop changes the grip. Its response almost disappears when the rack restricts travel. Across 12 archive development triplets, the mean predicted and measured grip changes were 2.346 and 2.397. Across 12 left-rack pairs they were 0.016 and 2.287. Each distance compares four reader coordinates within one seed.

#### What could be recovered from the input?

We fitted a linear readout at each stage using the same 144 rack-free training pickups, separately by command and carry goal. We evaluated the predicted difference between grips on the long and short bases. The table reports reduction in squared error relative to predicting zero change. Each row uses a separate fit except the last, which uses the frozen forecast directly.

| Information source | Reduction in paired error | Seats in 24 recorded starts by seed |
|---|---|---|
| 16 × 16 workspace RGB | 69.0% | 7, 7, 7 |
| Last 8 × 8 workspace convolution | 20.1% | 5, 5, 5 |
| Projected workspace features | 8.3% | 5, 5, 5 |
| Fused grip predictor input | 6.3% | 5, 5, 5 |
| Parallel base start state | 69.2% | 5, 7, 7 |
| Actual v3 forecast | 0.6% | 5, 5, 5 |

*Table 60. Development replay. Seven starts had any seated command. First choices from the readouts were examined after inspecting layer errors.*

The workspace readout lost its advantage when we removed pixel locations. It kept all 12 right-side seats but lost one earlier near-lip success in two seeds. No alternative trained encoder or loss met the prespecified improvement and retention checks. Suppressing the coordinate channels alone did not recover seats. These results motivate a spatial readout comparison on fresh pairs. They do not identify a unique causal layer or establish discovery.

[Detailed results](reports/revision-internals-20261212/README.md) · [Interactive comparison](reports/revision-internals-20261212/inspect.html) · [Protocol](plans/revision-internals.md)

<!-- page: s21-16 -->

<a id="s21-16"></a>

### 21.16 Do pretrained patch features improve grasp choice?

**Verified · Observed limitation**

We reused 84 development starts with three recorded commands each. The frozen reader supplied grip targets from 144 old pickups. All models used the same transport and seating scores for a given predicted grip and scene. At least one grasp seated in 57 starts. None seated in the other 27.

| Grip forecast | First-choice seats by seed, out of 84 | Reduction in paired error |
|---|---|---|
| Frozen v3 | 52, 52, 52 | 0.6% |
| RGB grid, linear | 56, 57, 56 | 69.0% |
| Untrained transformer patches, linear | 52, 52, 52 | 48.6% |
| Frozen DINOv2 patches, linear | 57, 57, 57 | 56.9% |
| DINOv2, neural with early pooling | 56, 57, 56 | 96.4% |
| DINOv2, neural with spatial GRASP | 54, 56, 55 | 91.0% |

*Table 61. Recorded first choices across six panels. Change error uses the 12 left-rack pairs and the zero-change reference in [§21.15](#s21-15).*

The patch predictor retained every available win when each of eight readout training sessions was omitted in turn. It had higher mean squared error than RGB on the original development pickups, 0.01236 versus 0.00402. It also predicted the paired grip change less accurately. Keeping the full grid through the grasp transition did not improve choices over early pooling in either neural comparison.

#### A successful prediction can expose a scoring error

The pooled DINOv2 forecaster lost one near-lip seat in seeds 0 and 2. Only −12 mm seated. Substituting the reader’s measured grips for every action still ranked +12 first in those seeds. This implicates the combined reader and scorer on one start. A new grip variable remains unproven.

**Decision** · Keep v3. No alternative passed all predeclared checks. Test whether the measured-grip ordering error repeats on new solvable pairs before revising the model.

[Study](reports/revision-encoders-20261212/README.md) · [Plan](plans/revision-encoders.md) · [All choices](reports/revision-encoders-20261212/choices.csv) · [Grip substitutions](reports/revision-encoders-20261212/failure.csv)

<!-- page: s21-17 -->

<a id="s21-17"></a>

### 21.17 Can the reader distinguish the two grips the scorer misranks?

**Verified · Observed limitation**

Three new local resets around the earlier near-lip incident produced 12 starts and 36 Isaac Sim executions. Every branch arrived. All right guide controls reversed the winning command as expected. No far-lip start seated. The near lip had only one solvable reset, below the two required including the final reset.

| Near-lip command | Delivered offset from wrist RGB | Outcomes in order |
|---|---|---|
| −12 mm | −21.67 to −20.16 mm | Released and missed twice, then seated |
| +12 mm | +1.92 to +2.68 mm | Stalled before release three times |

*Table 62. The +32 mm alternative also stalled on all three near starts. The wrist estimates describe the hold, separate from the command.*

All six near arrivals for these two commands matched the corresponding command in a different reset using the frozen four-value grip code, in every seed. Swapping wrist images reversed the ordering in all nine seed/reset comparisons. Swapping fingers alone reversed none. Seeds 0 and 2 ranked +12 above −12 using measured grips on every reset. Only the last reset supplied a winning alternative. Both v3 and the DINOv2 patch predictor chose all seven available winners across the 12 starts.

#### What had the scorer practiced?

The closest wrist-estimated offset among 224 training placements was 4.57–6.08 mm away for the fresh −12 holds and 9.15–9.91 mm away for +12. These grips were also unusually distant in reader space. The new nest differed from previous left-side practice. Neither the old-code corrections nor the extra hand readouts recovered the available near win across all seeds.

**Decision** · Keep the reader and scorer fixed. Check familiar and newly delivered holds on both fixtures in a separate placement study. Compare a scorer-only update with an extra measurement only after a repeatable solvable contrast is established.

[Report and recorded views](reports/revision-grip-20261212/README.md) · [Plan](plans/revision-grip.md) · [All outcomes](reports/revision-grip-20261212/executions.csv)

<!-- page: s21-18 -->

<a id="s21-18"></a>

### 21.18 Does straight placement practice fix scoring after a sliding pickup?

**Verified · Observed limitation**

The frozen scorer already preferred the successful straight pickup on both fixtures in every development block and seed. Across 96 Isaac Sim attempts, straight −21 and −12 mm always seated. Straight +2 and +12 mm always stalled. The first 24 attempts qualified the contrast. The next 48 provided blinded visual training labels. The last 24 tested separate scoring heads fitted on the old grip code or with one additional hand value. None improved the ordering. The extra value failed the predeclared improvement rule.

We then repeated all three B development resets using the original sliding pickup. Nine more executions supplied all three choices at each start. The measured arrival grip was substituted only in hindsight.

| Reset | Sliding winner | Seeds ranking stalled +12 above −12 with measured grips | Deployed v3 before pickup |
|---|---|---|---|
| 1 | −12 mm | 0 and 2 | All chose −12 |
| 2 | None | All three | All chose −12 |
| 3 | −12 mm | 0 and 2 | All chose −12 |

*Table 63. All commands arrived. Each reset supplies one shared set of outcomes. The second has no successful alternative.*

The error recurred on both solvable starts, including the last. The scoring correction on the existing code retained both errors in seeds 0 and 2. One extra hand value recovered one of those four errors, as did the generic control. The DINOv2 patch predictor found 1 / 2 / 2 wins before pickup across seeds. The deployed policy found 2 / 2 / 2. No improvement in first choice was demonstrated.

#### Why did the preparation method matter?

The wrist-estimated depths of the two straight target holds ranged from −7.25 to −6.75 mm on these B starts. The corresponding sliding holds ranged from −10.85 to −9.85 mm. Their longitudinal offsets also changed. In every seed, each stalled sliding +12 grip was closer in the four-value code to a successful straight grip than to either failed straight grip on the same reset. Within sliding pickups, nearest matches across resets still distinguished −12 from +12 in all six cases per seed. The distance check is exploratory. It does not isolate depth or establish that another grip value is necessary.

**Decision** · Keep the deployed models and routines fixed. Qualify independent practice with actual sliding pickups and retain all failed starts. Compare the same scoring heads on held-out sliding resets. A scoring gain still needs a separate first-choice test under [§16.1](#s16-1).

[Report and recorded views](reports/revision-placement-20261212/README.md) · [Preparation plan](plans/revision-placement.md) · [Scoring plan](plans/revision-placement-fit.md) · [Paired follow-up](plans/revision-placement-transfer.md)

<!-- page: s21-19 -->

<a id="s21-19"></a>

### 21.19 Does sliding practice improve the decision before pickup?

**Verified · Observed limitation**

No. A separate scoring head on the four existing grip values recovered both available wins when given measured arrival hands. When given the forecast before pickup, that same head lost both wins in seed 0. The deployed v3 policy and a fixed −12 mm choice found both wins in every seed.

We ran 72 forced branches on left near-lip B. Six qualification resets yielded four solvable starts. Twelve independent training resets yielded four seats and 32 misses, including eight complete no-win starts. Blinded terminal RGB labels supervised the same scoring comparisons as [§21.18](#s21-18). Six further development resets yielded just two seats. Only −12 worked, on starts 4 and 6. The other four starts had no winner.

| Method | Measured-hand hits | Pre-pickup hits | Fresh arrival Brier | Historical Brier |
|---|---|---|---:|---:|
| Original v3 | 0 / 2 / 0 | 2 / 2 / 2 | 0.40770 | 0.02305 |
| Small correction | 2 / 2 / 2 | 2 / 2 / 2 | 0.04078 | 0.03565 |
| Larger old-code correction | 2 / 2 / 2 | 0 / 2 / 2 | 0.00697 | 0.02306 |
| Extra wrist and finger value | 2 / 2 / 2 | Unavailable | 0.00059 | 0.02507 |
| Generic extra value | 2 / 2 / 2 | Unavailable | 0.00052 | 0.02510 |

*Table 64. Hits out of six starts for seeds 0 / 1 / 2. All seeds use the same outcomes. Measured-hand hits require observing the three alternative arrivals. Only pre-pickup hits evaluate the issued choice.*

The larger correction met the placement-only rule, including retention. The smaller one exceeded the historical error tolerance. The additional value performed worse than the larger correction on whole-session training holdouts and gave no advantage over the generic control. Removing it cost no fresh hits. This test provides no reason to expand the grip representation.

#### What can the robot use at inference?

The [sensor replay](reports/revision-sliding-20261212/inference.md) rebuilt the destination crop and fingertip position from two start RGB frames and nine joint positions. It identified the visible rack among two calibrated stations. It reproduced all 24 start rankings and all 45 archived DINOv2 linear score records checked without using a test scene's side field. The fixed controller still assumes calibrated mounts, known robot geometry and tab dimensions. Reconstructing its visual inputs and replaying joint feedback reproduced 10,476 PLACE commands exactly. GRASP and CARRY lack equivalent per-tick logs.

**Deployment check** · Require an equivalent start-only replay for each future first-choice model. Keep simulator state, job metadata, later observations and settled outcomes outside the decision function. A measurement acquired after pickup can supervise an earlier prediction. Substituting it directly for that prediction is a diagnostic only.

**Decision** · Retain v3. Check the forecast of the existing code against the corrected head on the old pickup archive. Before claiming utility under [§16.1](#s16-1), require new solvable starts with different winning commands and an advantage over fixed choices.

[Report](reports/revision-sliding-20261212/README.md) · [Plan](plans/revision-sliding.md) · [Pre-pickup decisions](reports/revision-sliding-20261212/before-pickup.csv) · [Controlled substitution](reports/revision-sliding-20261212/substitution.csv)

<!-- page: s21-20 -->

<a id="s21-20"></a>

### 21.20 Can the old pickups forecast what matters to the revised scorer?

**Verified · Observed limitation**

The old archive supported a forecast that restored v3’s choices with the revised scorer. The added scoring loss changed no decisions. We kept the four-value grip reader, transport model, fixture encoder, scoring heads and motor routines fixed. Separate readouts used 144 old pickups. The 36 held-out pickups measured forecast error. Only supported training crosses received synthetic teacher scores. Those scores never counted as executed outcomes.

Three new development blocks crossed the left near rack with four right-hand conditions. On the right, the two guide arrangements reversed the free-pickup winner in every block. With the OI guides fixed, adding the close stop changed the sole winner from −12 to +12 in blocks 2 and 3. All 45 branches arrived. Thirteen of the 15 starts had at least one winner.

| First-choice method | Seats in 15 starts by seed 0 / 1 / 2 |
|---|---|
| Best fixed choice, +12 mm | 7 / 7 / 7 |
| Original v3 | 12 / 12 / 12 |
| Original forecast and revised scorer | 9 / 12 / 12 |
| RGB ridge and revised scorer | 12 / 12 / 12 |
| DINOv2 grip-only fit and revised scorer | 12 / 12 / 12 |
| DINOv2 fit with added scoring loss and revised scorer | 12 / 12 / 12 |

*Table 65. Every method shared the same executed alternatives. Both no-winner starts count as misses. Rankings were sealed and replayed from start sensors before motion.*

The added loss narrowly lowered pairwise score error relative to the matched grip-only fit in two seeds, meeting the directional criterion. Mean error was slightly higher at 0.030647 versus 0.030630. The simpler RGB readout reached 0.026641. None improved first choice over v3. The archive also had limited support for left +32 grips. Only 0 / 1 / 0 of 24 examples qualified for the extra scoring term across seeds.

**One solvable miss** · In block 2 with IO guides and the close stop, +12 seated and +32 released but failed the footprint and flushness checks. The corrected scorer still preferred +32 in all seeds when supplied with the measured arrival grips. Improving prediction of those four values alone cannot resolve this particular ranking if the predictions converge to those readings.

**Decision** · Keep v3. First verify that the +12-only win with a released +32 miss repeats on independent IO close-stop starts. Inspect the arrival observations before fitting anything else. This study supplies no evidence for a new grip coordinate or autonomous target discovery.

[Results and recorded views](reports/revision-forecast-20261212/README.md) · [Plan](plans/revision-forecast.md) · [Inference and replay](reports/revision-forecast-20261212/replay.md)

<!-- page: s21-21 -->

<a id="s21-21"></a>

### 21.21 Does the right IO close-stop failure repeat?

**Verified · Observed limitation**

Yes. On 3 of 12 new starts across the original reset range, +12 mm was the only command that seated while +32 mm released and missed. Resets 3, 6 and 10 met the predeclared criterion of recurrence in both halves of the schedule. All three repeated the footprint and flushness failures, with 6.05–6.08 mm of bottom height spread after settlement. The robot cleared the tab and the tab was stationary and correctly oriented.

| Fresh starts | +12 only | +32 only | Both seated | No winner |
|---|---:|---:|---:|---:|
| Original range, 12 resets | 3 | 5 | 1 | 3 |
| Near the incident, 4 resets | 0 | 1 | 0 | 3 |

*Table 66. All 48 simulator branches arrived. The −12 mm command never seated. The four nearby resets were a separate local check. Although +32 missed three times there, +12 also missed each time.*

The incumbent and the new forecast both picked +32 on every start in all seeds. Substituting actual arrival observations in the revised scorer left that choice unchanged. On the twelve broad +32 releases, nearest-other-reset outcome agreement was 6/12 for wrist RGB, 3/12 for finger history and 7/12, 8/12 and 7/12 for the frozen grip codes. This small diagnostic cannot establish that a necessary feature is missing.

**Inference check** · Anonymous copies containing only starting workspace and wrist RGB and nine joint readings reproduced all scores with fixed calibration. The placement replay recovered all 12,694 commands. Optional simulator payload trajectory logs were disabled. Privileged data were confined to setup, integrity checks and scoring after withdrawal.

**Decision** · Keep all models and routines frozen. Use the existing sensor recordings to check when +32 successes and failures begin to differ. Only evidence available before pickup may enter a first-choice claim.

[Results and settled views](reports/revision-io-repeat-20261212/README.md) · [Plan](plans/revision-io-repeat.md) · [Sensor boundaries](reports/revision-io-repeat-20261212/replay.md)

<!-- page: s21-22 -->

<a id="s21-22"></a>

### 21.22 When do successful and failed +32 placements diverge?

**Verified · Observed limitation**

The six seats and six released misses from the broad IO replication showed a difference during descent. At step 90, three seconds into PLACE, every miss had a larger horizontal gripper error than every seat. The target came from reset RGB and the post-lift wrist correction. Forward kinematics supplied the measured fingertip midpoint. These readings describe the gripper relative to its commanded target. They do not measure the tab’s true alignment.

| Observation | Six seats | Six misses |
|---|---:|---:|
| Wrist-estimated offset at lift | 9.408–10.020 mm | 10.020–10.901 mm |
| Horizontal error at step 90 | 0.136–0.199 mm | 0.515–0.773 mm |
| Fingertip height at step 94 | 22.61–22.94 mm | 23.40–24.16 mm |
| Horizontal error at the opening decision | 0.912–1.825 mm | 1.473–1.931 mm |

*Table 67. The first opening decision came at step 113. The other eleven came at step 180. Only joint feedback was recorded continuously during descent.*

The lift offsets ordered all 36 seat–miss pairs. The closest estimates differed by only 0.00035 mm, too small to justify a control threshold. At step 90 the groups were farther apart. The ordering also held in a separate retrospective check of seven previously examined runs. By the opening decision the groups overlapped. The pre-pickup stereo height association weakened substantially on the second rendering of the same starts.

We screened 2,084 signal and time combinations. Under 304 of the 924 balanced label assignments, at least one comparison completely separated the groups. No measurement passed the planned multiple-comparison check. All 3,262 PLACE commands replayed exactly. No model or routine changed.

**Decision** · Treat step 90 as an exploratory candidate. Check it on new +32 runs without choosing another time from their results. Even a verified warning during placement would require additional evidence before it could justify changing the initial grasp.

[Timing plot](reports/revision-io-timing-20261213/timing.png) · [Report and replay](reports/revision-io-timing-20261213/README.md) · [Timing plan](plans/revision-io-timing.md) · [Separate check](plans/revision-io-timing-check.md)

<!-- page: s21-23 -->

<a id="s21-23"></a>

### 21.23 Does the three-second warning repeat on fresh starts?

**Verified · Observed limitation**

Yes, on this rack. Before capture we fixed the right IO close-stop condition, 24 new broad resets, one +32 reading per reset and a warning threshold of 0.35 mm chosen from the earlier gap. The observer read joint feedback after exactly 90 PLACE commands at 30 Hz. It compared the gripper tip with the target estimated from reset RGB and the lift wrist correction. All 24 attempts released. No reading was missing.

| Settled +32 result | Resets | Horizontal error at 3.00 s | Warned |
|---|---:|---:|---:|
| Fully seated | 11 | 0.132–0.324 mm | 0 |
| Failed | 13 | 0.392–1.005 mm | 13 |

*Table 68. The warning preceded the decision to open by at least 26 commands (0.87 s) on every miss. The shortest interval across all attempts was 22 commands (0.73 s).*

All 143 seat–miss pairs ordered correctly. AUC was 1.00 and the one-sided exact permutation p was 1/2,496,144. The closest seat lay only 0.026 mm below the threshold. Performance with other racks or physical sensor noise remains unknown.

The incumbent and revised forecast chose +32 throughout, scoring 11/24 in each seed. Of the 13 warnings, four had a successful +12 alternative and nine had no successful command. Seven starts seated only with +32 and four with both +12 and +32. All 72 branches arrived. None seated with −12.

**Inference check** · The passive warning changed no action. Anonymous starting RGB and joints reproduced the frozen scores. The sensor replay reproduced all 18,813 PLACE commands. The batch readings were sealed before joining the terminal grades. Simulator state served setup, integrity checks and final scoring only.

**Decision** · Keep v3. The verified warning is available during placement, after the grasp choice. Test whether pre-pickup observations distinguish +12-only from +32-only wins under [§16.1](#s16-1). The warning can serve as a later diagnostic label. No learned revision, intervention benefit or first-choice gain has been established.

[Plot](reports/revision-io-step90-20261213/step90.png) · [Report](reports/revision-io-step90-20261213/README.md) · [Protocol](plans/revision-io-step90.md) · [Sensor audit](reports/revision-io-step90-20261213/replay.md)

<!-- page: s21-24 -->

<a id="s21-24"></a>

### 21.24 Can the starting observations distinguish the winning grasp?

**Verified · Observed limitation**

The tested starting observations showed no reliable separation. Among the 24 starts in [§21.23](#s21-23), only +12 seated on four and only +32 on seven. Both frozen rankers chose +32 every time in all three seeds. Each scored 7/11 where a single grasp won and 11/24 overall.

| Frozen representation | Nearest earlier example agreed on +12-only | Agreed on +32-only | Balanced agreement |
|---|---:|---:|---:|
| Both starting RGB crops | 2/4 | 6/7 | 67.9% |
| DINOv2 workspace patches | 3/4 | 6/7 | 80.4% |
| v3 predicted grip codes | 1/4 | 5/7 | 48.2% |
| Revised predicted grip codes | 1/4 | 4/7 | 41.1% |

*Table 69. The earlier examples are the eight broad single-winner starts from [§21.21](#s21-21). We compared winners only after sealing the distances. The earlier labels never entered the frozen rankings.*

All three correct +12 matches for DINOv2 came from the same earlier reset. Among the eleven current starts, its nearest-other balanced agreement was 53.6%. None of 24 comparisons passed the exact permutation check over 330 assignments. The smallest adjusted p was 0.524. A useful +12 minus +32 score margin should rise on +12-only starts. The average margin ordered just 4 of 28 pairs correctly for v3 and 10 of 28 for the revised model.

**Inference check** · Starting RGB and joints with fixed calibration reproduced all 40 archived rankings, including four nearby starts excluded from evaluation. Only seated command sets graded the comparison. After sealing the results we verified that the three-second warning flagged both the four +12-only starts and the nine with no winning command.

**Decision** · Keep v3. Repeat +12 and +32 under the same eleven prescribed starting conditions to check winner stability before any fitting. The present evidence cannot distinguish inconsistent outcomes from a missed visual distinction. Under [§16.1](#s16-1) a revised target still requires an advantage in advance grasp choice.

[Report](reports/revision-io-prepick-20261213/README.md) · [All eleven starts](reports/revision-io-prepick-20261213/prepick.png) · [Protocol](plans/revision-io-prepick.md) · [Comparisons](reports/revision-io-prepick-20261213/comparisons.csv)

<!-- page: s21-25 -->

<a id="s21-25"></a>

### 21.25 What did the v1.0 design achieve with DINOv2?

**Verified · Observed limitation**

We implemented the conditional branches from [§6.1](#s6-1) and the [§15](#s15) hand-measurement comparison in a separate development package. The DINOv2 ViT-S/14 backbone and incumbent stayed frozen. No model was promoted.

**Winner stability** · Two new sessions per selected starting condition exercised the full three-command menu. All 66 attempts arrived. Only two of eleven conditions kept their original sole winner across both repeats. This occurred on 0/4 original +12 wins and 2/7 original +32 wins. Of 22 new sessions, +12 alone seated on two, +32 alone on seven and no command on thirteen. Command order varied and the fresh images differed. These results leave the source of variability unresolved.

| Branch | Development result |
|---|---|
| I1 · Multiple forecasts | Implemented the mixture head and tested probability aggregation. Distinct grip modes remain unverified, so the head stayed unfitted. |
| I2 · Fixture regions | Fixed DINOv2 region pooling and grip-conditioned attention failed the placement criteria against the old-code controls. |
| I3 · Feasibility | The learned risk was nearly constant at two-thirds. Predicting the training prevalence gave the same development Brier to four decimals. |
| I4 · Attribution | Substituting measured grip codes changed no v3 choices on the 22 repeats. |
| I5 · Decision-aware loss | On 36 old development pickups, uniform, gradient-weighted and contrast objectives gave mean grip MSE 0.00289, 0.00325 and 0.00317 respectively. |

*Table 70. All branches used independent development code. Only reviewed visual outcomes supervised the placement and menu-risk fits. The three-second warning was omitted.*

**Target discovery** · Four of six candidate readings passed the archive prediction screen. None improved placement scoring enough on both grouped folds and separate development. The fitting data contained 260 reviewed placements and 144 rack-free pickups. Separate development used 96 placements and 36 pickups. IO repeats never supervised any fit.

**Decision** · Keep v3. All new DINOv2 variants replayed the same +32 choice on all 46 recorded starts, giving 11/24 on the original bank and 7/22 on the repeats. The groups overlap. These are retrospective comparisons. Before changing the target, isolate the effects of recapturing RGB and changing action order on the observed grip and seating outcome.

[Results and per-condition figure](reports/revision-blueprint-20261213/README.md) · [Implementation and replay](training/revision_blueprint/README.md) · [Repeat plan](plans/revision-blueprint.md) · [Fit plan](plans/revision-blueprint-fit.md) · [Verification](reports/revision-blueprint-20261213/verification.json)

<!-- page: s21-26 -->

<a id="s21-26"></a>

### 21.26 Did feedback through the archive improve the first grasp?

**Verified · Observed limitation**

The [redesign](plans/revision-learning-redesign.md) lets an error in the pre-pickup forecast update the hand reader through a differentiable ridge fit. Track A uses the 144 archived training pickups and separate placement practice. Track B adds one batch of 144 randomized attempts on 12 new conditions with blinded terminal RGB labels. Only A addresses the original [fixed-archive claim](#s16-1). B adds task and preference losses. Neither track changed v3, DINOv2 weights or the three motor routines. The three-second signal was excluded. Simulator state was restricted to setup, checks and grading.

**Representation** · Three of eight coupled candidates passed the archive prediction criterion. None improved observed-hand placement Brier enough on both grouped and separate development. For the two-coordinate B model using DINOv2 throughout, relative archive error fell 11.69% against the strongest control. Placement Brier was worse by 0.0122 on grouped folds and 0.0125 on separate development. The frozen hybrid baseline retained CoordConv and achieved 0.0230 separate Brier against 0.2051 for the new DINOv2 baseline. Head design and training history also differed.

| First choice on complete menus | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| Frozen v3 | 17 | 17 | 17 |
| A · DINOv2, two coordinates | 16 | 9 | 16 |
| B · DINOv2, two coordinates | 17 | 17 | 17 |
| B · Remove task loss | 12 | 14 | 14 |
| B · Remove preference loss | 17 | 17 | 17 |
| B · Direct outcome learner | 9 | 9 | 9 |

*Table 71. Seats out of 22 menus with three known terminal results. Six new conditions each had four repeats. All models shared the same executions. Model seeds add no physical replication.*

**Completeness** · Three development attempts were interrupted. One retained a verified terminal result without a full trace. Two outcomes remain unknown. Only the six unstarted commands continued in new sessions. All 72 attempts are retained. Restricting to the 21 menus with complete motor traces gives 16 seats for both v3 and the illustrated B model in every seed.

**Decision** · Keep v3. The chosen actions of v3 and the two-coordinate B model had known outcomes on all 24 starts. Both seated on 19. Four misses had no observed winner. In the remaining miss +12 seated and both policies chose +32. The winner reversed on the next repeat. A separate diagnostic found variable seating in 5/8 command–condition groups with live reset RGB and 1/8 with cached RGB for localization. Check how much the separate recapture at execution changes the actionable start before another fit. Confirmation and independent retention remain unopened.

[Results and figure](reports/revision-redesign-20261213/README.md) · [Implementation](training/revision_redesign/README.md) · [Execution contract](plans/revision-redesign-run.md) · [Verification](reports/revision-redesign-20261213/verification.json)

<!-- page: s21-27 -->

<a id="s21-27"></a>

### 21.27 Did sharing the decision images expose a repeatable grasp mistake?

**Verified · Observed limitation**

Sharing reduced variation. Neither camera arm exposed a repeatable solvable mistake. The [registered Phase 1 study](plans/revision-shared-rgb.md) used six fresh right IO close-stop draws and three left clearance draws with paired tight/open bodies. Each of 12 conditions received one frozen v3 ranking per seed, three commands and three repeats under each arm. The ranker saw the same decision images in both arms. Initial localization used those images or newly captured reset images. Joint feedback and all later observations stayed live. All 216 attempts arrived and all 45,726 PLACE targets replayed exactly. No model or skill changed.

| Development outcome | Recaptured RGB | Shared RGB |
|---|---:|---:|
| Commands with both seat and miss in three repeats | 12/36 | 3/36 |
| Conditions with a changing set of winners | 10/12 | 3/12 |
| Menus with no observed seat | 22/36 | 22/36 |
| First-choice seats for every v3 seed | 12/36 | 14/36 |
| Misses where another command seated | 2 | 0 |
| Repeatable solvable misses | 0/12 | 0/12 |

*Table 72. Each arm ran 108 separate reset attempts. The 12 conditions share nine draws. First-choice comparisons reuse the same menu executions across three seeds. This diagnostic cohort differs from [§21.26](#s21-26).*

**Mechanism** · Rereading the live reset images changed none of the 216 v3 choices per seed. Recapture shifted the commanded pickup XY from its decision-view estimate by a median 0.114 mm. Sharing removed that difference. The mean three-repeat range of post-lift correction fell from 0.934 to 0.487 mm. Sharing sometimes stabilized failure. On condition 5 the selected command fell from two seats to none. The three-second reading was diagnostic only. Physical state stayed on setup, integrity and grading paths.

**RQ3 decision** · Across both arms no condition had a v3 miss on every repeat while a fixed alternative seated on all three. The two recaptured exceptions on tight left racks were single +32 wins. No tight/open pair gave a stable reversal. Under sharing the selected command reached the observed ceiling of 14/36, with nine withheld releases and 13 unsuccessful releases among the 22 failed choices. Keep v3 frozen and confirmation sealed. Qualify a physically solvable, repeatable action contrast before additional learning. If one recurs, separate fixture interpretation, forecast error and a missing hand distinction using the existing [revision routes](#s21-12).

[Report and figure](reports/revision-shared-rgb-20261213/README.md) · [Code and replay](training/revision_shared_rgb/README.md) · [Paired results](reports/revision-shared-rgb-20261213/summary.json) · [Independent scoring audit](reports/revision-shared-rgb-20261213/audit.json)

<!-- page: s21-28 -->

<a id="s21-28"></a>

### 21.28 Does Pool A expose a predictable detail the grip reader missed?

**Verified · Observed limitation**

The [Phase 2A audit](plans/revision-pool-a-audit.md) replayed all 180 rack-free pickups. Eight sessions (144 rows) supplied reference examples. The other two sessions (36 rows) remained development queries. The three frozen grip readers and cached visual features reproduced exactly. No model was fitted. Full-wrist geometry estimates were diagnostic only and used no simulator pose.

For every query, the nearest eligible pickup by pre-pickup DINOv2 features had the same stop condition. The raw RGB grid did too. Neither search received a stop label. Eight of 14 measurements passed the broad predictability check on their available rows. None passed after also matching the reference group by stop. No measured v3 residual passed the comparison for any seed.

| Development measurement | Command and station mean error | Start-image neighbor error | Mean error also matching stop |
|---|---:|---:|---:|
| Jaw opening | 0.0923 mm | 0.0521 mm | 0.0345 mm |
| Signed finger difference | 0.0100 mm | 0.0026 mm | 0.0024 mm |
| Estimated depth | 0.516 mm | 0.237 mm | 0.141 mm |
| Estimated pitch | 0.555° | 0.300° | 0.219° |
| Estimated yaw | 0.161° | 0.282° | 0.186° |

*Table 73. Lower absolute error is better. The 36 development rows all supply finger readings. Only 24 have usable full-wrist geometry. The last column uses grouping metadata for diagnosis. It is not an inference input.*

**Observability** · Sixty full wrist silhouettes were clipped in the −12 close and +32 far/free settings. On the remaining 120, pitch and depth changed together across settings. The within-setting lift-to-arrival pitch correlation was 0.896 on TRAIN and 0.819 on development. This indicates persistence in the recorded views. It does not establish pre-pickup predictability or a seating consequence. The earlier two-coordinate DINOv2 Track A residual showed absolute within-cell correlation of 0.949–0.997 across development seeds. These are distinct from the incumbent's four coordinates.

**RQ3 decision** · Keep the original archive and frozen v3. The screen found no qualified new target. Before committing to Fixture D or collecting a full Pool A2, qualify a small rack-free contrast with visible, repeatable grip variation independent of the obvious stop change. Keep physical measurements diagnostic. Any proposed new reader must still beat fixture and forecast repairs on fresh, solvable alternatives under [§2.4](#s2-4).

[Report and figure](reports/revision-pool-a-audit-20261213/README.md) · [Implementation](training/revision_pool_a_audit/README.md) · [Screen](reports/revision-pool-a-audit-20261213/screen.csv) · [Checks](reports/revision-pool-a-audit-20261213/checks.json)

<!-- page: s21-29 -->

<a id="s21-29"></a>

### 21.29 Did rack-free Pool A2 produce a qualifying new hold distinction?

**Verified · Observed limitation**

A 3 mm support shifted estimated pitch consistently, and the starting images carried predictive information. Neither the support nor the asymmetric stop passed the full [development design](plans/revision-pool-a2.md). There was no rack or placement target. Every +12 mm pickup used the right public carry goal. Four independent layout draws crossed two stop gaps with centered, offset, supported and recolored preparations. Each of the 32 starts had three independent resets with shared initial localization. All 96 attempts lifted and arrived. Replay matched all 36,099 GRASP and CARRY targets. No skill or learned weight changed.

| Registered measure | 4 mm gap | 16 mm gap |
|---|---:|---:|
| Raised support · pitch pairs passing local checks | 2/4 | 4/4 |
| Centered color control · pitch change below 0.6° | 1/4 | 1/4 |
| Asymmetric stop · yaw pairs passing local checks | 0/4 | 0/4 |
| DINOv2 start retrieval · pitch error reduction | 31.4% | 34.5% |
| DINOv2 start retrieval · yaw error reduction | 21.5% | 1.1% |

*Table 74. Each paired entry counts independent blocks within a gap. The two gaps share those blocks. Error reduction is relative to an other-block mean at the same gap. Diagnostic estimates use wrist silhouettes. Setup metadata never enters learned features or motor control.*

**Interpretation** · The median support effect was −2.32° at lift and −2.48° at arrival. Longitudinal changes stayed below 0.63 mm, but estimated depth also changed by a median +2.03 mm. Six of eight color-only pitch contrasts exceeded the tolerance. Different initial captures shifted the sensor-derived pickup targets even on identical geometry. Observed v3 codes supported pitch retrieval in two seeds at both gaps. No seed passed the remaining-error test at both gaps. These comparisons do not establish a missing grip representation.

**RQ3 decision** · Keep the current archive and v3. Hold larger collection, training and Fixture D. First compare identical physical setups with shared versus independently captured localization across finishes. Check a matched depth control before attributing any later effect to pitch. Require a repeatable solvable action contrast and test the cheaper [fixture and forecast repairs](#s2-4) before proposing a new hand measurement. This pilot supplies no seating result.

[Report and paired figure](reports/revision-pool-a2-20261213/README.md) · [Code and replay](training/revision_pool_a2/README.md) · [Decision](reports/revision-pool-a2-20261213/summary.json) · [Independent verification](reports/revision-pool-a2-20261213/independent.json)

<!-- page: s21-30 -->

<a id="s21-30"></a>

### 21.30 Does the hold difference survive matched depth and shared localization controls?

**Verified · Physical contrast qualified · Forecast limitation**

The [Phase 2C design](plans/revision-isolation.md) crossed four new layout draws with two stop gaps. All 192 rack-free +12 mm attempts lifted and arrived. At unchanged geometry, changing the finish with its own initial camera capture shifted absolute estimated pitch by at least 0.6° in five of eight comparisons. Sharing either capture between finishes kept all 16 shifts below 0.16°. The discrepancy followed the localization input. The crossover cannot separate systematic finish effects on the image from ordinary recapture variation.

| Registered measure | 4 mm gap | 16 mm gap |
|---|---:|---:|
| Single support versus 2 mm level · complete physical passes | 4/4 | 4/4 |
| RGB and DINOv2 · condition matches each | 8/8 | 8/8 |
| Observed v3 matches · seeds 0 / 1 / 2 | 8 / 7 / 6 of 8 | 8 / 8 / 8 of 8 |
| Forecast v3 matches · seeds 0 / 1 / 2 | 4 / 6 / 3 of 8 | 4 / 4 / 4 of 8 |
| DINOv2 · pitch error reduction across six preparations | 7.8% | −11.0% |

*Table 75. Four independent layouts supply both gaps. Other-layout neighbors score the fixed support pair. The continuous comparison includes all 48 own-frame starts. No model received clearance or support labels.*

**Interpretation** · A single 3 mm end pad versus two 2 mm pads shifted estimated arrival pitch by a median −2.02°. Median absolute depth difference was 0.213 mm and the largest was 0.494 mm. Pickup heading also shifted by a median −0.843°. The reader could distinguish the resulting holds through several cues. A supplementary gap-hidden search preserved the condition counts. In a direct retrospective check, median forecast distance was only 0.095% to 0.177% of observed grip-code distance across seeds. The registered continuous forecast test failed and no seed qualified a predictable residual beyond v3.

**Access boundary** · The robot used calibrated RGB, measured joints, kinematics, fixed command and public goal with the original motion routines and nominal tab priors. Setup used prescribed placements and isolated static transform checks. The wrist pose fit was diagnostic. Independent sensor replay matched all 144 forecasts, 576 observed codes and 72,844 joint targets. No placement score or step-90 observation was used. The activity tested no policy choice or seating outcome.

**RQ3 decision** · Keep v3, DINOv2 and all skills frozen. Hold training, larger Pool A2 collection and Fixture D. Next establish whether the forecast weakness costs a repeatably solvable first choice. Use observed holds only for retrospective [failure attribution](#s2-4). Require a stable alternative before any repair. No reader expansion or autonomous revision claim follows from this contrast.

[Report and figure](reports/revision-isolation-20261213/README.md) · [Code and replay](training/revision_isolation/README.md) · [Decision](reports/revision-isolation-20261213/summary.json) · [Sensor replay](reports/revision-isolation-20261213/boundary.json)

<!-- page: s21-31 -->

<a id="s21-31"></a>

### 21.31 Does the grip forecast cost a repeatably successful choice?

**Verified · Recurring forecast-related ranking error · Development only**

The [registered study](plans/revision-attribution.md) placed the two Phase 2C supports and stop gaps beside the existing right IO rack. Four fresh layout draws yielded 16 starts. All three v3 seeds chose +32 mm everywhere. Each command ran three times per start in rotated order, with shared camera localization and live feedback. All 144 attempts arrived. The settled checker counted 23 seats, 44 releases without seating and 77 withheld releases.

| Condition · draw · level supports | Stop gap | Seats at −12 / +12 / +32 | Original choice | Observed grip replay |
|---|---:|---:|---:|---:|
| 7 · draw 2 | 4 mm | 0 / 3 / 0 | +32 | +32 |
| 8 · draw 2 | 16 mm | 0 / 3 / 0 | +32 | +12 |
| 14 · draw 4 | 16 mm | 0 / 3 / 0 | +32 | +12 |

*Table 76. All repeatable solvable misses. Each reported choice held across all seeds and repeats. The retrospective comparison replaced only the forecasted grip codes, retaining the nest image, placement scorer and predicted transport weights.*

**Interpretation** · In both corrected cases +32 stalled before release. In condition 7 it released without seating and the observed grip did not correct the ranking. Across 48 menus, 30 had no winning command. Sealed choices seated 8/48 per seed. Retrospective substitution reached 14/48 with six gains and zero losses. Always choosing +12 scored 15/48. The diagnostic required future observations of every branch and provides no deployable improvement.

**Physical scope** · Single-pad starts yielded 0/72 seats. Neither support direction met the matched reversal criterion. Wrist pitch at +12 separated in all eight support pairs. The two corrected cases also had depth differences exceeding 0.50 mm. These data cannot establish a pitch-specific cause or justify an additional grip coordinate.

**Integrity and RQ3** · The original sensor-only rankings were sealed before motion. Retrospective scores were sealed before grading. Replay matched all 144 original scores, 432 retrospective scores and 86,790 skill targets. Simulator object state was reserved for terminal scoring. The existing reader and scorer can recover a better ranking in two independent draws. Next replicate the level-support 16 mm effect on fresh development draws with the 4 mm comparison and fixed-command baselines. Keep the incumbent and all skills frozen. Training, expanded collection and confirmation remain on hold.

[Report and figure](reports/revision-attribution-20261213/README.md) · [Code and replay](training/revision_attribution/README.md) · [Decision](reports/revision-attribution-20261213/summary.json) · [Independent checks](reports/revision-attribution-20261213/independent.json)

<!-- page: s21-32 -->

<a id="s21-32"></a>

### 21.32 Does the forecast error replicate and does switching beat a fixed command?

**Verified · Forecast-related miss replicated · Adaptive benefit unresolved**

The [independent development study](plans/revision-replication.md) used eight fresh paired layout draws on the two level supports. Each draw crossed 4 and 16 mm pickup clearances. The existing right IO rack, three commands, three repeats, three v3 seeds, shared initial localization and skills stayed fixed. All 144 attempts arrived. The terminal checker counted 35 full seats, 17 partial seats and 92 other failures. Earlier trials do not contribute to these counts.

| Seats per method | 4 mm · 24 menus | 16 mm · 24 menus | Total · 48 menus |
|---|---:|---:|---:|
| Frozen v3 · always selected +32 | 11 | 0 | 11 |
| Fixed −12 | 0 | 0 | 0 |
| Fixed +12 | 12 | 12 | 24 |
| Observed-grip substitution | 11 | 12 | 23 |
| At least one seated command | 18 | 12 | 30 |

*Table 77. Each menu includes three separate executions. All seeds gave the same totals. The retrospective substitution used later sensor readings from every branch and cannot serve as a pre-pickup policy.*

**Replication** · At 16 mm on draws 3 and 5, +32 stalled three times while +12 seated three times. Substituting only the observed grip codes corrected every seed on every repeat. This meets the two-draw threshold. A 4 mm miss on draw 1 survived substitution and produced three partial seats after release.

**Fixed-command comparison** · The retrospective choice was always +12 at 16 mm and +32 at 4 mm. Relative to fixed +12 it gained six seats and lost seven at 4 mm. No draw gave a strict paired reversal. No condition had +32 seat 3/3 with both alternatives at 0/3. The forecast error recurs, but a clearance-dependent switch alone has no demonstrated advantage over fixed +12.

**RQ3 decision** · Retain the 16 mm failure as a forecast diagnostic. Keep v3 frozen. The remaining question is whether initial sensors identify repeatable +32 advantages within the 4 mm group while preserving +12 wins. Require a fresh advantage over the fixed baseline before claiming useful revision. No training or confirmation followed.

**Integrity** · Original choices were sealed before motion and diagnostic substitutions before grading. Replay matched 144 original scores, 432 retrospective scores and 86,356 skill targets. Setup geometry served construction and integrity checks. True tab state was confined to settled scoring and its verification.

[Report and figure](reports/revision-replication-20261213/README.md) · [Code and replay](training/revision_replication/README.md) · [Decision](reports/revision-replication-20261213/summary.json) · [Independent checks](reports/revision-replication-20261213/independent.json)

<!-- page: s21-33 -->

<a id="s21-33"></a>

### 21.33 Which regimes qualify for a forecast revision and retention study?

**Verified · Retention controls passed · Core qualification incomplete**

The [registered panel](plans/revision-panel.md) used six fresh matched layout draws, six regimes and three rounds of the full command menu. Every seed chose the same command on a given start. All 324 executions arrived, 150 released and 106 seated fully. The 108 menus share six independent layout draws.

| Regime | v3 choice | v3 seats | Observed-grip replay | Any seated command |
|---|---:|---:|---:|---:|
| IO free | +12 | 18 | 18 | 18 |
| OI free | −12 | 18 | 18 | 18 |
| IO close · 0.8 mm | +32 | 13 | 13 | 16 |
| IO level · 16 mm | +32 | 0 | 10 | 10 |
| OI level · 16 mm | +12 | 10 | 17 | 18 |
| IO level · 4 mm | +32 | 8 | 8 | 12 |
| **All 108 menus** | | **67** | **84** | **92** |

*Table 78. Each regime has 18 menus. One fixed action across the panel scored 35 seats for −12, 50 for +12 and 21 for +32. Excluding the 4 mm diagnostic as registered gave 59/90 for v3, 41/90 for fixed +12 and 76/90 for retrospective replay.*

**Interpretation** · Both free guide winners were selected and seated 3/3 with no alternative seats on all six draws. The close-stop +32 choice was the sole reliable winner on four draws. The original v3 already beat the best constant on this mix. The diagnostic gained 18 and lost one relative to v3, entirely at 16 mm. It required future grip observations from every branch.

**Why the core check failed** · At IO 16 mm, every +32 attempt stalled. The +12 seat counts were 1, 0, 2, 2, 3 and 2. Only draw 5 met the registered correction rule against a requirement of two. OI 16 mm independently exposed two repeatable +12 misses corrected to −12 on draws 4 and 6. No matched draw had opposing sole winners across the two guide layouts at 16 mm.

**RQ3 decision** · Preserve the retention controls and hold Phase 3B. Examine the existing IO 16 mm records for variation in released +12 outcomes before attributing those misses to forecasting. Keep the OI evidence separate. No automatic revision or learning occurred. The qualification draws are excluded from adaptation and evaluation. Six and eight distinct future draws respectively remain unused, with confirmation sealed.

**Integrity** · The sensor path reproduced all 324 initial scores and 972 retrospective scores. Replay matched 191,524 skill targets. Static geometry served setup and integrity. True tab state was confined to terminal scoring and verification.

[Report and figure](reports/revision-panel-20261213/README.md) · [Source and replay](training/revision_panel/README.md) · [Split audit](reports/revision-panel-20261213/roles-audit.json) · [Independent readback](reports/revision-panel-20261213/independent.json)

<!-- page: s21-34 -->

<a id="s21-34"></a>

### 21.34 Can pickup practice improve first choices beyond retrieval?

**Proposed · Design only · No change to C08**

The [detailed Phase 3B blueprint](plans/revision-forecast-adaptation.md) defines a separate prospective development question. The [3A core check](#s21-33) still failed. Later inspection of the IO 16 mm records found that all eight +12 misses occurred after release. Substituting stored free-pickup forecasts from matched qualification draws also reproduced the two guide-dependent replay choices. That retrospective check used experimental pairing and cannot serve as a policy. It motivates a sensor-only retrieval comparison.

| Evidence source | Planned use | Boundary |
|---|---|---|
| Completed qualification | Motivate the experiment and audit failures | Exclude all six draws from fitting, banks and fresh evidence |
| Pool A TRAIN | 72 right-station pickups, 24 per command | No historical development or placement labels |
| Six adaptation draws | 54 rack-free pickups ending at arrival | No rack, PLACE, seat label or terminal state |
| Eight evaluation draws | 48 unseen starts, 144 menus, 432 shared branches | Frozen before capture, choices sealed before motion, no updates |

*Table 79. Proposed costs and evidence boundaries. All branches and repeats from a draw inherit its role. The [reserved split ledger](reports/revision-panel-20261213/roles-audit.json) is unchanged.*

**Mechanism.** Preserve the original forecaster and add a separate four-output correction using frozen DINOv2 pickup features. Fit a command-specific ridge residual to the discrepancy between the original forecast and the frozen reader on sensor-only practice arrivals. Replay old pickups. Freeze Base, R, V, Q, the visual encoders, transport weights and all skills. Use only initial observations for ranking. The original scorer composes each proposed hold with the current camera-derived nest.

**Cheaper explanations.** Give the primary retrieval comparator the same old and new observations as the adapter. It searches by pickup images within public command and station. Two other retrieval arms test archive-only lookup and reuse of existing forecasts. Compare with a constant correction, CoordConv, archive-only and no-replay residuals, every fixed command and frozen v3. The observed-grip substitution remains a retrospective diagnostic.

**Decision and RQ3.** Pair actual seats against v3 across the full panel, protect free and close controls, separately test IO 4 mm restraint and both 16 mm corrections, then ask whether new practice and learned adaptation beat simpler alternatives. Report all eight draw contrasts. A human chose this repair. Autonomous attribution and the option of making no change remain a separate Phase 3C question requiring fresh evidence. The blueprint does not register a run, authorize a fit or promote a model.

[Design, decision criteria and fault tests](plans/revision-forecast-adaptation.md) · [Phase 3A report](reports/revision-panel-20261213/README.md) · [Qualification decision](reports/revision-panel-20261213/summary.json)

<!-- page: s21-35 -->

<a id="s21-35"></a>

### 21.35 Did the practiced forecast beat retrieval and preserve old choices?

**Verified development comparison · Repair rejected · No change to C08**

[Phase 3B](reports/revision-adaptation-20261213/README.md) executed the [prospective design](#s21-34). The six new rack-free draws supplied 54 sensor-only GRASP and CARRY examples. Every attempt ended at arrival. For each command, six new mean grip targets and 24 historical right-station TRAIN pickups supplied a DINOv2 residual on G. Original v3, R, Base, V, Q, both visual paths and the three skills stayed frozen. The fit, banks and all comparison arms were locked before capturing eight separate evaluation draws. A human chose to investigate G.

| First-choice seats | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| Frozen v3 | 75 | 75 | 75 |
| Primary DINOv2 residual with replay | 92 | 96 | 96 |
| Matched sensor-only retrieval | 96 | 96 | 96 |
| Reuse of historical forecasts | 96 | 96 | 96 |
| Archive-only retrieval | 88 | 93 | 93 |
| Archive-only DINOv2 residual | 75 | 75 | 75 |
| Best global fixed action, +12 | 58 | 58 | 58 |
| Measured grip, retrospective | 97 | 97 | 97 |
| Any executed winner, hindsight | 106 | 106 | 106 |

*Table 80. Seats out of 144 menus per seed. All methods share the same 432 simulated attempts. The 38 menus with no winner remain in every denominator. See [all twelve arms](reports/revision-adaptation-20261213/panel.png) and [paired draw contrasts](reports/revision-adaptation-20261213/draws.csv).*

**What improved.** The primary gained 17, 21 and 21 seats. Each seed improved on seven of eight draws. Both grip-code error and the error in the weighted score difference fell on each 16 mm layout in every seed. Adding practice beat the archive-only residual. On OI 16 mm, switching from +12 to −12 recovered 14 seats per seed. On IO 16 mm, switching from +32 to +12 recovered 3, 8 and 8. Only one IO draw benefited in seed 0 against two required. No strict paired physical reversal qualified.

**Where transfer failed.** Free and close choices stayed intact. On IO 4 mm, seeds 1 and 2 changed every start to +12. Each gained six seats and lost seven. On draw 2 the original +32 seated three times and +12 failed all three times. Matched retrieval made the same changes. All three neighbors on every padded 4 mm and 16 mm query came from the new 16 mm practice. Free and close queries used only archive neighbors. This pattern is consistent with grouping distinct preparations together. The specific visual cue remains unknown.

**Decision.** Overall utility, forecast accuracy and the contribution of new practice passed. Retention, both targeted corrections across seeds and superiority over reuse failed. Retrieving observed codes and reusing old forecasts gave identical choices throughout. Retain v3. The Phase 3A core failure stands. For [RQ3](#s1), the open question is whether the robot can decide when existing examples suffice, when to revise a forecast and when to leave a working choice alone. A future Phase 3C selector needs independent development and fresh validation. Exclude these eight draws from both.

**Integrity.** All 1,728 pre-pickup choices reproduced in reverse order before execution. Detached RGB and joint packets reproduced the scores with extra files removed or poisoned. The observed-hand replay was sealed before terminal grading. The [methods record](reports/revision-adaptation-20261213/methods.md) documents a pre-capture directory error and the tuple-to-JSON comparison fix. The entire issued file reproduced byte for byte. No trajectory was retried. The [independent audit](reports/revision-adaptation-20261213/independent.json) reconstructed every terminal grade and all six checks. The confirmation set remains sealed.

[Report](reports/revision-adaptation-20261213/README.md) · [Split audit](reports/revision-adaptation-20261213/roles-audit.json) · [Implementation](training/revision_adaptation/README.md) · [Evidence ledger](reports/revision-adaptation-20261213/SHA256SUMS)

<!-- page: s21-36 -->

<a id="s21-36"></a>

### 21.36 When should the robot keep its original forecast?

**Verified development result · Selective repair passed · Three-way attribution unresolved**

[Phase 3C](reports/revision-selective-20261213/README.md) gave the robot three frozen ways to predict its grip. It could keep v3, retrieve a grip from past observations or apply the learned G correction. Six independent calibration draws supplied two familiar guide layouts each, with all three offsets attempted once. These 36 additional pickups had a rack present and ended at arrival. No placement label was collected. The 54 prior rack-free pickups remained in the fixed Phase 3B artifacts.

The robot used the starting cameras to estimate whether a query was close to the practiced starts. Outside support it kept v3. Inside, it chose the method whose three predicted scores best agreed with scores computed from measured hands on nearby calibration starts. The [plan](plans/revision-selective.md) preceded the [historical audit](reports/revision-selective-20261213/expert-audit.md). Fresh calibration alone set the radius and local error estimates. All 2,856 choices across 17 methods and three seeds were sealed before motion and reproduced from stripped sensor packets. No model weights or skills changed.

| Method | Six matched conditions, seats /144 | IO 10 mm challenge /24 | Combined /168 |
|---|---:|---:|---:|
| Frozen v3 | 78 / 75 / 75 | 0 / 0 / 0 | 78 / 75 / 75 |
| Full selector | 92 / 97 / 97 | 3 / 3 / 3 | 95 / 100 / 100 |
| Retrieve only inside support | 97 / 97 / 97 | 3 / 3 / 3 | 100 / 100 / 100 |
| Always retrieve | 104 / 104 / 104 | 7 / 7 / 7 | 111 / 111 / 111 |
| Always use adapted G | 86 / 104 / 104 | 0 / 7 / 7 | 86 / 111 / 111 |
| Measured hand, retrospective | 97 / 97 / 97 | 0 / 1 / 0 | 97 / 98 / 97 |
| Any seated alternative | 110 | 7 | 117 |

*Table 81. Triples correspond to seeds 0, 1 and 2. The eight fresh draws comprise 56 starts and 504 shared simulated attempts. The 10 mm challenge was scored separately. See the [paired results](reports/revision-selective-20261213/draws.csv) and [support decisions](reports/revision-selective-20261213/selection.png).*

**What passed.** The selector gained 14 / 22 / 22 net seats, improved on 5 / 7 / 7 draws, retained all 62 incumbent wins on the protected controls and made beneficial changes on at least two draws in each 16 mm layout. Each seed lost one incumbent win on the unprotected OI 16 mm condition. The support check accepted 15 of 16 starts at 16 mm, none of the 32 protected starts and three of eight at 10 mm.

**What the comparison ruled out.** At 4 mm, retaining +32 saved three seats that unconditional retrieval lost but also missed ten gains from +12. Gated retrieval matched or exceeded the full selector across seeds. Adapted G never uniquely won on any start. The registered selective repair succeeded, while the case for learning a three-way choice remains open. A human still chose the candidates, the practice preparation and the proxy objective.

**Why the proxy matters.** At 10 mm the measured-hand replay chose +32 on 71 of 72 seed-menu decisions. In the 24 corresponding physical trials that command never released. All 24 +12 trials released and seven seated. At 4 mm the measured-hand replay chose +32 throughout, although +12 seated on 15/24 menus against 8/24. [Measured scores and actual outcomes](reports/revision-selective-20261213/measured-vs-executed.csv) show a limit of relying on agreement with the current reader and scorer. They do not isolate which component lost the relevant information.

**RQ3 decision.** Retain v3. On independent development examples, determine whether the current measured grip code supports predicting release failure or whether a richer observable reading is necessary. Compare the cheaper explanation first under [§16.1](#s16-1). Keep the skills frozen and retain all failed cases. These evaluation draws are retired from further selection and fitting. No new hand feature, unrestricted autonomous discovery or deployment change is claimed.

[Report and exceptions](reports/revision-selective-20261213/README.md) · [Independent checks](reports/revision-selective-20261213/independent.json) · [Reproduction](training/revision_selective/README.md) · [Ledger](reports/revision-selective-20261213/SHA256SUMS)

<!-- page: s22 -->

<a id="s22"></a>

## 22 References · Grasp selection and skill composition

**Verified**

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

<!-- page: s22-1 -->

<a id="s22-1"></a>

### 22.1 References · Learned targets and failure attribution

**Verified**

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

<!-- page: s22-2 -->

<a id="s22-2"></a>

### 22.2 References · Decision quality and world models

**Verified**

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

<!-- page: s22-3 -->

<a id="s22-3"></a>

### 22.3 References · Sensing, adaptation and learning objectives

**Verified**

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
