# TheOneWAM — Discovering which physical consequences a robot needs to predict

**Research idea · December 5, 2026.** Our original question is how a robot chooses which known physical consequence to predict. This longer-term question asks how it learns that its list is missing something. The Franka rack example is a thought experiment.

> When two actions look equivalent to its world model but lead to different outcomes, TheOneWAM designs an intervention to discover the missing physical consequence and learns to predict it across skills.

## How the idea evolved

| Version | Core question | What changes |
|---|---|---|
| Scene-conditioned prediction · 70/100 | Given a skill and a scene, which physical consequence should the robot predict to choose an action? | A robot carrying a part might predict clearance near an obstacle or slip when its grip is shallow. A predictor trained on carrying could also guide lifting. The designer supplies the menu of consequences. |
| Cross-skill action repair · 83/100 | Can the robot learn during carrying how a motion edit changes a physical outcome, then use that knowledge to repair a lift? | Paired executions teach the effect of an edit, such as how smoothing acceleration changes slip. The designer still specifies what quantity the model should learn to predict. |
| Consequence discovery · originally nicknamed the “90 idea” | How can the robot recognize that its current menu misses something, work out what to measure, and turn that measurement into a reusable prediction? | The robot proposes a measurement that explains a previously unresolved action choice. It designs an intervention to distinguish that explanation from alternatives. |

The scores record the discussion as it happened. [Likely] The original 90/100 assessment overstated our confidence in novelty, particularly given ReSYNC’s work on discovering concepts from failures. The specific WAM question below remains open in the papers we checked. Scene-conditioned selection decides when to query the discovered consequence, and action repair gives the planner a way to use the answer. [Original Feishu proposal](https://bcnyu2q45ip5.feishu.cn/wiki/MI5FwUv5fiPiBZkQkfNcqHwZnWd) · [ReSYNC](https://arxiv.org/html/2606.18328v2)

## Where the project stands

[Certain] The TD-MPC2 checkpoint gives us an experimental base for trying different ways to score candidate motions. In the documented pickup study, the frozen checkpoint with task-specific physical scoring picked up and held the cube on 16/16 held-out resets. The original checkpoint achieved 0/16 on those same resets. The team specified what to estimate, including whether the fingers held the cube. Choosing among known consequences, discovering a missing one, and transferring its predictor across skills are proposed next stages. A fixed discovery procedure is sufficient for this proposal: the robot expands what it can forecast. Improving the discovery procedure itself would be a separate research question. [Pickup experiment](/media/rae/Fuwei/TheOneWAM/outputs/grasp_grounded_round5/README.md)

## Running example — a long part and a rack

Imagine a Franka carrying a long, flat part to a rack. Two trajectories bring the gripper to the same target pose with comparable minimum clearance. The part translates very little relative to the fingers in either execution. Yet one delivers the part aligned with the rack, and the other delivers it crooked. Suppose this difference persists across repeats even when clearance and translational slip are measured accurately. Perfecting the two existing predictors would still leave the planner with a tie.

One candidate explanation is that the part **rotates relative to the gripper during braking**. A rival explanation is that the wrist rotates and the part moves with it. Both can produce visible rotation in the camera frame, but they suggest different repairs. Changing the commanded wrist orientation may correct the latter. Moving the grasp closer to the part’s center or smoothing deceleration may reduce the former.

We can use relative rotation to construct and audit this example. The learner would receive generic observations, such as motion tracks on the part and the gripper, plus executable actions and task outcomes. We withhold the label “rotation during braking.” What the robot needs to discover is an actual measurement on a trace. Giving it a human-readable name afterward is optional.

**What the robot must actually sense.** Wrist encoders tell us how the wrist moved. Distinguishing motion of the part inside the grip requires an independent observation of the part. Generic visual tracks are one possible input and carry a perception cost. For this proposal, use observations that would also be available on hardware when running the learner in simulation. Reserve simulator-only poses for an independent audit. If the observations cannot distinguish wrist motion from object motion, this setup cannot test the claim. Supplying a ready-made relative-rotation signal would test a narrower question about choosing and forecasting an existing measurement.

## Proposed discovery mechanism

1. **Find an action choice the existing measurements cannot explain.** Identify executions in which the known consequences agree within measurement tolerance but the action preference is repeatable. In simulation, compare candidate actions from matched initial states. Check the actual values of the known quantities. If measured clearance already explains the outcome and only predicted clearance is wrong, improve that predictor. An isolated noisy failure gives little reason to add a new target.
2. **Propose a missing measurement.** Search for short, observable changes involving objects, their relations, and time intervals. In the rack example, candidates might capture rotation in the camera frame, wrist rotation, or rotation of the part relative to the fingers. Task outcomes can identify which pairs deserve examination. The proposed measurement itself must be computable before the part reaches the rack, so the learner cannot use a frame showing the failed insertion as its explanation.
3. **Design an intervention on which rival explanations disagree.** For example, hold the wrist trajectory and braking profile fixed while changing the grasp offset. Match clearance and relative translation as closely as possible. Ask each explanation to predict what changes before running the trial. A complementary trial could vary commanded wrist rotation with a stable grasp. If the chosen edit produces indistinguishable predictions, find a more informative edit or retain the uncertainty.
4. **Turn the measurement into a forecast.** Distinguish two functions. A measurement reads a short *executed trace* and supplies a target. A forecaster sees the *current observation and a proposed motion* and estimates that target before execution. In the example, the planner could compare predicted relative rotation under different braking profiles and choose the edit expected to preserve alignment.
5. **Carry the predictor into another skill.** Freeze the model trained during carrying and let a lift planner query it before raising an off-center part. Test whether it ranks candidate lifts or repairs a poor lift without receiving lift-specific rotation labels. Keep the object fixed initially to isolate cross-skill transfer. New objects pose a separate generalization question.

## What counts as a discovery

The existing measured consequences leave a repeatable decision unresolved. A proposed quantity distinguishes the actions, has a definition someone can independently apply to a physical trace, and responds as predicted to a fresh intervention that separates rival explanations. The robot can forecast it early enough to influence a decision. Cross-skill reuse adds a further requirement: the frozen forecast remains useful to a different skill.

A generic success score could separate good carries from bad ones without identifying any measurable physical quantity. A camera feature could look predictive until grasp offset and braking intensity vary independently. The measurement and intervention requirements address these two alternatives. If several explanations remain equivalent under all available interventions, the honest conclusion is that a useful distinction was found and its physical interpretation remains ambiguous.

## A possible first study

Begin with one long part, a carrying task for discovery, and a lifting task reserved for transfer. Vary grasp offset, braking intensity, and commanded wrist motion independently. Include cases in which a hard brake succeeds and a gentle brake fails. Reserve fresh combinations for evaluation. Simulator measurements of rotation can be used for independent scoring. Record which observations and labels each method receives.

| Question | Evidence to collect |
|---|---|
| Is a missing consequence needed? | Match trials using measured clearance and relative translation, and quantify how often a repeatable outcome difference remains. |
| Did the chosen intervention distinguish explanations? | Record rival predictions before each trial. Compare active intervention selection with random or passive collection at equal interaction budgets. |
| Can the discovered quantity be audited and anticipated? | Independently recover it from fresh pre-outcome traces. Evaluate how accurately the model predicts the direction and magnitude of change under a new edit. A hand-specified rotation predictor gives a reference for how useful this quantity could be. |
| Does it improve decisions in another skill? | On held-out lifts, compare candidate ranking and executed success with and without the frozen predictor. Give a direct success predictor and a general action-conditioned world model the same observations, training interactions, permitted edits, and search budget. |

Separation of successful and failed carries alone would establish a correlation. Predicting a fresh edit gives evidence about intervention effects. Improving lift decisions with a frozen predictor addresses reuse. Report each outcome separately so that a positive result on one question does not stand in for the others.

## Prior work and scope of the novelty judgment

[Certain] The closest precedent for the failure-triggered discovery step is ReSYNC. It learns recovery skills and relational predicates from failure-recovery experience for use in abstract planning. Hausman and colleagues also showed a robot can deliberately manipulate an object to distinguish competing articulation models. These papers establish precedents in planning and interactive perception. [ReSYNC](https://arxiv.org/html/2606.18328v2) · [Active Articulation Model Estimation through Interactive Perception](https://karolhausman.github.io/pdf/icra15articulation.pdf)

[Certain] For the world-model comparison, Wei and colleagues study how a planning objective and candidate actions determine which physical distinctions a model must preserve. HiTac-WAM gives a concrete architectural comparison: it ranks candidate actions using predefined forecasts of contact, deformation, and slip. [What Must a World Model Distinguish for Planning?](https://arxiv.org/html/2609.33030v1) · [HiTac-WAM](https://arxiv.org/html/2608.19574v1)

[Certain] Ugur and Piater learned action-effect categories from robot exploration. Silver and colleagues invented state predicates to support bilevel planning. Veeriah and colleagues learned predictive questions useful as auxiliary tasks in reinforcement learning. HiTac-WAM predicts specified tactile consequences to rank action candidates, and WhatIf compares candidate futures under shared physical conditions. [Ugur and Piater](https://www.cmpe.boun.edu.tr/~emre/papers/Ugur-2015-ICRA.pdf) · [Predicate Invention for Bilevel Planning](https://arxiv.org/abs/2203.09634) · [Discovery of Useful Questions as Auxiliary Tasks](https://papers.neurips.cc/paper_files/paper/2019/hash/10ff0b5e85e5b85cc3095d431d8c08b4-Abstract.html) · [HiTac-WAM](https://arxiv.org/html/2608.19574v1) · [WhatIf](https://arxiv.org/html/2611.33745v1)

[Likely] The distinctive part is the criterion for expanding the model. An unexplained action choice supplies the reason to seek a new target. A deliberately chosen intervention supplies evidence for which physical measurement to keep. The product of that process is a forecaster that a different skill can query before acting. The focused prior-art check found precedents for the ingredients and no direct match for that whole formulation among the works examined. Priority remains open.

## Open design decisions

The discussion left open how to represent candidate measurements, what generic tracking capabilities to supply, how to choose interventions under a budget, and when evidence is sufficient to keep a new predictor. These choices determine how much discovery the method actually performs. A short list of named failure modes reduces the problem to choosing among designer-specified targets. A fully unconstrained latent variable can encode task success or background cues. The research challenge is to supply enough structure for a reproducible physical measurement while leaving the decision about *what to measure* genuinely open.

## Implementation plan for the four-skill pilot

**Working hypothesis.** After a robot fails to distinguish two candidate motions, a short sensor trace can reveal a physical quantity worth forecasting. The research output is a measurement the robot can compute after an interaction, a forecast it can use before acting, and evidence about which decisions that forecast improves. The first pilot tests whether our CARRY data are suitable for asking this question. The long-part example above illustrates a possible discovery. The cube pilot has no prescribed answer.

### Boundary with the current policy

[Certain] The raw sensor policy consumes two RGB views, joint and finger encoders, and previous issued commands. It forecasts a visual representation, finger opening and controlled-placement probability for each of four candidate skills. Its motor head emits a short joint-command chunk. The forecasting head indexes the skill; it does not take two alternative CARRY chunks as explicit queries. [Current model interface](/home/rae/Documents/ChatGPT/TheOneWAM-build/artifacts/clear70-motor-play/foresight70/raw-sensor-policy/METHOD.md)

**Proposed decision interface.** Freeze the controller for the first study. At one decision boundary it proposes its usual motion. A second candidate makes one logged, feasible edit. Give every comparison method the same pre-action history and the same candidate descriptions. Describe a closed-loop candidate using only the command prefix and continuation rule known when it is proposed. The commands eventually issued by the feedback controller are useful execution records, but future feedback would leak the outcome into a pre-action predictor. Begin with two candidates. Whether to extend to more skills or end-to-end learning depends on what the pilot reveals.

### Module 1. Build a record for each physical comparison

**Input:** A/B/A executions from the collection chat. A is the original CARRY motion, B edits one aspect, and the last A repeats the original. Record all three even when their outcomes agree.

**Output:** One manifest row per branch with group and layout IDs, checkpoint, pre-action history, fork tick, proposed edit, actual commands, common time base, both camera streams, encoders, observation quality and independently scored outcome. Keep the prefix or its replay pointer and the measured start mismatch. Link longer-term controlled placement to the group as a secondary outcome.

For the first pass, pick a short, common evaluation horizon tied to the motion under study. For instance, if both candidates are meant to cross a divider, record whether the cube completed that crossing while retained by a common deadline. A slow candidate that simply stops should not earn success. Mark occlusions or ambiguous outcomes explicitly. Simulator state can help audit a scorer separately. Use the same learner-visible inputs that could be obtained on hardware.

### Module 2. Decide whether there is a missing prediction to investigate

**Input:** All fork groups, including agreements. Inspect the same nominal motion repeated from matched starts to estimate reset, sensor and execution variability. With sparse groups, report raw counts and inspect traces. Repeat both A and B on promising fresh training starts, counterbalancing execution order, before treating a single A/B/A disagreement as reproducible.

**Three comparisons matter.** First, can an action-conditioned baseline rank the branches once it sees the proposed motion edit? Second, do the *measured* physical quantities already available over the same window explain the preference even when the model forecasts them poorly? Third, can a flexible direct outcome predictor rank the candidates using the same pre-action observations and commands? Name the existing measurable quantities explicitly; a latent vector and a success probability do not establish that every physical effect has been measured.

**Output:** A ledger assigning each usable pair to an observed explanation, unreliable evidence, or a repeatable difference still unexplained by the tested measurements. Reserve the last category for discovery. If ordinary command conditioning fixes the ranking, record a concrete improvement to the base model. If the sensors cannot distinguish the outcomes, record the sensing gap. Either finding is useful.

### Module 3. Propose a measurable outcome from traces

The active implementation below learns a scalar reader from the recordings. The explicit search described here serves as an interpretable comparison.

**Input:** Comparison groups from training layouts, including ordinary successful executions and equal-outcome controls. Specify the observation window in advance and end it before the scored event becomes visible. For example, a signal measured after the cube hits the floor would make a poor explanation of why a planned carry is about to fail.

**First implementation:** Search a small family of functions over generic observable signals. Start with encoder motion and opening, and, if trackable, movement of visible patches over time in each camera. Allow operations such as relative displacement, change over a short interval, and peak or duration. Record each candidate's formula, units, reference frame, time interval and visibility requirements. A pixel-distance measurement remains in pixels until calibration or an independent check supports a physical interpretation. A cube with an ambiguous visual orientation may support translation measurements while leaving some rotations unobservable.

**Output:** A short list of measurements that distinguish action outcomes on separate development layouts beyond the recorded known quantities and that remain repeatable across A runs. Keep competing explanations. The team supplies the observations and family of allowed operations; the system chooses the quantity and window within that family. If a researcher chooses the final quantity after watching the videos, report that run as a human-specified baseline.

### Module 4. Choose a physical test that separates explanations

**Input:** The candidate measurements, accounts of how they relate to the outcome, and a bounded set of executable edits. Rank proposed tests by how strongly the accounts disagree about an observable result relative to repeat variability. Log each prediction and its direction before executing the test. Include a random choice of edit under the same interaction budget as a comparison.

For example, transport acceleration and distance from the divider may happen to vary together in the recordings. A feasible test would vary acceleration along the same path and vary path clearance at similar acceleration. Check the executed traces to see how independently these factors actually changed. Use fresh training starts. If the available motions leave both explanations making the same predictions, mark them unresolved.

**Output:** Intervention records, rival predictions, measured responses and which explanations remain plausible. Passing this step supports the measurement in the tested conditions. It may leave multiple physical mechanisms compatible with the evidence.

### Module 5. Learn the forecast and put it back into a decision

Keep two functions separate. The **measurement** reads a short executed trace and returns a value and an observability flag. The **forecaster** takes only pre-action sensor history plus one candidate motion and predicts that value. Train the forecaster on source-skill traces labeled by the accepted measurement. Include uncertainty or abstain when the source data do not cover an edit. Compare against a forecaster of the existing quantities and a direct success scorer with comparable data and capacity.

For a first implementation, fit a small candidate scorer on source training data with the base forecasts and the newly predicted quantity. Compare it against the same scorer with the new input removed and against a generic extra learned feature of similar capacity. Use the same candidate bank and controller continuation. Measure forecast error against observed values, within-group ranking, actual task outcomes, and the paired wins and losses specifically when the added forecast changes the choice. A useful retrospective measurement can still be too difficult to forecast before execution.

### Module 6. Test reuse on another skill

Freeze the measurement definition, forecaster, and normalization learned on CARRY. Pick a distinct context where the measurement has the same physical interpretation and where the new skill has a real choice between motions. A candidate is the lifting part of GRASP, if the quantity is meaningful after finger closure and visible there. Holding the object and camera setup fixed initially isolates the skill change. Choose the transfer setting before examining its outcome labels.

Use the target task's stated goal to rank alternatives. Record whether that ranking rule is specified in advance or fitted using target data. For the zero-shot claim, withhold target-skill consequence supervision and tune nothing on the final test. Evaluate (1) whether the frozen forecast predicts the measured outcome on this skill and (2) whether using it improves executed decisions over the same planner without it. If only the first transfers, report predictor transfer; the benefit to action choice remains open.

### Work order and first handoff

1. **On receipt of the pilot:** replay one whole group, align frames to commands, inspect start matching and visibility, and count A/A disagreements alongside A/B differences. This is a data audit. It neither requires retraining the backbone nor establishes novelty.
2. **First decision:** if the records support a meaningful repeated ranking difference, build the command-conditioned baseline and audit the known measurements. With too few independent starts to fit it, collect more development groups around specific ambiguities identified in the audit. Agreement-only groups also quantify how often the proposed edit matters.
3. **Development:** fit candidate measurements on discovery layouts, compare proposals on separate development layouts, then execute the discriminating tests. Keep every branch, repeat, and derivative of one start in the same split. Reserve fresh layouts for final evaluation and keep the target skill out of predictor tuning.
4. **Confirmation:** freeze the measurement and test plan, execute source-skill candidate comparisons on fresh starts, and then run the held-out skill comparison. Report the denominators and uncertainty by independent start or layout. The small incoming pilot is for deciding what deserves this investment.

The first useful deliverable is a replayable pair for which we can say exactly what the model saw, which motion changed, which outcome repeated, and what its existing measurements still cannot explain.

## Earlier design for an explicit-measurement baseline

This is a candidate implementation for the pilot. It keeps a learned latent state for forecasting, and uses a small search over observable motion relations to define what an added forecast means.

| Module | Implementation choice | Training signal or decision rule |
|---|---|---|
| 1. Pair records | A dataset loader joins camera frames, encoders, proposed command chunks and issued controls by time. It returns A, B and repeated A as one group, with visibility flags and a separately scored endpoint. | No network. Keep branches of a start together and split by layout. |
| 2. Reference model | Freeze the current 96-dimensional history representation. Embed the candidate five-step, seven-joint command chunk and jaw command with a small multilayer perceptron. Concatenate both vectors and fit a small outcome head. Encode any longer edit by parameters known at proposal time. | Fit pairwise logistic ranking loss on branches with a reproducible preference. Use agreement groups to check spurious differences. Separately test a retrospective baseline using known measured quantities. |
| 3. Discover a measurement | Track generic points in the original recorded views. Group locally coherent motion, reject occluded or inconsistent tracks, and use repeatable rules to select group pairs across clips. Enumerate a short expression over groups, coordinates, time windows and a temporal summary. Each expression evaluates to a scalar plus a visibility flag. | Add one expression at a time to a baseline for retrospective ranking. Compare held-out ranking loss on identical observable groups, repeat variability on A/A, expression simplicity, and coverage across all outcomes. Preserve fresh layouts for confirmation after search. |
| 4. Choose an experiment | For the surviving expressions, fit small source-data models of how their values and the outcome change under candidate edits. For feasible edits, compare their predictions of a shared observable such as branch preference, adjusted for repeat variability. | Execute an edit where rival accounts make different predictions, record what each predicted beforehand, and compare with the measured response. If neither model supports predictions for an edit, gather coverage before treating the result as a test. |
| 5. Forecast the accepted target | Freeze the selected expression. Apply it to executed source-skill clips to create measurement targets. Fit a small regression head on the pre-action history representation and proposed command embedding. | Minimize a robust regression loss on observable clips. The planner gets the predicted value. An equal-capacity baseline receives the same history and commands and learns directly from outcomes. |
| 6. Transfer | Load the same expression, normalization, and forecast weights under a held-out skill. Supply that skill’s candidate commands in the same convention. | Score measurement prediction and executed choices separately. Inspect command and visibility coverage before interpreting transfer failures. |

**Track identity matters.** A local track number changes between recordings. A transferable expression needs a rule for finding its arguments again, such as comparing a moving group to a group whose motion is consistently coupled to gripper movement. Learn or select the rule on source layouts, freeze it, and render overlays on other layouts. If the rule cannot identify its inputs, the expression returns “unobservable.” A relation measured within one image view has image-plane units; a 3D interpretation needs additional evidence.

**Paired objective.** For a group where A is preferred, the ranking loss is softplus of score(B) minus score(A). For a candidate trace measurement m, fit a simple ranking correction from m(A) and m(B) on training layouts. Compare held-out loss against the same scorer without the correction. Reverse or randomize branch order during fitting, exclude terminal frames from m, and audit whether visibility alone predicts the outcome. The archived winner contains the extraction rule, group selection rule, units, time window, visibility rule and fresh-intervention results.

**Latent alternative.** A separate comparison can learn a one-dimensional projection of early post-action visual features from the same pairs. Freeze it, train a pre-action head to predict it, and test transfer at the same budget. If this works, it establishes useful latent prediction. A physical interpretation additionally needs an independent measurable relation and interventions on which rival interpretations disagree. Retraining the entire visual representation is a later design choice if the frozen encoder loses essential information.

## Active implementation plan after the paired-pilot handoff

**Primary method.** Fit a reader on short, time-aligned, early post-action camera and encoder traces. It returns a scalar z. Use repeated paired preferences to train a correction to a frozen command-conditioned baseline. Keep branch IDs, edit names, terminal observations, and task outcome labels outside the reader inputs. Outcome labels supervise training. Freeze the reader, then fit a forecaster of z from the pre-action history and candidate commands known at decision time. Compare the resulting planner against the direct outcome baseline and explicit-measurement baseline with matched data, action candidates, and search budgets.

**Test sequence.** Reproduce one collection group, check A/A variability and which proposed commands differ, then report counts by independent start and layout. Use the first pilot to establish data suitability. If additional collection is needed, retain equal-outcome groups and sample motions that break correlations between edit identity and success. Keep all branches from a layout in one split. Evaluate retrospective reader ranking and prospective action choice separately. Freeze source weights before a new intervention and a held-out skill test. Report a predictive latent as such until independent sensor evidence supports a physical interpretation.

## First latent reader study

[Certain] The first implementation ran 330 new simulated branches across 92 distinct upstream training-pool layouts. On the held-out CARRY route-height and equal-height-range panels, the latent forecast added zero successful choices over the direct scorer. A geometric control explained all three informative speed comparisons. The frozen CARRY forecaster predicted its reader less accurately than the source-training mean during GRASP lifting, and both candidate lifts passed on every tested layout. These experiments establish a reusable implementation and controls. The proposed discovery and cross-skill benefit remain open. [Methods, results and rerun commands](/home/rae/Documents/ChatGPT/TheOneWAM-build/artifacts/clear70-motor-play/foresight70/latent-discovery-v1/REPORT.md)


## Checkpoint timing and paired-effect forecasting

[Certain] In the follow-up study, two diagnostic CARRY layouts could be rescued by switching to brisk travel at the initial fork. A delay of one camera interval (0.17 s) was already too late in the tested grid. The opposite early preference reproduced on layout 011. On the 12-layout primary test, only one of 57 matched live decisions changed the crossing outcome. The learned paired-change forecaster reduced reader error from 0.0607 to 0.0372, but predicting zero change gave 0.0300. The study also tested both motion heights on four additional layouts with the weights frozen. [Full study](/home/rae/Documents/ChatGPT/TheOneWAM-build/artifacts/clear70-motor-play/foresight70/checkpoint-effects-v2/REPORT.md) · [Supplemental test](/home/rae/Documents/ChatGPT/TheOneWAM-build/artifacts/clear70-motor-play/foresight70/checkpoint-effects-v2/crossed-height/REPORT.md)
