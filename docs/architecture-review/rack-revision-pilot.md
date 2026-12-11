# TheOneWAM fixture-transfer pilot

**Decision record · 6 December 2026 · Stage 1 completed · later stages pending.** This is the current experimental plan. The [architecture note](DESIGN.md) defines the model. The [earlier research plan](../world-model-research-plan.md) records the broader programme.

**Stage 1 execution update, 6 December 2026.** The 16 fixture A first-pass attempts are complete. The router switched from GRASP to CARRY with open fingers in all 16. Every terminal view showed the tab at the pickup area. The lip comparison is inconclusive, and stages 2–4 remain pending. [Full sensor-only qualification record](/media/rae/Fuwei/TheOneWAM/outputs/fixture-A-qualification-v1/REPORT.md)

## Question and industrial setting

Can placement practice on an adjustable fixture teach GRASP and CARRY to forecast a property of the arriving hold that helps select the first grasp at a second fixture? The robot sees the requested opening before pickup. Fixture B uses the same visible clearance relationship and the same PLACE operation as fixture A. All weights and motor skills are frozen on B.

Think of a robot loading a workpiece into a receiving fixture. Two grasps can both transport the part, while only one leaves room for the jaws to withdraw after seating. Gleason documents a machine-tending cell that routes incorrectly oriented gear blanks through a regripping fixture. Our industrial measures are first-pass seating and the amount of new practice needed to commission the operation. Cycle-time or downtime savings require measurements beyond this pilot. [Gleason case study, p. 34](https://www.gleason.com/en/products/automation-products/automation/automation/ar-series-adaptable-and-flexible-robotic-material-handling/brochures/article-sew-eurodrive-speeds-throughput#page=3)

DAF already predicts future skill affordances. SE-JEPA already improves latent predictions by replaying experience against a fixed reference encoder. The hypothesis here is that a new skill supplies a *new forecast target* for archived upstream recordings, and that this target changes a useful decision elsewhere. A single-fixture gain establishes only adaptation. [DAF, Algorithm 2](https://arxiv.org/html/2011.08424) · [SE-JEPA, §§3.2–3.5](https://arxiv.org/html/2611.39434v1#S3.SS2)

## Scene and records

Use one long tab, two candidate longitudinal grasp offsets (−12 and +12 mm), one CARRY profile, and one previously qualified PLACE controller with the requested nest as its target. The offsets are commanded actions. They do not describe the actual hold. Start with the same part family on both fixtures. On A, a visible reversible lip can sit on either end of the opening at either workspace side. Separately vary the tab's initial presentation. B has a different fixture body or slot spacing, with a visible lip and clearance demand within the range practised on A. Fix B's design and the evaluation factors before seeing B outcomes.

| Record set | What it contains | Allowed use |
|---|---|---|
| **Tray archive** | Synchronized pickup, post-GRASP and end-of-CARRY observations of the long tab, commanded parameters and measured finger/arm history. | Train the shared model and later forecast a reader-derived target. Only executed placements have seating labels. |
| **Fixture A qualification** | Complete development attempts with both grasps. | Qualify the executors, cameras and informative interventions. Keep the linked pickup-to-seat outcomes out of fitting and model selection. |
| **Fixture A practice** | Independently prepared held parts. Observe each hold, execute PLACE, record release and withdrawal. | Learn the grip reader and seating scorer. Reserve whole held-part setups and sessions for development. |
| **Fixture B test** | Fresh end-to-end trials after every model is frozen. | Score precommitted choices and run offline diagnostics. Keep B practice, model updates and threshold selection at zero. |

The existing cube experiments do not establish that a long-tab archive or suitable PLACE executor exists. First check coverage and provenance. If either is missing, collect the base archive or qualify PLACE on A and record the cost separately. Build and freeze the tray archive without using rack outcomes to select trajectories.

## Sequence and decisions

| Stage | Planned work | Evidence required to proceed |
|---|---|---|
| **1 · Qualify A** | **16 full runs** at one workspace side. Cross two lip positions, two visible tab presentations, two grasps and two ordinary resets. Randomize order. Confirm the other workspace side has a clear view during A practice. | Both grasps can lift and arrive. Withdrawal footage resolves seating. At a fixed side a repeated lip reversal changes which grasp seats. The two presentations also give a same-command contrast in the observed hold. If these effects cannot be produced reliably, diagnose the scene before training. |
| **2 · Learn on A** | **48 placements**, a starting budget. Use 24 independently prepared setups, balanced over the two sides and two presentations (six per combination). Recreate each setup with each lip direction. Group-split 16 setups for fitting and eight for development, balanced across combinations. | Each lip direction has readable successes and misses. The predicted ordering from an actual handoff helps identify which placement works. Compare a head on the frozen state and a reader with access to held-part RGB and finger history. If both fail, resolve observability or data sufficiency. |
| **3 · Revise in replay** | Freeze the A reader, fixture encoder and seating scorer. Apply the reader to observed tray arrivals. Train a small branch to predict that target through GRASP → CARRY. Keep executors and the base transition frozen for our method. | Verify transfer of the reader across archive and practice views using held-out grip footage. Check forecast error and ordering on reserved tray trajectories. Log predictions from three points: actual arrival, actual post-GRASP plus imagined CARRY, and both skills imagined before pickup. This localizes where useful information disappears. |
| **4 · Freeze and test on B** | **32 complete executions**: two workspace sides × two lip positions × two presentations × two grasps × two fresh resets. Eight factorial conditions, each with two matched grasp pairs. | Seal all model versions, preprocessing, action scores and proposed choices before the corresponding pickup. Execute both grasps from separately matched resets. All methods share the same executed branches. |

Stages 1, 2 and 4 total **96 proposed executions**. This excludes any missing base data, executor qualification beyond the pilot, retention trials and subsequent replication. Stop after a failed feasibility gate. The 32 runs give eight distinct B conditions on one fixture, so this is a mechanism pilot. For a broader transfer claim, reserve additional fixture bodies and sessions, and size the follow-up using a prespecified worthwhile seating gain.

## Fair comparisons

Give every learner the same recordings, user goal, pre-pickup requested-nest RGB, commands, decision time, sensor histories and candidate list. Track interactions and tuning budget, initialize from matched sensor-only base weights where applicable and record variation across training seeds. Fix the compared configurations on A. Pay special attention to baselines that can learn from the unlinked datasets.

| Comparison | What it tests |
|---|---|
| Fixed grasp and best left/right mapping fitted on A | Whether destination side or one generally good grasp solves the scene. |
| Strong head on frozen base dynamics | Whether the old state and transitions already retain the needed information. |
| DAF-style joint affordance fine-tuning and SE-JEPA-style fixed-latent replay with a placement head | Whether ordinary skill lookahead or more accurate prediction in the existing latent space suffices. These are mechanism-matched adaptations. |
| Direct RGB-to-choice scorer and ordinary fine-tuning **with the same teacher targets** | Whether retrospective supervision explains the gain. A direct scorer may distil scores for candidate grasps from the teacher applied to archived arrivals and A fixture views. Mark those scores as estimates. Every approach has the same new placement outcomes. |
| Full revision, branch-disabled scorer, and a scorer trained without the extra branch | Whether the new forecast affects the deployed choice. The trained ablation guards against an artificial loss caused by removing a feature only at inference. |

## Defeat the left/right shortcut

1. **Hold location fixed, reverse the lip.** On pairs where actual seating preference reverses, check whether the model reverses its first choice.
2. **Translate the fixture, retain the lip.** Where the physically successful grasp stays the same, check that moving to the other side preserves the choice.
3. **Hold fixture and command fixed, vary pickup presentation.** Use wrist video and finger traces to check blindly whether the relative position of the tab in the jaws differs at arrival. Compare the pre-pickup forecasts to the two observed arrivals. This tests whether the code says more than the grasp sign.
4. **Swap only the predicted grip during offline rescoring.** Exchange the grip input between matched same-command cases with different observed holds. Keep base state, visible fixture, candidate actions and other scorer inputs fixed. Re-rank the candidates against actual paired outcomes. Include a sham swap between similar holds. Choose matches by prespecified sensor criteria independently of success. Interpret swaps only where the exchanged input is plausible with the remaining inputs. No qualifying pairs means the intervention is inconclusive.

A swap effect shows dependence on a channel. A physical reversal, agreement with observed holds, a larger loss from meaningful than sham swaps, and a gain over the same-target direct scorer together support a decision-relevant grip forecast. Calling the learned quantity finger clearance or exposed length requires an additional controlled physical intervention.

## Outcome, permissions and interpretation

Use wrist/workspace RGB, measured finger and arm readings, recorded commands, and the operator's intended goal. The requested-nest crop is obtained from the public camera and goal by a fixed procedure defined on A. Use the same procedure on B. Keep the held-part reader's view focused on the hand and part. Inspect camera coverage for both workspace sides and split sessions before fitting. Verify provenance of all weights, labels, selection and rewards. Exclude simulator pose, contact flags, depth buffers, masks, hidden success, simulator-selected examples and privileged scoring. Use ordinary resets and check start matching with sensors. Layout identifiers are for bookkeeping.

Primary outcome is first-pass visible seating after the fingers open and withdraw. For example, the tab rests inside both guides against a visible stop and stays there after withdrawal. Freeze that rubric and example frames on A. Blind video reviewers to predictions and method. Record seated, missed or unknown. Count failed lifts and carries as end-to-end failures. Report per-cell results, all-case completion with unknown-outcome bounds, matched wins/losses, repeat disagreement, and regret against the better executed branch. Keep both-success, both-fail and unmatched cases in the accounting. An always-successful arm, pervasive ambiguity or reversals that do not repeat make the scene uninformative.

If a simple head already reaches the achievable first-pass rate, prefer it. If the same-target baseline closes the gap, credit the supervision. If the revised model's advantage repeats and depends on the grip forecast, advance to replication and check old-tray retention with the branch enabled. A close pilot result establishes neither equivalence nor superiority. **Current status.** Stage 1 finished at the pickup feasibility gate. See the execution update above.
