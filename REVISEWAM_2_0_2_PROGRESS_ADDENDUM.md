# ReviseWAM 2.0.2 · Choosing a skill from perceived progress

14 December 2026 · Implementation addendum to the [2.0.1 specification](REVISEWAM_2_0_ARCHITECTURE_DESIGN.md) · [Source audit and shadow experiment](reports/revision-v2-diagnosis-20261214/README.md)

**New requirement.** At a decision point the world action model must choose which learned motor policy to invoke from the observed task state, the goal and predicted consequences. Recognizing the stage, forecasting the effect of each available skill, choosing an action and executing it are separate capabilities. Success requires all four. The library is initially supplied. Discovering new skills or their boundaries from unsegmented behavior remains a separate research question.

The parent design is bound to the existing release by SHA-256. This addendum governs the next implementation of skill selection. It leaves the parent executable, results and M1–M5 evidence unchanged. The [current executor](training/revision_v2/executor.py#L48) and [ordered actor worker](training/revision_v2/policy.py#L68) remain the fixed-sequence controls. **No live progress-based controller has qualified.**

## 1. Decision and control contract

| Question | Inputs and authority | Output |
|---|---|---|
| What is observable now? | Current synchronized camera packet, past measured joints and finger gaps, last applied command, calibrated robot geometry, public task goal and earlier causal observations | Belief about possession, transport progress, alignment, release, withdrawal, validity and uncertainty |
| Which skills are feasible? | An identical observation representation for all candidates. Evaluate learned entry support and predict failure under each candidate. | Skill-specific support, including a reason when evidence is missing |
| What will happen if I choose one? | Candidate-conditioned dynamics using the actual frozen actor and measured action limits. Simulated successors use predicted evidence. | Distribution over successor observation features, holding and clearance events, duration, failure and uncertainty |
| Which should run? | Compare predicted future value for supported candidates, including the cost of stopping. | GRASP with a feasible intent, CARRY, PLACE, terminal stop or abstention. Continuing an already active actor preserves its memory. |
| How does it execute? | The selected actor receives its own live sensor packet and public goal. It can finish or abort. | Bounded arm and finger proposals. A stop or abstention never produces a fallback motor command. |

At episode entry, including an already-held or already-arrived start, query the selector before choosing a motor network. During a skill, monitor progress with each new observation. A learned finish requests reconsideration, without assigning the next skill. A confirmed terminal failure, invalid handoff, exhausted attempt, unsafe command or missing safety evidence can veto motion. Such a veto cannot name the replacement skill. On a permitted handoff, reset the newly selected actor's memory. Keep the shared causal task belief. On an unchanged active skill, retain its recurrent memory. A repeated finish with no progress must terminate within the registered budget.

The input excludes the true stage, loop index, teacher decision, camera selection keyed by a hidden stage, reset metadata, condition name, elapsed position in a demonstration, scene geometry, future pixels, settled grades, simulator poses and contacts. The planner may know which action it just issued. The primary intervention must break the correlation between that action and the state it achieved. A failed pickup does not imply that CARRY is appropriate. A sensor fault does not imply that the object was dropped.

A live selector may begin at a supported CARRY or PLACE entry without GRASP. The first-attempt protocol still forbids regrasp, a new pickup after a failed attempt, or another PLACE after release. Keep these limits identical for competitors. The task stops after the first completed placement attempt. Hold the last accepted command for the registered settlement interval. Neither terminal stop nor withdrawal certifies a seat.

## 2. Training and planning

Use designated expert and permitted correction trajectories to bootstrap a shared progress encoder and entry distributions. Skill identities in those trajectories are supervision only. Predict what was observed after the selected option from the causal entry packet, the skill, and applicable parameters. Include uncompleted trajectories and censored feedback. Include on-policy transitions from specifically assigned training draws before using the predictor for deployment. Demonstrator effects can differ materially from learned-policy effects.

Estimate a finite-horizon value over candidate skill effects. Include terminal success exactly once, assign zero continuation after a terminal failure, and preserve an explicit unknown mask for missing feedback. Compare supported alternatives by expected task return less declared costs for uncertainty and extra motion. Learn a direct sensor-to-skill comparison policy from the same slots. Keep handoff supervision separate from the task objective. High imitation accuracy alone cannot show that the model used its predicted successors.

Within each camera interval, forecast the robot measurements and use the actor's own recurrent update to predict its next decision. Cross an exposure boundary only with predicted visual evidence or a new live observation. Never insert an observed downstream wrist packet into a pre-contact prediction. Protect the original four-coordinate reader and retrospective Pool A relabeling experiment. Do not pass Pool B fixture IDs, calibration outcomes or gradients into the clean Pool A forecast comparison.

Keep the selector fixed for a world-model-only repair experiment. If routing itself fails, add selector repair as an explicitly costed competitor to retention, forecast, fixture/scorer, representation and motor repairs. Compare from the same snapshot on fresh draws. Use sealed sensor feedback to choose a repair. Independently scored physical grades stay outside the loop.

## 3. What the offline implementation does today

The [shadow model](training/revision_v2_progress/model.py) takes four fixed RGB crops and five measured joint vectors, with no stage or past action. It uses a three-neighbor empirical distribution of next sensor observations per option, separate support radii and a three-decision backup. Its terminal proxy rewards an open, withdrawn gripper. The [adapter](training/revision_v2_progress/controller.py) initializes the selected frozen actor only after the decision and produces its first proposed action chunk. It has no actuator connection. The pickup intent is supplied separately. The prototype has a single station and no intent-conditioned endpoint model, active-skill interruption logic or learned task-success value.

On the [declared development split](plans/revision-v2-progress-shadow.json), no queried entry supported two competing skills. The prototype abstained on 30 of 112 boundary queries and every transfer query. A direct nearest-entry policy reproduced all 112 demonstration boundaries but advanced on every rejected transfer handoff. These results rule out promoting either variant. They also show why positive demonstration sequences cannot establish recovery, uncertainty handling or a planning advantage.

## 4. What must be demonstrated next

1. **Fix the evidence first.** Apply one feedback definition at validation, qualification, training and evaluation. Require stable, bounded motor execution, a tested visual reviewer for the intended conditions and a valid sensor handoff. Preserve failures and unknowns. Never turn an abstention into a seat.
2. **Decouple task state from ordering.** In development, include ordinary starts, already-held starts at different heights, valid arrivals, incomplete motion, withdrawn hands, failed pickups and ambiguous images. Include pairs with the same preceding skill and different observed progress, and the same progress reached via different histories. Randomize observation order for offline queries. In the simulator, vary starting progress independently of elapsed time and reset the applicable recurrent context.
3. **Make effects identifiable.** Collect matched, permissible alternatives from states where more than one action is admissible. Include safe continuation, handoff or stopping where appropriate. Do not force a mechanically invalid trial to create a contrast. Record what changed after a deliberately interrupted skill. If every entry allows only one alternative, report recognition and abstention only.
4. **Test both decision and consequence.** Compare fixed sequence, nearest-entry, direct learned progress policy, action-conditioned planning, shuffled successors and command-blind dynamics. Give all methods the same motor actors, observations, goals, safety vetoes and action budget. Measure early advances, wrong calls, unnecessary stops, support coverage, released misses, first-attempt seats and losses on old draws. Count abstentions in the task denominator. Use independent parent resets for uncertainty.
5. **Require live evidence.** Log every candidate and pre-dispatch choice, actual network called, reset of its memory, proposed and issued targets, outcome and next observation. Compare a single routed execution against the fixed schedule. A precomputed menu, an offline prefix match and a visual stage label cannot substitute for this experiment.

This extends the policy and transition requirements in M2–M3. M4 attribution and M5 autonomous revision still require independently verified improvements under the parent design. The diagnostic prototype advances none of those gates by itself.

