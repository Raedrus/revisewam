# K=0 experiment and interpretation

This development experiment uses one selected motor bundle, a four-coordinate grip reader and the original three pickup goals for the final selection comparison. The [hash-bound schedule inputs](../../plans/revision-v2-archive.json) fix the population, model seeds, budgets and baseline classes. [Architecture Section 8.4](../../REVISEWAM_2_0_ARCHITECTURE_DESIGN.md#pilot) and the [branch decision](probe-exit.json) bound the scope.

## Data flow

| Input | Permitted evidence | Target |
|---|---|---|
| A | Frozen actor rollout on a rack-free table, assigned contact goal, public destination, measured joints, pickup RGB and wrist RGB | GRASP and CARRY step effects, transport handoffs, and, after installing the reader, lift and arrival grip codes |
| Old B | Independently prepared free holds, measured arrival evidence, rectified nest view, actual PLACE actions, measured opening, withdrawal and blind settled view | Four-coordinate reader R, fixture encoding V, PLACE effects and joint placement probability |
| Intervention | Matched sensor starts, an unchanged learned actor, one bounded change on the second command of one skill | External check of command effects against a model trained without the current command and a persistence model |
| Selection | Fresh free-pickup IO and OI draws. Shared initial sensor evidence within a menu. Separate executions of the three goals. | Actual first choice of each algorithm, all alternative outcomes, first-command replay, gains, losses, calibration and costs |
| Terminal audit | Simulator terminal state after exposure has been sealed | Independent physical verdict. The learning program has no grade input. |

The A cache has no placement labels, correction suggestions, nest crop or current evaluation evidence. The B cache contains no pre-contact goal, pickup view or upstream actor trace. Simulator setup remains in scheduling. Only the fixed reader function crosses from B into the primary A target builder. Privileged grades cannot alter a checkpoint, a gate or an action. The [separate scope check](../../training/revision_v2/domains.py) rejects any supported placement attempt.

## Estimators

Each skill uses a feedback-trained motor network. A one-step model consumes its 64-dimensional state, measured joints, previous targets, image age, current issued target and legal goal. Its predictions cover the next actor state, joint motion, fingertip location, gap and event. A step crossing a skill boundary retains a measured physical successor but loses the within-skill embedding target. A next skill receives a fresh recurrent state. Training uses a fixed schedule of one-step fitting, three-step replay of recorded actions and finally re-decoding with the frozen actor. An observed future state is a target only through the last matched command. The two tolerances are 0.0001 rad and 0.00002 m. All action-blind control fits receive the observed prefix and history while the current action input is zeroed.

Before contact, the planner imagines **three ticks per skill**, about 0.1 seconds of explicit local simulation at each stage. Longer effects come from learned endpoint networks. The transport model predicts the CARRY entry state and eventual arrival. The grip predictor forecasts lift code and change during carry. The placement scorer initializes a predicted PLACE state and evaluates its prefix. Joint placement probability is the product of opening probability and successful completion conditional on opening. Transport multiplies this nonnegative product. The fixed controller never consumes a simulated future state at execution. The forecast is a point prediction. There is no full-duration visual imagination, risk-sensitive search or online reinforcement-learning claim.

Continuous targets use training-only scales. Separate masks apply to each component. A single-class event head always returns the smoothed constant `(positives + 1)/(known + 2)`. A sensor fault is not interpreted as a labeled negative for arrival prediction. A blocked handoff remains unsuccessful end to end. Consequently, high conditional scores can coexist with many unusable trials. Report the count of unknowns and bounds on their effect separately.

### Retrospective targets and context

The four-coordinate reader learns from old B's legal outcome labels. Its spatial, finger and DINOv2 features are computed on the hand observation. Joint and wrist reconstruction losses use a detached reader and fixture path. The reader is then frozen and applied to the original A records. To screen the lift-to-arrival domain difference, the fit-only prior draws define a standardized, independent-draw nearest-arrival distance distribution. The 95th percentile sets a compatibility radius. An unsupported lift loses only its lift and change losses. The model retains every eligible arrival target. Wider versions reuse the original four-coordinate eligibility test.

The prior uses A fit draws 0–7 for the grip prediction loss. The upstream transition model can use all A fit trajectories for its own prescribed physical and observation targets. The residual bank uses A fit draws 8–9 and the frozen grip prior. Draws 10–11 train the correction head using only earlier, separate sessions. All three stages are distinct from A validation. Empty support uses the prior exactly. The bank stores a separately masked residual for lift and change. The primary grip model combines predictions with context learned from those residuals. Direct grip, direct scorer, per-command average, raw retrieval, empty context and endpoint-only variants test how much complexity helps.

### What each comparison can establish

1. A lower held-out step error than persistence measures prediction. A command-blind comparator and the matched intervention are needed for evidence of action dependence.
2. A lower measured-hand placement error establishes a useful downstream signal. It does not establish pre-contact forecast value.
3. Improved first choices require measured gains under identical actuator authority. Report lost old successes and the number of no-winner menus. A tie with direct baselines limits the case for imagination.
4. This study has no qualified supported-placement labels or new B training split. It cannot establish new target discovery, the value of expanding R or autonomous repair.

## Statistical units

The eight intended selection draws each cross both layouts. Training seeds are repeated fits on the same data. Methods average seed probabilities before choosing once. Aggregate paired effects first within draw. Display the 2.5th and 97.5th percentiles of 10,000 whole-draw bootstrap resamples with seed 2145904 as descriptive uncertainty. Report unmatched starts separately. These are development estimates. No population-level significance or conference confirmation is inferred.

## Operational boundaries

Clock and GPU limits constrain all collectors and fit processes. A start recorded before any possible motion is never repeated after interruption. Full-resolution native streams are retained on A, B and policy qualification. Other branches store exact intermediate model crops plus native boundary exposures. Two incomplete attempts retain only their available prefixes. The training archive can support future readers at the recorded checkpoints. The versioned deployment package for the motor policies is [available here](sensor-policies.zip). DINOv2 weights and runtime dependencies are external and pinned.

