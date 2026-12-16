# What the upstream world model learned

**The current transition model cannot reliably imagine the next command of the frozen policy.** It uses the proposed action to improve one-step GRASP predictions, but those predictions are still too imprecise for the registered rollout test. The CARRY result is mixed even on the first step. No model was promoted.

[Registered comparison](../../plans/revision-v221b-world.json) · [Original access authority](motion-authority.json) · [Fit receipt](motion-fit.json) · [All measurements](motion-diagnostic.json) · [Reproduction](../../handoff/V2_2_1B.md) · [Verification receipt](verification.json)

## Real sensor records, separate from the live screen

The [eligible archive](motion-packets.json) has 112 older rack-free BC05 pickups, all from the designated A_fit population. This count happens to equal the size of the [Candidate B screen](../revision-v221b-20261215/README.md). The two studies use different records. Neither screen, any placement trial, evaluation result nor simulator grade supplied a learning signal here.

- Fit on six parents with 84 GRASP trajectories and 80 CARRY trajectories, totaling 20,846 and 9,212 target writes respectively. Four trajectories stopped before CARRY. Two other parents supplied the 28 diagnostic pickups. These are held out from this optimizer within a previously used training archive. They cannot establish transfer.
- For each skill, initialize two identical networks and draw identical batches. One receives the current bounded motor target relative to measured joints. The other has those nine inputs zeroed. Both see the prior command, actor state, visual features and public skill goal. The control can infer information about the action from state, so this measures the incremental value of the explicit command.
- Train only the transition network. Alternate recorded and freely decoded windows for 480 updates with horizons of one to three ticks. Use the frozen actor's own GRU and analytic kinematics, censor incompatible continuations and keep the camera clock. The four weight files were frozen before examining held predictions. See [feature extraction](../../training/revision_v221b/world_data.py) and [training and assessment](../../training/revision_v221b/world_train.py).
- Assess every complete nine-tick window. Windows overlap and the sample contains only two held parents. One initialization per skill and no tuning. These results are descriptive.

## Action-conditioned prediction

| Skill | Current target | Arm MAE, mrad | Finger MAE, mm | First command | Through second | Through third, sixth or ninth |
|---|---|---:|---:|---:|---:|---:|
| GRASP | Available | 0.406 | 0.059 | 6,656/6,656 | 1/6,656 | 0 |
| GRASP | Masked | 1.456 | 0.102 | 6,656/6,656 | 0/6,656 | 0 |
| CARRY | Available | 1.139 | 0.026 | 3,094/3,094 | 0/3,094 | 0 |
| CARRY | Masked | 0.742 | 0.054 | 3,094/3,094 | 0/3,094 | 0 |

The first command decodes an observed starting state. Only subsequent commands test the imagined successor. The prefix ends on any disagreement in dispatch, event or camera timing, an earlier excursion, or a target deviation beyond 0.1 mrad for any arm joint or 0.02 mm for either finger. One-step MAE measures the predicted joint reading after the recorded action. It is a different quantity from the command tolerance. Both held parents showed the same direction of error changes. The [prefix plot](command-effect.png) includes all five horizons.

## Failure localization after the result was locked

![Sensor substitution breakdown](replay-breakdown.png)

[Diagnostic code](../../training/revision_v221b/second_step.py) · [Counts by condition](second-step-diagnostic.json)

Replaying with both measured successor joints and measured image features reproduces all 9,750 second commands within tolerance. Directly decoding the stored next policy state produces the same count. Providing only the measured image features leaves the full agreement at 1/6,656 and 0/3,094 for the action-conditioned models. Supplying only measured joints restores 4,666 and 2,282 matches, including every window with a cached image. On camera refreshes the corresponding results are only 221/2,211 and 222/1,034. This isolates errors in both joint prediction and visual refresh. All substitutions use subsequent recorded sensors strictly in diagnosis. No such reading enters the original predictor or a repair.

A useful next comparison is a joint-response model that predicts change relative to a simple tracking baseline using measured velocity, target error and preceding commands. Keep the current masked and unmasked models fixed as controls. Evaluate next-command agreement on new eligible training parents with the same tolerances. Test visual refresh separately. This would address dynamics before relying on it to rank grasps.

## Retrospective revision and repair selection

The [integration exercise](synthetic-integration.json) uses artificial tensors only. It trains an old reader, compares scorer, fixture, width and extension branches, and exports a hand-only reader. The [archive and ranker](../../training/revision_v221b/revision_path.py) verify exact preservation of the four old coordinates when rereading 32 dictionary records and 56 other fit records. The updated predictor compares scene-aware, restricted and shuffled forecasts against a common prior and fixed consequence function. There are 12 rankings over four artificial menus. The scene-aware variant retained the incumbent in all four. An unsupported choice is excluded and an entirely unsupported menu abstains. This establishes executable data flow only.

The [offline comparison adapter](../../training/revision_v221b/panel.py) binds each forecast and goal to the preallocated slot and model before recording an outcome. [Software tests](../../training/revision_v221b/tests/test_panel.py) pass a synthetic discrepancy through six competing snapshots, separate selection and verification panels, and a protected-case veto. The injected alarm and the chosen repair differ deliberately. The adapter requires independently authenticated sensor provenance for any future live study. Its tests use fabricated inputs and have zero task credit. [Additional tests](../../training/revision_v221b/tests/test_revision_path.py) check archive immutability, rejection of later measurements and independence of the direct option head from imagined effects.

No compatible task-level fit, direct-versus-revision performance comparison, learned skill routing, autonomous physical repair or M5 confirmation was performed. These remain open. The old reader exercise and the real motion predictors have separate evidence and no deployment authority.
