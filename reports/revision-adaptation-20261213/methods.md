# What changed in Phase 3B

[Decision and results](README.md) · [Blueprint](../../plans/revision-forecast-adaptation.md) · [Implementation and replay](../../training/revision_adaptation/README.md) · [Registration](../../outputs/revision-adaptation-20261213-v1/protocol.json)

A human nominated a particular repair. Can practice improve the grip forecast enough to change which pickup the robot chooses? Only new G readouts are fitted. The original v3 grip predictor is still directly callable. The prepared rack, the public commands and the decision to investigate forecasting are all human choices. The procedure tests a potential intervention for RQ3.

## What each process knows

| Process | Evidence available to the computation | Cutoff |
|---|---|---|
| Setup and verification | Assigned jitter, guide configuration, supports and public motor settings | Used to construct scenes or audit fidelity. No condition label passes into a ranking. |
| Historical replay | 72 right-station Pool A TRAIN pickups from the pinned 144, with individual starts | 24 records per command. No development records, qualification outcomes or left station. |
| New practice | Six rack-free resets with a 16 mm stop and two level pads, each with nine independent GRASP and CARRY runs | 54/54 arrivals. No PLACE, seat target, step-90 trace or terminal measurement. |
| Forecast fitting | Workspace and wrist start crops, nine joints, public command and destination, frozen predicted latents, detached reader outputs | The frozen reader sees arrival wrist RGB and the last four finger readings, including their sums. Average the three new reader codes per draw and command. |
| Evaluation ranking | Initial workspace and wrist RGB, measured joints, calibrated kinematics, public alternatives and locked weights or banks | Infer the station from the images. Compute the nest crop from the initial view. No future hand, actual transport, practice ID, lookup by condition or simulator pose. |
| Execution | Sealed starting RGB for localization, live measured joints and lift wrist correction | Each alternative runs independently. All seeds and methods share outcomes. No executed result changes a later ranking. |
| Diagnosis and grade | Arrival wrist and fingers for substitution, settled simulator state for the 45-tick checker | The observed-hand ranking is retrospective. The best executed command is a hindsight reference. Neither is a deployable policy. |

All 12 arms chose before the first evaluation motion. Transfer is to new draws of two familiar guide layouts at one right station. IO has 24/35 mm guides and OI reverses the order. Both use the same 142 mm body. Each draw includes both free approaches, IO close at 0.8 mm, IO and OI at 16 mm, and IO at 4 mm. The last three have level support pads. Trial order rotates so all commands occur once in each position. A draw is the unit of variation. Eight draws produce 48 starts and 144 three-command menus. The 432 executions and three model seeds do not yield 1,296 independent trials.

## What G learns

The frozen reader translates a past pickup into a four-value grip code. The target is that code minus what v3 forecast at the start. This is offline self-supervision from robot sensors. No seating outcome enters this update. The inherited reader and placement model retain their original training history. Practice added no new grasp coordinate. The change is an additive forecast in the existing code space.

The primary uses frozen DINOv2 ViT-S/14. It pools a 16 × 16 patch grid into 4 × 4 tiles per view, normalizes each view and concatenates them at unit combined norm. The CoordConv comparison uses the original 48- and 32-value features with the same normalization. Each ridge map has a regularized constant and four outputs. Fit each command and seed separately by float64 Cholesky. Apply the residual at the original code precision. No output rescaling, penalty sweep, chosen checkpoint or online learning.

| Alternative | Rows per command | Weight sum | Input incl. constant | Coefficients per seed | Effective degrees per command |
|---|---:|---:|---:|---:|---:|
| DINOv2 + replay, primary | 30 | 12 | 12,289 | 147,468 | 4.033–4.116 |
| DINOv2, archive only | 24 | 6 | 12,289 | 147,468 | 3.005–3.096 |
| DINOv2, practice only | 6 | 6 | 12,289 | 147,468 | 1.428 |
| CoordConv + replay | 30 | 12 | 81 | 972 | 2.670–3.720 |
| Constant correction | 30 | 12 | 1 | 12 | 0.992 |

Each archive row weighs 0.25 and each practice mean weighs 1. The ridge penalty is 0.1 on the weighted sum. Relative to a weighted mean this is 0.00833 for both sources and 0.01667 for one source. A comparison that removes a source also changes effective regularization. Parameter counts and effective degrees of freedom differ substantially. The ranges above cover the nine seed-command maps per alternative. See the [fit records](../../outputs/revision-adaptation-20261213-v1/fit/fits.json) and [independent lock](../../outputs/revision-adaptation-20261213-v1/fit/readback.json).

The three retrieval controls share the same DINOv2 representation. Separate keys by public command and compatible goal. Search by squared distance and average the three nearest values, splitting ties at the boundary. Archive retrieval uses 24 observed grips. Matched retrieval uses 30 observed grips. Reuse-forecast uses the same 30 keys with old forecast values. Each new key is assigned the historical forecast associated with its closest historical observed code before evaluation. The robot never looks up another command, a simulator label or a donor's nest. Every scored arm uses the current query's predicted transport times a single sigmoid of the frozen placement logit. Fixed offsets have no probability outputs.

## Audit trail

The [precommit](../../outputs/revision-adaptation-20261213-v1/precommit.json) binds schedules, the blueprint and [decision rules](../../training/revision_adaptation/gates.py). The [reporting supplement](../../outputs/revision-adaptation-20261213-v1/reporting-sources.json) binds the reducers and JSON compatibility wrapper separately before the first evaluation motion. The [split audit](roles-audit.json) records capture and motion times, draw and packet digests. The [firewall replay](firewall.json) checks model behavior in renamed, stripped and poisoned copies. This verifies the exercised paths. It cannot certify future modules.

The initial [logger error](prelaunch.log) preceded the first simulator capture. Creating the empty practice directory fixed it. The direct [grader comparison](tuple-comparison.log) encountered donor tuples versus JSON lists before grade access. The [wire replay](wire-replay.json) converts that representation alone and checks every byte of the complete sealed record before calling the same terminal verifier. No issued choice, threshold, model or collected trial is revised. The [preflight](preflight.txt) and [expanded regression checks](regression.txt) record separate test populations.
