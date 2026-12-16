# ReviseWAM 2.2.6 · Learning a response to the grip and the rack

16 December 2026 · [Inspect every prediction](inspect.html) · [Camera and dependence audit](../revision-v226-camera-20261216/README.md) · [Development registration](../../plans/revision-v226-release-diagnostic.json) · [Model](../../training/revision_v226_release/model.py)

**A small interaction model learned a useful relationship on the historical training inventory.** Its joint release Brier score improved from 0.12169 with additive hand and rack features to 0.09713 with their interaction. All four held-out reset groups improved. A neural version reached 0.09583 overall and lost to the additive model on group four. A pair of hindsight grasp orders, one per rack layout, could still explain every ranking comparison. These records cannot establish scene-specific grasp reasoning, useful dynamics or autonomous revision.

## Experimental boundary

This is the separate I-05 release diagnostic allowed by the historical old-B fit role. Its design followed the I-03 stationary sensor study and the exploratory I-04 dependence audit. The historical inventory had already been examined. Four-fold development predictions give evidence about this mechanism on that inventory. They carry no independent evaluation credit.

- The [source receipt](source.json) contains all 56 archived Candidate B training assignments on the earlier fixture with a center stop. It covers four parents, two rack layouts and seven commands. The [reconstruction](../../training/revision_v226_release/evidence.py) reproduced all 280 sensor tensors bit for bit from the arrival wrist image, finger observations, initial station image and pinned DINOv2 backbone. It also reproduced all 56 event pairs from the command and joint records. Opening was observed in 18 cases. Of these, 16 had sustained opening and clear withdrawal. The remaining 38 never opened and supplied no conditional withdrawal target.
- The [fit record](fit-scope.json) and four per-fold commitments bind the sealed sources and code. Each fresh process trained on 42 records from three parents. All preprocessing statistics and learned parameters came from those training inputs. The host locked the weights' fingerprint before sending the other 14 sensor packets without targets. No prior task weights, other data roles, simulator labels, step-90 signal, reviewer feedback, setup metadata, commands or sibling observations entered the predictors. The fixed-size input wire and inference restrictions are in [worker.py](../../training/revision_v226_release/worker.py).
- The archive's two coordinates of supervision are opening and withdrawal given opening. Their product is the joint forecast. All measurements of seating remain outside this study. No parameters were installed, and the new readers are incompatible with the existing forecast basis without a separate dictionary and forecaster rebuild. The deployed GRASP, CARRY, PLACE, reviewer, original weights and thresholds remain frozen.

## Mechanism

Center each modality using the training set, give each modality equal total RMS weight, then learn four principal directions on each side. The hand combines wrist RGB, a finger trace and wrist patches. The station combines rectified RGB and spatial patches. Only fixed projections and means survive into prediction. The reader has no image bank or lookup by command.

For each eligible release event, the bilinear model computes a logit b + aᵀh + dᵀv + hᵀWv. The interaction lets the same change in grip have a different consequence at different observed stations. The additive control omits W. The two single-input controls and constant baseline remove additional terms. The neural model learns a four-coordinate tanh residual on each side before computing the same interactions. The neural ensemble averages per-member joint probabilities. The conditional forecast divides their mean joint by the mean opening probability.

## Factual predictions

Each row uses the same held-out parent assignments. Lower Brier and log loss are better. Pair credit counts an observed clear withdrawal ranked above a miss on the same parent and rack, with half credit for ties. The 76 pairs reuse 56 observations across four parents. [All scores and losses](metrics.json) · [Signed forecasts](predictions.json)

| Model | Opening Brier | Withdrawal Brier given opening | Joint Brier | Joint log loss | Pair credit / 76 |
|---|---:|---:|---:|---:|---:|
| Constant | 0.21910 | 0.10851 | 0.20607 | 0.6031 | 38 |
| Hand | 0.13947 | 0.10524 | 0.15353 | 0.4445 | 63 |
| Station | 0.18025 | 0.10705 | 0.18466 | 0.5448 | 52 |
| Additive | 0.10308 | 0.09545 | 0.12169 | 0.3698 | 70 |
| Bilinear | 0.07680 | 0.09065 | 0.09713 | 0.3116 | 72 |
| Neural ensemble | 0.08267 | 0.04332 | 0.09583 | 0.3298 | 72 |

| Joint Brier by reset group | Group 1 | Group 2 | Group 3 | Group 4 |
|---|---:|---:|---:|---:|
| Additive | 0.1127 | 0.1273 | 0.1016 | 0.1451 |
| Bilinear | 0.0841 | 0.0969 | 0.0914 | 0.1162 |
| Neural ensemble | 0.0512 | 0.0725 | 0.0940 | 0.1656 |

All three neural seeds are reported. Their joint Brier scores were 0.09640, 0.10568 and 0.09088. The small withdrawal sample has only two failures on two separate parents. Holding out both would leave one prospective two-parent training split without a negative withdrawal example. The present data cannot support that complete test.

## Shortcut checks and decision

In the predeclared substitutions, changing the hand increased bilinear Brier against the original events from 0.09713 to 0.26079. Changing the capture of the same nominal rack increased it to 0.12047. The corresponding neural values were 0.09583, 0.33086 and 0.13886. Both disconnected controls were exactly invariant to the unused input. These are perturbations of factual predictions. No label was generated for an unexecuted pairing.

In a [post-hoc audit](../../plans/revision-v226-release-controls.json), every measured hand within one group and layout received the same station exposure. Averaging over every choice of that exposure retained 94.9% pair credit for both interactions. Holding the hand constant instead gave 70.3% bilinear and 51.9% neural. The station-only model achieved 68.4% on factual pairs and 50% with a common image. Residual station-image sensitivity deserves a prospective control.

[Exhaustive host-side checks](shortcuts.json) covered all 5,040 grasp orders. One order shared across layouts could explain at most 62 of 76 paired outcomes. Two layout-specific orders could explain 76. Twelve of the fourteen command–layout groups had the same event on every parent, with eight discordances among 84 same-command, same-layout comparisons. A retrospective binary table would make at least four errors on 56 assignments. Those ceilings use the outcomes for diagnosis only. No order or table was sent to a predictor.

**Disposition.** Keep both interaction models as development evidence. No promotion, replacement, new scoring authority or revision was earned. The next discriminating experiment needs repeated identical commands at the same rack with observable variation in the hold, enough failed withdrawals, common-image controls and disjoint parents. Before any seating-dependent motion, the [master gates](../../REVISEWAM_2_2_6_IMPLEMENTATION_PLAN.md#experiments) still require independent anonymous RGB references and frozen-skill qualification on both original families. No new placement, M3 behavioral comparison, RQ1 archive revision, M4 competition or Phase E confirmation occurred here.

## Verification

Run from the repository root. The first command checks the signed report inventory, predecessor and group boundaries. The second replays all frozen camera and factorial predictions, reconstructs sensor packets, refits only the four committed development folds and checks each fingerprint, metric and inspection view. It requires the lab Python environment, the local DINOv2 weights, historical training archives and the ignored raw directory outputs/revision-v226-camera-20261216. Neither command launches Isaac Sim. The full replay changes no record.

```sh
python -B handoff/check_v226_camera.py
python -B handoff/check_v226_camera.py --full
```

The combined regression suite passed 238 tests. The camera allocation and evidence are signed under the existing registry key. The same host controls that key and the time records, so they establish internal consistency and replayability. Independent attestation is still outstanding.
