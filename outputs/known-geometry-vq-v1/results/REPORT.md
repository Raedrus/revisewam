# Known-geometry V/Q repair

Sealed pre-pickup evaluation completed.

The strict reversal had physical support in 4/4 fresh development reset blocks.
On the locked resets, 7/8 had physical support. V/Q repair joint reversals by seed were 7/8 / 7/8 / 7/8, versus 0/8 / 0/8 / 0/8 for the unchanged checkpoints and 0/8 / 0/8 / 0/8 for the original-data-only control.
Sealed pre-pickup first-pass seats by seed were 6/12 / 6/12 / 10/12 for the repair and 5/12 / 5/12 / 5/12 for the original policies. The best executed command seated in 12/12 scenes.

This run tests fresh resets at the same right-side Fixture A geometry in Isaac Sim. The lip is fixed at +32 mm. OI (35/24 mm) favors −12 mm and IO (24/35 mm) favors +12 mm. The v1 study tested new guide magnitudes and stopped at 25/34 mm. The present result is limited to the confirmed 24/35 mm geometry.

The optimizer split contains 96 published Pool B trials and the 64 existing 24/35 mm practice trials. The 48 published Pool B development trials measure retention. The new development and locked reset assignments were precommitted and disjoint from the prior jobs. Fixture geometry is a setup command. The model receives RGB and finger encoder history. Scripted motor control uses the public grasp command, RGB and joint encoders. Terminal RGB was reviewed blind to conditions and commands.

[Split IDs and example hashes](../splits.json) · [Precommit and thresholds](../precommit.json) · [Commands](commands.log)

## Fresh development outcomes

Scheduled 16 placements, attempted 16, arrived 16, and readable 16. Each cell orders −12 mm before +12 mm.

| Reset | OI | IO | Comparable hold pairs | Strict reversal |
|---|---|---|---:|---|
| 21102fae | seated / missed | missed / seated | 2/2 | yes |
| 727a3877 | seated / missed | missed / seated | 2/2 | yes |
| 960fb8b7 | seated / missed | missed / seated | 2/2 | yes |
| d4ede484 | seated / missed | missed / seated | 2/2 | yes |

[Development physical labels and matching](development-physical.json) · [Blind arrival receipt](../development/audit/arrival-review-receipt.json) · [Blind terminal receipt](../development/scoring/review-receipt.json)

## Locked resets outcomes

Scheduled 32 placements, attempted 32, arrived 32, and readable 32. Each cell orders −12 mm before +12 mm.

| Reset | OI | IO | Comparable hold pairs | Strict reversal |
|---|---|---|---:|---|
| 590a09f9 | seated / missed | missed / seated | 2/2 | yes |
| 65cd2949 | seated / missed | seated / seated | 2/2 | no |
| 77ba5c91 | seated / missed | missed / seated | 2/2 | yes |
| 9e573af2 | seated / missed | missed / seated | 2/2 | yes |
| b8d3bebc | seated / missed | missed / seated | 2/2 | yes |
| d9fe7772 | seated / missed | missed / seated | 2/2 | yes |
| f45989cb | seated / missed | missed / seated | 2/2 | yes |
| f63b6b9f | seated / missed | missed / seated | 2/2 | yes |

[Locked physical labels and matching](locked-physical.json) · [Blind arrival receipt](../locked/audit/arrival-review-receipt.json) · [Blind terminal receipt](../locked/scoring/review-receipt.json)

## Observed-hold scores

Joint reversals require a strict physical reversal and correct paired model margins for both wrist sources.

| Arm | Seed | Selected step | Dev joint / 4 | Locked model / 8 | Locked joint / 8 | Locked joint / eligible | Locked branch AUROC | Original Pool B Brier before → selected | Original Pool B AUROC before → selected |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 0 | 0 | 0/4 | 0/8 | 0/8 | 0/7 | 0.596 | 0.047 → 0.047 | 0.992 → 0.992 |
| Original | 1 | 0 | 0/4 | 0/8 | 0/8 | 0/7 | 0.596 | 0.076 → 0.076 | 0.967 → 0.967 |
| Original | 2 | 0 | 0/4 | 0/8 | 0/8 | 0/7 | 0.306 | 0.015 → 0.015 | 1.000 → 1.000 |
| V/Q repair | 0 | 250 | 4/4 | 8/8 | 7/8 | 7/7 | 1.000 | 0.047 → 0.023 | 0.992 → 0.998 |
| V/Q repair | 1 | 300 | 4/4 | 8/8 | 7/8 | 7/7 | 1.000 | 0.076 → 0.049 | 0.967 → 0.986 |
| V/Q repair | 2 | 250 | 4/4 | 8/8 | 7/8 | 7/7 | 0.992 | 0.015 → 0.002 | 1.000 → 1.000 |
| Original data only | 0 | 100 | 0/4 | 0/8 | 0/8 | 0/7 | 0.651 | 0.047 → 0.024 | 0.992 → 1.000 |
| Original data only | 1 | 250 | 0/4 | 0/8 | 0/8 | 0/7 | 0.506 | 0.076 → 0.026 | 0.967 → 0.996 |
| Original data only | 2 | 0 | 0/4 | 0/8 | 0/8 | 0/7 | 0.306 | 0.015 → 0.015 | 1.000 → 1.000 |
| Nest only | 0 | 50 | 0/4 | 0/8 | 0/8 | 0/7 | 0.416 | 0.232 → 0.207 | 0.668 → 0.670 |
| Nest only | 1 | 300 | 0/4 | 0/8 | 0/8 | 0/7 | 0.443 | 0.220 → 0.211 | 0.645 → 0.650 |
| Nest only | 2 | 250 | 0/4 | 0/8 | 0/8 | 0/7 | 0.471 | 0.263 → 0.209 | 0.656 → 0.654 |

The nest-only arm's baseline applies the zero-code intervention before any training. It tied exactly under the common-nest reversal metric at every validation checkpoint.

[Development margins and branch scores](development-scores.json)

Paired locked joint-reversal gains for the V/Q repair by seed are **7 / 7 / 7** versus the unchanged checkpoints and **7 / 7 / 7** versus the original-data-only control.

[Locked margins, metrics, and paired gains](locked-scores.json) · [Prediction seal issued before terminal review](../locked-predictions.sha256.json)

Only V/Q updated. Tensor hashes for E, both F transitions (and the rest of the base model), R, and G matched before and after each warm start.

[Selection and weight hashes](../models/selection.json)

## Sealed pre-pickup test

Best executed branch seated in 12/12 scenes. 0/12 had no confirmed successful branch.

| Seed | Original seats | Repair seats | Paired gains | Paired losses | Misses rescued by arrival code | Both codes missed | Repair +32 mm selections (missed) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 5/12 | 6/12 | 2 | 1 | 2 | 4 | 6 (4) |
| 1 | 5/12 | 6/12 | 2 | 1 | 2 | 4 | 6 (4) |
| 2 | 5/12 | 10/12 | 5 | 0 | 0 | 2 | 2 (0) |

The arrival substitution was available in every missed scene.
Cases where both codes select a miss leave the downstream transfer from prepared holds to breakaway arrivals unresolved.

| Constant command (mm) | Seated | Missed | Unknown |
|---:|---:|---:|---:|
| -12 | 5 | 7 | 0 |
| 12 | 8 | 4 | 0 |
| 32 | 2 | 10 | 0 |

Executed 36 branches. 36 lifted, 36 arrived, and 36 had readable terminal labels. The +32 mm command was the only confirmed successful branch in 0 scenes. All policies used the same archived start per scene. The largest observed RGB-estimated tab-centre change on replay was 0.867 mm.

Forecast attribution compares the same three candidate commands, the same nest code and the same sealed lift and arrival weight per command. A loss is attributed to forecasting only when the arrival code restores a seated choice over the missed forecast choice. Rankings requiring an unavailable observed code are omitted from that diagnostic.

The first panel-staging command resolved the legacy review module from the wrong import path. I reran panel staging with the production reviewer using the existing branch receipts and choice seals.

[Per-scene commands, seats, and both diagnostic rankings](prepickup.json) · [Sealed choices](../prepickup/decisions.sha256.json) · [Blind terminal review receipt](../prepickup/scoring/review-receipt.json)
