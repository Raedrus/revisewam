# Breakaway hold-coverage repair

Stage 1 prepared-hold smoke check failed.
Both intermediate candidates, +4 mm and +8 mm, seated in both guide settings. An eligible intermediate hold had to miss at OI and seat at IO.
This run concerns the right-side 24/35 mm guide settings on known Fixture A in Isaac Sim.

## Archived diagnosis

Replayed all 36 prior branches. For seeds 0 and 1, the four misses when ranking by observed-hold seating probability were all +32 mm choices at IO with free or far pickup. The prepared +32 mm centroid still scored above 0.98 at IO for both seeds. For OI close, the two commands moved the visible tab edge by 59–61 pixels while the corresponding observed codes were 0.047–0.143 apart across seeds and resets. Pool A recorded 180/180 lifts and 180/180 arrivals.

The archive replay used the same single-branch inference shape as the sealed policy. The initial batched CPU replay differed slightly from the sealed probabilities.

[Archived diagnosis and per-branch scores](../diagnosis/DIAGNOSIS.md)

## Prepared smoke trials

8/8 lifted, 8/8 arrived, and 8/8 were readable.

| Prepared hold (mm) | Setting | Lifted | Arrived | Wrist tab top row (px) | Terminal label |
|---:|---|---|---|---:|---|
| -34 | IO | yes | yes | 449 | missed |
| -34 | OI | yes | yes | 449 | missed |
| +4 | IO | yes | yes | 358 | seated |
| +4 | OI | yes | yes | 359 | seated |
| +8 | IO | yes | yes | 352 | seated |
| +8 | OI | yes | yes | 352 | seated |
| +32 | IO | yes | yes | 328 | missed |
| +32 | OI | yes | yes | 329 | missed |

The run stopped at the prespecified smoke gate.

- neither +4 nor +8 mm qualified as the intermediate hold.

The intermediate hold stayed unset. Expanded collection, fitting, adapter distillation and fresh pre-pickup evaluation were gated off.

[Smoke results](smoke.json) · [Blind terminal review receipt](../smoke/scoring/review-receipt.json) · [Smoke manifest seal](../smoke/manifest.sha256.json)

The diagnosis used recorded RGB, encoder data and public commands. Numeric hold estimates and tab-edge measurements were used for diagnosis only.

[Commands](commands.log)
