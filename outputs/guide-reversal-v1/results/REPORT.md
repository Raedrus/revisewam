# Fixture A guide reversal

In Isaac Sim, the right rack crossed the two prepared holds (−12 and +12 mm) with independent guide positions at fixed lip centers. Seating was scored from shuffled workspace and far-end RGB after withdrawal and 45 settle ticks. Codex reviewed the anonymous arrival panels before the anonymous seating panels.

The development gate stopped the experiment before fitting. The prescribed physical reversal recurred in 0 of 4 development resets, below the 3-of-4 threshold.

## Observation and control boundary

Guide and lip coordinates and reset jitter set up the simulator. The issued hold offset is the GRASP command. CARRY and PLACE use the RGB-derived nest and lift hold estimate, with measured joint and finger feedback. The seating model receives the 128 × 128 empty nest crop, hand-focused wrist RGB and four measured finger ticks. The crop uses a fixed public task goal. Terminal RGB supplies labels and records the physical outcome.

The frozen GRASP, CARRY and PLACE routines are scripted and sensor-based. Learning the grasp and placement actions remains follow-up work.

## Capture qualification

The smoke check passed with 8/8 independent-end movement checks across two fresh adapter processes. The capture used 6 startup physics ticks, 30 startup renders and 8 reset renders.

The commanded end moved 8.57–9.23 pixels in the 128 × 128 input. Maximum repeat-capture landmark variation was 0.10 pixels. The largest symmetric reference RGB error was 0.265 gray levels per channel.

The first symmetric comparison used unequal render histories. The final smoke run matched the startup and reset sequence for the old and new adapters. The initial capture and the independent review-script fault are preserved.

[Smoke verification](../qualification/smoke/verification.json) · [Initial smoke evidence](../qualification-first-smoke/smoke/verification.json) · [Review-script fault attempt](../qualification-smoke-review-fault/qualification/smoke/logs)

## Qualification

2 independent reset blocks. Scheduled 32, attempted 32, arrived 32, and readable 32. Transport failures 0. Placement misses after arrival 20.

Each cell gives the ordered (−12 mm, +12 mm) outcomes.

| Reset | Lip (mm) | Guide magnitudes (I/O mm) | OO | IO | OI | II |
|---|---:|---|---|---|---|---|
| 1785d8eb | +24 | 24/35 | seated / missed | missed / missed | seated / missed | missed / missed |
| 1785d8eb | +32 | 24/35 | seated / seated | missed / seated | seated / missed | missed / missed |
| d5f3e93e | +24 | 24/35 | seated / missed | missed / missed | seated / missed | missed / missed |
| d5f3e93e | +32 | 24/35 | seated / seated | missed / seated | seated / missed | missed / missed |

Comparable arrival pairs 40/40. The landmark detector resolved both ends and lip in 30/32 model crops.

The landmark detector flagged two crops. Visual review resolved both guide ends and the lip in each crop. The detector counts above are preserved.
[Flagged model crops](qualification-visibility-review.png)

At +32 mm, the best same-direction comparison had 2/2 reversals.
At +24 mm, the best same-direction comparison had 0/2 reversals.
Selected two-end redistribution at +32 mm. The negative hold won at OI and the positive hold won at IO.

[Full trial and comparison table](qualification.json) · [Manifest hashes](../qualification/manifest.sha256.json) · [Arrival review](../qualification/audit/arrival-review-receipt.json) · [Terminal review](../qualification/scoring/review-receipt.json)

## Independent confirmation

4 independent reset blocks. Scheduled 16, attempted 16, arrived 16, and readable 16. Transport failures 0. Placement misses after arrival 7.

Each cell gives the ordered (−12 mm, +12 mm) outcomes.

| Reset | Lip (mm) | Guide magnitudes (I/O mm) | OO | IO | OI | II |
|---|---:|---|---|---|---|---|
| 640c546a | +32 | 24/35 | — | missed / seated | seated / missed | — |
| 6906c4bd | +32 | 24/35 | — | seated / seated | seated / missed | — |
| 6b9e2859 | +32 | 24/35 | — | missed / seated | seated / missed | — |
| daa378f6 | +32 | 24/35 | — | missed / seated | seated / missed | — |

Comparable arrival pairs 8/8. The landmark detector resolved both ends and lip in 16/16 model crops.
Prescribed physical reversals 3/4.

[Full trial and comparison table](confirmation.json) · [Manifest hashes](../confirmation/manifest.sha256.json) · [Arrival review](../confirmation/audit/arrival-review-receipt.json) · [Terminal review](../confirmation/scoring/review-receipt.json)

## Practice training split

8 independent reset blocks. Scheduled 128, attempted 128, arrived 128, and readable 128. Transport failures 0. Placement misses after arrival 48.

Each cell gives the ordered (−12 mm, +12 mm) outcomes.

| Reset | Lip (mm) | Guide magnitudes (I/O mm) | OO | IO | OI | II |
|---|---:|---|---|---|---|---|
| 00150aa3 | +32 | 24/35 | seated / seated | missed / seated | seated / missed | missed / missed |
| 00150aa3 | +32 | 26/33 | seated / seated | seated / seated | seated / missed | seated / missed |
| 1524ed13 | +32 | 24/35 | seated / seated | missed / seated | seated / missed | missed / missed |
| 1524ed13 | +32 | 26/33 | seated / seated | seated / seated | seated / missed | seated / missed |
| 4cb1dbce | +32 | 24/35 | seated / seated | missed / seated | seated / missed | missed / missed |
| 4cb1dbce | +32 | 26/33 | seated / seated | seated / seated | seated / missed | seated / missed |
| 52d2d3a3 | +32 | 24/35 | seated / seated | missed / seated | seated / missed | missed / missed |
| 52d2d3a3 | +32 | 26/33 | seated / seated | seated / seated | seated / missed | seated / missed |
| 533c9dd8 | +32 | 24/35 | seated / seated | missed / seated | seated / missed | missed / missed |
| 533c9dd8 | +32 | 26/33 | seated / seated | seated / seated | seated / missed | seated / missed |
| 552cea8c | +32 | 24/35 | seated / seated | missed / seated | seated / missed | missed / missed |
| 552cea8c | +32 | 26/33 | seated / seated | seated / seated | seated / missed | seated / missed |
| 6b4d4b30 | +32 | 24/35 | seated / seated | missed / seated | seated / missed | missed / missed |
| 6b4d4b30 | +32 | 26/33 | seated / seated | seated / seated | seated / missed | seated / missed |
| ff03003c | +32 | 24/35 | seated / seated | missed / seated | seated / missed | missed / missed |
| ff03003c | +32 | 26/33 | seated / seated | seated / seated | seated / missed | seated / missed |

Comparable arrival pairs 32/32. The landmark detector resolved both ends and lip in 128/128 model crops.
Prescribed physical reversals at 24/35 mm 8/8 reset blocks.
Prescribed physical reversals at 26/33 mm 0/8 reset blocks.
Both magnitude sets used the same eight reset blocks.

[Full trial and comparison table](train.json) · [Manifest hashes](../practice/train/manifest.sha256.json) · [Arrival review](../practice/train/audit/arrival-review-receipt.json) · [Terminal review](../practice/train/scoring/review-receipt.json)

## Practice development split

4 independent reset blocks. Scheduled 32, attempted 32, arrived 32, and readable 32. Transport failures 0. Placement misses after arrival 8.

Each cell gives the ordered (−12 mm, +12 mm) outcomes.

| Reset | Lip (mm) | Guide magnitudes (I/O mm) | OO | IO | OI | II |
|---|---:|---|---|---|---|---|
| 05df0016 | +32 | 25/34 | seated / seated | seated / seated | seated / missed | seated / missed |
| 70e1ae68 | +32 | 25/34 | seated / seated | seated / seated | seated / missed | seated / missed |
| 8d0bd75e | +32 | 25/34 | seated / seated | seated / seated | seated / missed | seated / missed |
| c799c870 | +32 | 25/34 | seated / seated | seated / seated | seated / missed | seated / missed |

Comparable arrival pairs 8/8. The landmark detector resolved both ends and lip in 32/32 model crops.
Prescribed physical reversals 0/4.

[Full trial and comparison table](development.json) · [Manifest hashes](../practice/development/manifest.sha256.json) · [Arrival review](../practice/development/audit/arrival-review-receipt.json) · [Terminal review](../practice/development/scoring/review-receipt.json)

## Unchanged checkpoint baseline

| Seed | Joint reversals / scheduled resets | Model reversals | Physical reversals |
|---:|---:|---:|---:|
| 0 | 0/4 | 0 | 3 |
| 1 | 0/4 | 0 | 3 |
| 2 | 0/4 | 0 | 3 |

[Per-seed margins and branch scores](confirmation-baseline.json)

## Run status at the development gate

The 128 practice training trials and 32 development trials completed blind review. No fitting or checkpoint selection took place. The 32 scheduled locked-A trials remain in the frozen manifest with zero attempts. No pre-pickup evaluation ran.

[Development gate](development-gate.json) · [Locked manifest hashes](../practice/locked/manifest.sha256.json)

Last completed collection and review stage **development**.

[Exact commands](commands.log) · [Source and checkpoint hashes](provenance.json)
