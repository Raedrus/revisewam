# Phase 3C · Selective revision protected old wins at a cost

**13 December 2026 · Completed simulated development study · Keep frozen v3**

[Prospective design](../../plans/revision-selective.md) · [Expert commentary and historical checks](expert-audit.md) · [Implementation and replay](../../training/revision_selective/README.md) · [Decision record](summary.json) · [Ledger](SHA256SUMS)

**The selector passed the registered usefulness test in all three seeds.** It added 14, 22 and 22 seats over v3 on 144 matched menus, retained every incumbent win on the four protected controls and corrected both targeted decisions. **The three-way claim failed.** A simpler policy that retrieved whenever the support check passed equaled or beat the full selector. Unconditional retrieval had the highest matched total, 104/144, alongside three losses of protected 4 mm wins per seed.

![Distance to practice and paired seating outcomes](selection.png)

## The test

The human supplied three frozen forecast paths and chose the calibration preparation. The robot decided which path to use for each new start. We kept the Phase 3B grip reader R, placement model V/Q, Base, DINOv2, grip forecast G, learned residual, historical and practice banks, and all motor routines fixed. **No model weights changed.** The new artifact is a table of 12 calibration image keys, per-seed prediction errors and a single support radius.

Six fresh calibration draws supplied 12 starts across the two familiar guide layouts with the practiced 16 mm preparation. With the rack present, the robot executed three offsets at each start and stopped at arrival. These **36 additional pickups** are separate from the 54 rack-free pickups used to construct Phase 3B. No PLACE, seat label, simulator state or time-90 signal contributed to calibration. Arrival wrist RGB and four measured finger ticks supplied the frozen reader's code. The frozen placement scorer converted that code into a retrospective score for each command. Each candidate's discrepancy was the average squared error across the three predicted scores relative to these retrospective scores.

At evaluation, only pre-pickup sensors and locked artifacts were available. A query had to be closer to a practice key than any archive key and within **0.021481 squared distance** of practice. This radius was the largest nearest-practice distance on the fresh calibration starts. Outside that region the selector retained v3. Inside, it used the expert with the lowest average discrepancy on the three nearest calibration starts. A seed chose one expert for the entire command menu. All arms scored the current rack with the same frozen model and predicted transport.

The [prospective rule](../../plans/revision-selective.md) was archived before the historical audit. The [calibration lock](../../outputs/revision-selective-20261213-v1/lock.json) predates all evaluation captures. Eight new evaluation draws supplied 56 starts, 168 three-command menus and 504 executed alternatives. Each draw included the six familiar conditions for the primary comparison and a separate IO 10 mm challenge. Three repeats and three seeds share physical starts. This is a descriptive eight-draw study.

## What the robot chose

Each row has 24 menus from eight starts. Triples denote seeds 0 / 1 / 2. A single number applies to all seeds. “Accepted” counts starts where revision was permitted. “Measured” uses actual arrival hands after the decisions were locked. “Any” counts menus with a seated command.

| Condition | Accepted | Frozen v3 | Selector | Gated retrieval | Always retrieve | Measured | Any |
|---|---:|---:|---:|---:|---:|---:|---:|
| IO free | 0/8 | 24 | 24 | 24 | 24 | 24 | 24 |
| OI free | 0/8 | 24 | 24 | 24 | 24 | 24 | 24 |
| IO close, 0.8 mm | 0/8 | 6 | 6 | 6 | 6 | 6 | 8 |
| IO 16 mm | 7/8 | 2 / 0 / 0 | 8 / 13 / 13 | 13 | 13 | 13 | 13 |
| OI 16 mm | 8/8 | 14 / 13 / 13 | 22 | 22 | 22 | 22 | 23 |
| IO 4 mm | 0/8 | 8 | 8 | 8 | 15 | 8 | 18 |
| **Matched /144** | **15/48** | **78 / 75 / 75** | **92 / 97 / 97** | **97** | **104** | **97** | **110** |
| IO 10 mm challenge /24 | 3/8 | 0 | 3 | 3 | 7 | 0 / 1 / 0 | 7 |
| **Combined /168** | **18/56** | **78 / 75 / 75** | **95 / 100 / 100** | **100** | **111** | **97 / 98 / 97** | **117** |

On the matched panel the selector used v3 on 33 starts per seed. It used retrieval on 8 / 6 / 9 starts and adapted G on 7 / 9 / 6. Actual commands changed on 11 / 15 / 15 starts. The selector missed 18 / 13 / 13 of the 110 menus where a command could seat. The 34 no-winner menus stay in the denominator. Relative to v3 it gained 15 / 23 / 23 seats and lost one per seed. The single common loss occurred outside the protected controls, at OI 16 mm on draw 8, repeat 2. The selector chose −12 and the original +12 seated.

| Primary net seats versus v3 | Draw 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Seed 0 | 0 | +2 | +5 | 0 | +4 | +3 | +1 | −1 | +14 |
| Each of seeds 1 and 2 | +3 | +5 | +5 | +2 | +4 | +3 | +1 | −1 | +22 |

## Which claims passed?

| Prospective question | Result | Evidence |
|---|---|---|
| Utility | Pass | At least eight extra seats, positive on 5 / 7 / 7 draws and above every fixed action. Best fixed was +12 with 70. |
| Retention and demonstrated restraint | Pass | All 62 incumbent wins on free, close and 4 mm retained per seed. Three protected losses avoided versus unconditional retrieval. |
| Both targeted changes | Pass | Beneficial IO +32 to +12 switches on 2 / 5 / 5 draws. OI +12 to −12 on 5 / 6 / 6. Both layouts gained in every seed. |
| Superiority to unconditional retrieval and G | Fail | Always retrieving scored 104 / 104 / 104. Always using adapted G scored 86 / 104 / 104. |
| Value beyond the support check | Fail | Gated retrieval reached 97 / 97 / 97. The selector lost five to this control in seed 0 and tied it in the other seeds. |
| Distinct three-way selection | Fail | Adapted G was never the unique best expert on a start, including at 10 mm. The study offered no opportunity to demonstrate that required distinction. |

The selector without the support check reached 96 / 104 / 104 on the matched panel. Restricting G alone to accepted starts reached 86 / 97 / 97. Reusing old forecasts inside support reached 97 / 97 / 97. The [totals](totals.csv) and [direct contrasts](contrasts.csv) cover all 17 deployable comparisons plus the measured-hand diagnostic. No secondary method replaces the primary.

## Why a high score and preservation disagree

On IO 4 mm, v3 always chose +32. Matched retrieval always chose +12. On this fresh cohort +12 gained ten seats and sacrificed three relative to +32, for a net gain of seven. The selector retained +32 throughout. It protected the wins on draw and repeat pairs (1,0), (3,2) and (4,2), while forgoing all ten gains. Draws are one-based and repeats zero-based. On retired 3B the same change gained six and lost seven. The direction of the net effect changed with the cohort. A reliable novelty cue can still reject a useful action.

The full selector also lost five seats to gated retrieval on IO 16 mm in seed 0. Draws 2 and 4 fell inside support. The local score discrepancy favored adapted G, which chose +32 and missed all six trials. Retrieval chose +12 and seated three times on draw 2 and twice on draw 4. Thus the error occurred in expert selection after support was established. There is no evidence here that the added local comparison improves a simpler gate.

## A limit of the teacher exposed by the fresh challenge

The following comparison is a post-grading diagnostic. The measured-hand ranking uses the real grip from each arrival with the original predicted transport, fixture encoder and placement scorer. It is neither an oracle nor an upper bound on policy performance.

| IO condition | Command | Releases /24 | Seats /24 | Mean weighted score with measured code, seeds 0 / 1 / 2 |
|---|---:|---:|---:|---|
| 4 mm | +12 | 24 | 15 | .068 / .121 / .059 |
| 4 mm | +32 | 24 | 8 | .886 / .872 / .881 |
| 10 mm | +12 | 24 | 7 | .482 / .820 / .321 |
| 10 mm | +32 | 0 | 0 | .886 / .872 / .878 |

At 4 mm, even the measured grip led to +32 on every menu. At 10 mm, it led to +32 on 71 of 72 seed-menu decisions. Those 72 decisions reused 24 physical alternatives per command. The +32 command never released at 10 mm. On these starts an accurate forecast of what the existing scorer would say can conflict with the objective of seating. Retrieval supplied codes farther from the measured codes and happened to choose the better command. Its higher seat total is insufficient evidence that the retrieved grip was physically more accurate.

**RQ3 decision.** Keep v3 as the incumbent. Credit useful restraint and fresh transfer on the practiced preparation. The benefit of choosing between retrieval and learned correction remains unproven. The next question is whether an existing grip code contains enough information to predict a failure to release under the fixed PLACE routine. Compare a frozen-code readout against a richer observable hand representation on independent development examples, then check a locked choice on fresh starts. Keep rejected grasps, all failures and a no-change option. Never use simulator state as a model feature or use these evaluation draws to fit or select that intervention. A change to R, V/Q, G or the skills needs separate evidence.

## Integrity and reproduction

- The [split and support audit](verification.json) found zero overlap of role IDs, paired pickup crops or reset draws. The [evidence timeline](verification.json) separates calibration, issuance, motion, diagnostic locking and grading. The retired 3B cohort was excluded from selector design inputs, calibration and fresh testing. No confirmation data were opened.
- All 36 calibration probes arrived, with 9,542 GRASP and 4,131 CARRY commands. All 2,856 method-seed-start decisions matched reverse-order replay using stripped and renamed sensors with invalid decoys. The same shared starting RGB and measured joints localized every evaluation attempt. The largest tab-localization difference was zero. Subsequent feedback remained live.
- All 504 evaluation branches lifted and arrived. There were 232 releases, 137 seats, 18 partial seats and 349 failures. The [sensor replay](sensors.csv) matched 131,151 GRASP, 57,602 CARRY and 109,328 PLACE commands. [Measured-hand scores](boundary.json) were sealed before the terminal check with 45 settlement ticks. Simulator state was confined to setup, physical integrity checks and scoring.
- The [independent reconstruction](independent.json) matched all 504 terminal grades, 9,072 paired records and 486 aggregates. A post-run [audit path error](verification-path.log) arose because an imported geometry helper used the previous experiment directory. The local verifier now receives the calibration or evaluation directory explicitly. The corrected check passed on the untouched records. No motion or fit was repeated. [Preflight](preflight.txt) passed 320 tests and the [extended suite](regression.txt) passed 322.
- [Routes and opportunities](routes.csv) · [Distances](support.csv) · [Every menu](menus.csv) · [Draws](draws.csv) · [Attempts](attempts.csv) · [Measured scores versus execution](measured-vs-executed.csv) · [Decision verification](score-replay.csv)
