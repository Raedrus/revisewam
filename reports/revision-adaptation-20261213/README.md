# Phase 3B · Pickup practice improved first choices, and retrieval matched the gain

**ReviseWAM · 13 December 2026 · Completed development study · Retain frozen v3**

[Blueprint](../../plans/revision-forecast-adaptation.md) · [Methods and exceptions](methods.md) · [Reproduce the audit](../../training/revision_adaptation/README.md) · [Decision record](summary.json) · [Checksums](SHA256SUMS)

The robot practiced picking up the tab without a rack. It never attempted a placement during practice. We used the difference between the grip it expected and the grip its frozen reader measured to correct G. On eight new draws, that correction added **17, 21 and 21 seats** over frozen v3. Each seed improved on seven draws and tied on one. The same practice also made a simple lookup effective. Retrieving past measured grips or reusing historical forecasts gave **96/144 in every seed**.

**The registered repair failed.** Two seeds lost ground at 4 mm. The other seed corrected too few IO 16 mm draws. No seed beat matched retrieval. The study supports the usefulness of practice for forecasting and shows that a robot can exploit old forecasts with a new selection of examples. A human chose to work on G. Autonomous revision remains open.

![All 12 first-choice totals and changes by regime and draw](panel.png)

## Where the gain came from

Each row below has 24 menus from eight starts repeated three times. Triples give seeds 0, 1 and 2. One number means all three agreed on that total. “Any” counts menus where at least one executed command seated. “Measured” substitutes the arrival hand after the choice was already locked.

| Condition | v3 | G + replay | Matched retrieval | Measured | Any |
|---|---:|---:|---:|---:|---:|
| IO free | 24 | 24 | 24 | 24 | 24 |
| OI free | 24 | 24 | 24 | 24 | 24 |
| IO close, 0.8 mm | 9 | 9 | 9 | 9 | 12 |
| IO 16 mm | 0 | 3 / 8 / 8 | 8 | 8 | 8 |
| OI 16 mm | 9 | 23 | 23 | 23 | 23 |
| IO 4 mm | 9 | 9 / 8 / 8 | 8 | 9 | 15 |
| **Total out of 144** | **75** | **92 / 96 / 96** | **96** | **97** | **106** |

**OI 16 mm accounted for the most reliable change.** Every seed switched from +12 to −12, adding 14 seats across seven draws. On IO 16 mm, +32 never seated. Switching to +12 helped on four draws in seeds 1 and 2. Seed 0 switched on draws 7 and 8, and only draw 8 gained seats. On 16 of the 24 IO 16 mm menus every action failed. No draw had different, exclusive 3/3 physical winners in both 16 mm layouts with all other actions at 0/3. The two helpful ranking changes are distinct from that stronger physical reversal.

**IO 4 mm exposed the cost.** Seeds 1 and 2 and both matched retrieval methods switched every 4 mm start from +32 to +12. They gained six and lost seven seats apiece. On draw 2, +32 seated three times and +12 failed three times. On draws 3 and 4, +12 seated twice each and +32 never seated. Even measured-hand substitution stayed at 9/24 against 15 menus with a winner. The current study leaves the cause of those remaining misses open.

**The lookup explains why the result needs restraint.** For every matched lookup on all three padded conditions, all three neighbors came from the new 16 mm practice. For every free or close lookup, all three came from the archive. This held for all 432 seed-command queries. Retrieval behaved as if it grouped the 4 and 16 mm starts together. These observations cannot identify which visual cues it used. The learned adapter also changed too many 4 mm choices in two seeds. The practice set supplied only one supported preparation.

## Six prospective checks

| Check | Seed 0 | Seed 1 | Seed 2 | Evidence |
|---|---|---|---|---|
| Overall utility | Pass | Pass | Pass | +17 / +21 / +21, positive on 7/8 draws each, above every fixed action |
| Retention | Pass | Fail | Fail | All 48 free wins retained, no IO close change, IO 4 mm net 0 / −1 / −1 |
| Both targeted corrections | Fail | Pass | Pass | Beneficial draws IO 1 / 4 / 4 and OI 7 / 7 / 7, minimum two in each layout |
| Forecast mechanism | Pass | Pass | Pass | Code and weighted score-difference errors both fell in both 16 mm layouts |
| New practice | Pass | Pass | Pass | More seats and lower equally pooled 16 mm code error than the archive-only DINOv2 correction |
| Learned advantage over reuse | Fail | Fail | Fail | −4 / 0 / 0 against matched retrieval, ahead on just 4 / 0 / 0 draws |

The first three checks must all pass in every seed. Seed 0 gained 17, lost 0 and tied 127 menus against v3. Seeds 1 and 2 each gained 28, lost 7 and tied 109. The net improvements were 11.8, 14.6 and 14.6 percentage points. The 38 menus without a winner remain in the denominator. Among the 106 with a winner, v3 missed 31 and the primary missed 14, 10 and 10. Each of the seven regressions in seeds 1 and 2 occurred at IO 4 mm. Their one-based draw and zero-based repeat pairs were (1,1), (2,0), (2,1), (2,2), (5,0), (6,1), (8,0).

| Paired seat difference per 18 menus | Draw 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Primary minus v3, seed 0 | 0 | +2 | +3 | +3 | +1 | +3 | +1 | +4 |
| Primary minus v3, each of seeds 1 and 2 | +2 | +1 | +6 | +5 | 0 | +2 | +2 | +3 |
| Primary minus matched retrieval, seed 0 | −2 | +1 | −3 | −2 | +1 | +1 | −1 | +1 |
| Primary minus matched retrieval, each of seeds 1 and 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## Did G actually predict the grip better?

Yes, relative to v3 on both targeted layouts. The comparison uses all commands and all arrivals with the original frozen R as the reference. R is a sensor-derived representation, so this tests agreement with the existing reader. The second metric tests the consequence for the fixed scorer. Smaller is better. Each cell lists the three seeds.

| 16 mm metric | Frozen v3 | Primary G | Matched retrieval |
|---|---|---|---|
| IO code MSE | .990 / 1.254 / 1.059 | .165 / .043 / .037 | .006 / .005 / .008 |
| OI code MSE | 1.015 / 1.275 / 1.111 | .181 / .071 / .057 | .024 / .033 / .020 |
| IO score-difference MAE | 1.574 / 1.630 / 1.687 | .642 / .007 / .014 | .071 / .001 / .004 |
| OI score-difference MAE | 1.761 / 1.744 / 1.608 | .217 / .007 / .563 | .001 / .0004 / .148 |

The IO comparison uses +12 minus +32, and OI uses −12 minus +12. All 432 arrivals were available. For the primary, 75 / 123 / 96 of 432 weighted scores per seed fell at or outside the 0.01–0.99 interval, compared with 90 / 120 / 168 for v3. The corresponding all-command Brier errors were .166 / .145 / .138 against .228 / .225 / .231. The average displacement from the original code was .844 / 1.228 / 1.145. Per-command [variation](spread.csv) confirms that corrections varied with the input. This alone cannot establish which distinctions drove the choices.

## Which simpler explanations survived?

- The archive-only DINOv2 residual retained 75 seats in each seed. Archive-only retrieval reached 88 / 93 / 93 with zero losses against v3. Earlier observations already contained useful alternatives. New practice improved the registered residual comparison.
- Matched retrieval and reuse of historical forecasts made identical choices on every start across all seeds. They also matched the primary choices exactly in seeds 1 and 2. A learned residual showed no advantage over this reuse.
- Practice-only DINOv2 reached 96 in every seed. Dropping replay also changed every IO close selection, with three gains offset by three losses. Replay preserved the old close choices. At 16 mm the practice-only fit seated 31/48 in each seed, compared with 26 / 31 / 31 with replay. The effective regularization also changed.
- CoordConv with replay reached 90 / 96 / 96. The constant correction reached 79 / 96 / 82. DINOv2 remains frozen. These results give no basis for selecting a new encoder or promoting a secondary arm.

## Integrity and cost

Six adaptation draws and eight separate evaluation draws had zero overlap with each other or the six qualification draws. The frozen checkpoints and motor code retained their digests. The 54 practice runs ended at arrival. Only the new G readouts were fitted. All methods used the same 48 evaluation starts and 432 physical simulations. The initial RGB and measured joints reproduced every shared localization with zero measured tab-position difference. Setup metadata served scene construction and integrity checks. No current hand, step-90 signal or simulator state entered a forecast or retrieval key. The confirmation set stayed sealed.

The independent audit reconstructed all 432 terminal checks and 5,616 method, seed and repeat records including the diagnostic. The 432 lifts and carries reached arrival, 201 attempts released, 123 seated, 12 were partial seats and 297 were classified as failures. These are shared branch counts. The sensor replay matched 112,049 GRASP, 49,350 CARRY and 93,248 PLACE commands in evaluation, plus 14,250 GRASP and 6,180 CARRY commands in practice. All 1,296 lookups reproduced without a boundary tie. See [methods](methods.md) for the two recovered software exceptions and [wire comparison](wire-replay.json).

The fit stage after model loading took 4.20 s. Peak allocated GPU tensor memory was 125.9 MiB and all bank files together used 35.5 MiB. Initial scoring took 9.70 s across 48 starts with all arms and seeds, including model loading. On a warm practice packet the incremental three-command path took 3.32–3.34 ms for the primary, 4.59–4.65 ms for matched retrieval and 2.08–2.09 ms for CoordConv, reporting the seed range of 30-run medians. This excludes v3, Q and simulator time. Retrieval needs no fitted residual. Its bank occupies more memory and its measured lookup path was slower here.

## RQ3 decision

Keep the original v3 endpoint. The earlier Phase 3A core result stays failed. The new evidence supports repairing an existing forecast and gives a strong competing explanation through sensor-only reuse. It leaves a specific decision to study. Can the robot tell when a proposed change will transfer and when to keep its incumbent? Phase 3C needs a separately registered selector with a no-change option, retrieval, forecast correction and the other attribution alternatives in the [master decision record](../../REVISEWAM_ARCHITECTURE_MASTER.md#s16-1). Keep selection evidence and final validation independent. Retire these eight draws from selector development and testing. No automatic change or extra collection follows.

## Evidence index

- [Role and timing audit](roles-audit.json) · [Sensor boundary](boundary.json) · [Isolated replay](firewall.json) · [Independent grades](independent.json) · [Retrieval verification](retrieval.json)
- [All arm and regime totals](totals.csv) · [Paired contrasts](contrasts.csv) · [Draws](draws.csv) · [Every menu and regression](menus.csv) · [Action changes](changes.csv) · [Strict reversals](reversals.csv)
- [Physical conditions](conditions.csv) · [Attempts](attempts.csv) · [Sensor replay](sensors.csv) · [Observed scores](score-replay.csv) · [Donors](donors.csv) · [Code changes](corrections.csv) · [Timing and memory](costs.csv)
