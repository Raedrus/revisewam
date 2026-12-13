# Phase 3A · Retention controls passed, forecast qualification remains open

**ReviseWAM · 13 December 2026 · Frozen Isaac Sim development panel**

Frozen v3 seated **67/108** first choices. The best single fixed command, +12 mm, seated **50/108**. Replacing forecasted grips with measured arrival grips in a retrospective calculation scored **84/108**. That diagnostic required future observations of all three commands. No policy was trained or improved during this study.

**The registered core panel did not qualify.** IO at 16 mm required two fresh draws on which the selected +32 command failed 0/3, +12 seated 3/3 and every observed-grip replay corrected the ranking. Only draw 5 met all three requirements. Two additional recoveries on OI at 16 mm are separate evidence. They cannot fill the IO requirement.

[Pre-motion design](../../plans/revision-panel.md) · [Implementation and replay](../../training/revision_panel/README.md) · [Decision](summary.json) · [Role audit](roles-audit.json) · [Evidence ledger](SHA256SUMS)

![Seating counts for all six regimes across the six matched draws](panel.png)

## What the robot chose

Six independent jitter draws each crossed all six regimes on the same right-hand fixture B. IO and OI exchange the inward and outward guide positions. Free pickups had no stop or pads. The 0.8 mm stop used the bare table. The 4 and 16 mm stops used a pair of 2 mm level pads. All conditions used the same camera profiles, actuator routines, public commands and scoring rule. Comparing free or close against supported pickups also changes the pads. Within the paired 16 mm comparison only the guides changed.

Each entry below counts fully seated outcomes over 18 menus per row. A menu groups one independent reset per command in the same round. The three frozen seeds share the executions and agreed on the choices. No prior cohort contributes to the totals.

| Regime | Fixed −12 | Fixed +12 | Fixed +32 | v3 pick | v3 seats | Replay pick | Replay seats | Any seat |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| IO free | 0 | 18 | 0 | +12 | 18 | +12 | 18 | 18 |
| OI free | 18 | 0 | 0 | −12 | 18 | −12 | 18 | 18 |
| IO 0.8 mm | 0 | 3 | 13 | +32 | 13 | +32 | 13 | 16 |
| IO 16 mm | 0 | 10 | 0 | +32 | 0 | +12 | 10 | 10 |
| OI 16 mm | 17 | 10 | 0 | +12 | 10 | −12 | 17 | 18 |
| IO 4 mm | 0 | 9 | 8 | +32 | 8 | +32 | 8 | 12 |
| **All 108 menus** | **35** | **50** | **21** | | **67** | | **84** | **92** |
| **Without IO 4 mm, 90 menus** | **35** | **41** | **13** | | **59** | | **76** | **80** |

The best fixed action was computed across the whole panel. Choosing the best constant separately within each row would use regime information. Against fixed +12, v3 gained 34 seats and lost 17. Its net count was higher on four draws, lower on one and tied on one. These are descriptive results for the stated mix of tasks. On this panel a future revision must be compared with the existing v3 baseline as well as fixed commands.

The diagnostic gained 18 seats and lost one relative to v3. The net gain of 17 came entirely from the two 16 mm regimes. The other four regimes retained their original choices. This identifies a useful comparison for future work. It gives no assurance that a model can forecast these holds before pickup.

[Per-seed totals](totals.csv) · [Choices](choices.csv) · [Matched gains and losses](comparisons.csv) · [Complete menus](menus.csv)

## Registered checks

| Check | Observed | Required | Decision |
|---|---:|---:|---|
| Paired free guide winners selected correctly | 6/6 draws | ≥4 | Pass |
| IO close, selected +32 seats 3/3 | 4/6 | ≥2 | Pass |
| IO close, +32 also the sole reliable winner | 4/6 | ≥2 | Pass |
| IO 16, repeatable +32 miss corrected to +12 | 1/6 | ≥2 | **Fail** |
| OI 16, same sole winner on independent draws | 2/6, −12 | ≥2 | Pass |
| Paired 16 mm guide reversal with distinct sole winners | 0/6 | ≥2 same direction | **Fail** |

A sole reliable winner seats 3/3 and both other commands seat 0/3. A robust correction requires every seed to miss with its original choice on all three repeats, then all nine diagnostic rankings to select the same 3/3 alternative. These are six layout draws. Repeats, paired regimes and seeds do not increase that denominator.

**IO 16 mm.** All 18 +32 attempts stalled vertically and withheld release. The six +12 seat counts in draw order were 1, 0, 2, 2, 3 and 2. This explains how the diagnostic recovered every available seat while yielding only one repeatable correction. The earlier Phase 2E result remains separate. No additional draws were added to reach the threshold.

**OI 16 mm.** The model selected +12 on every start. Observed grips consistently switched it to −12. On draws 4 and 6, +12 released and missed 0/3 while −12 seated 3/3. Across all OI 16 menus the switch gained eight seats and lost one. It was not universally beneficial. Neither of these draws had a 3/3 IO winner, and the sole reliable IO draw had two +12 successes on OI. The strict paired reversal therefore remains unproven.

**IO 4 mm.** The replay retained +32. No repeatable ranking miss qualified. It remains a diagnostic regime. The subtotal without it was registered in advance and does not change the qualification decision.

[Draw checks](draws.csv) · [Individual conditions](conditions.csv) · [Coverage and mixed outcomes](coverage.csv) · [Score replay](score-replay.csv)

## Physical and information checks

All 324 attempts lifted and arrived. Of 150 releases, 106 seated fully and 44 missed, including nine partial seats. The other 174 attempts withheld release. There were 16 menus with no seat, 78 with one and 14 with two. A no-win menu provides no evidence that better ranking alone would have solved it. [Execution breakdown](execution.csv) · [All attempts](attempts.csv)

- The role ledger was locked before capture. Six qualification, six reserved adaptation and eight reserved evaluation draws have no overlap. All 36 captures and 324 trials belong to qualification. There were zero adaptation or evaluation captures or motions. The separate confirmation cohort was untouched.
- The original ranker used start workspace and wrist RGB, measured joints, calibrated kinematics, a visually localized public station and the candidate commands. It reconstructed the nest crop from RGB. The saved simulator goal, gap, guide identity, support label, tab state, contact data, future images and step-90 signal were excluded. Known calibration, tab dimensions and appearance remain engineered priors. DINOv2 was unchanged and outside the original v3 ranking path.
- Initial localization used the sealed camera pair. Live feedback and lift wrist correction drove later motion. Replay matched all **191,524** skill targets, comprising 84,127 GRASP, 37,077 CARRY and 70,320 PLACE. Geometry checks were isolated from decision inputs. True tab state was used only to score and verify settled outcomes after 45 ticks.
- Initial scores were sealed before motion. The diagnostic used arrival wrist RGB and four finger ticks through the frozen reader, changing only each predicted grip code. The original fixture representation, placement head, predicted transport weights and tie rule stayed fixed. These substitutions were sealed before reading terminal grades.
- A separate forward replay matched **324 original and 972 retrospective scores** exactly. An independent readback reproduced the gates, 324 terminal checks, 324 seed-menu comparisons and 24 summary rows. All 299 regression tests passed. This audit covers the paths exercised here.

[Sensor replay](sensors.csv) · [Model audit](boundary.json) · [Independent readback](independent.json) · [Tests](tests.txt) · [Raw evidence](../../outputs/revision-panel-20261213-v1/)

## RQ3 decision

Keep v3 frozen and retain the free and close regimes as controls. Hold Phase 3B. The immediate unresolved question is why +12 on IO 16 sometimes misses after release even when it is the only viable action in this menu. Use the already recorded pre-release images and encoder histories to check repeat-to-repeat execution variation and whether it is observable in advance. Keep the two OI recoveries as a separate finding. Do not relabel them as IO cases, train on qualification traces or use the reserved roles to fill a shortfall. RQ3 still requires the robot to choose what to revise and validate a sensor-only improvement on fresh decisions.
