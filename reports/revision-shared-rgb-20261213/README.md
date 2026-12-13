# Sharing the decision images made grasp outcomes more repeatable

**ReviseWAM Phase 1 · 13 December 2026 · Frozen development study**

Reusing the original decision views for initial localization reduced the number of commands that alternated between seating and missing from **12 of 36 to 3 of 36**. The selected grasp seated on **14/36** shared menus and **12/36** recaptured menus. Both arms had **22/36** menus with no observed seat. No condition met the registered test for a repeatable, solvable v3 mistake. Keep v3 frozen and confirmation sealed.

[Design registered before capture](../../plans/revision-shared-rgb.md) · [Implementation and replay](../../training/revision_shared_rgb/README.md) · [Summary](summary.json) · [Independent count audit](audit.json) · [Checksums](SHA256SUMS)

![Paired outcomes across all commands, conditions and camera arms](repeatability.png)

## What the comparison tests

The ranker received one new pair of workspace and wrist images per condition, the measured joints, derived fingertip, visually inferred station and candidate offset. Each v3 seed ranked −12, +12 and +32 mm before motion. All seeds selected +32 on every right IO close start and +12 on every left start. For each reset we recorded the live images and the images actually sent to localization. Both arms used the same frozen skills, live joint feedback, and newly observed lift and arrival images.

**Recaptured** used the live reset images for initial localization. **Shared** used the original decision images instead. This second arm deliberately holds one measurement fixed across repeats. It tests a source of execution sensitivity. Sharing could preserve an erroneous estimate, and a physical deployment would need to ensure the scene had not moved.

Each arm ran three full menus on each of 12 conditions. All alternatives ran on separate resets. The order of commands rotated across repeats. Within each command pair, each arm went first 54 times overall. The six right-side draws and three left-side draws yield **nine independent draws**. Each left draw supplied a tight and an open layout. A single execution session per condition included both arms, so repeats share session history. All three seeds share the same 216 attempts.

## What changed

| Measure | Recaptured | Shared |
|---|---:|---:|
| Condition and command pairs with both outcomes | 12/36 | 3/36 |
| Conditions where the set of winning commands changed | 10/12 | 3/12 |
| Fully seated attempts across all commands | 16/108 | 21/108 |
| Menus with no winning command | 22/36 | 22/36 |
| Menus with exactly one winner | 12/36 | 7/36 |
| Menus with multiple winners | 2/36 | 7/36 |
| v3 seats per seed | 12/36 | 14/36 |
| v3 misses with an observed winning alternative | 2/36 | 0/36 |
| Conditions passing the repeatable-miss test | 0/12 | 0/12 |

Ten command groups became stable under sharing. One became variable, two varied in both and 23 were stable in both. Seven conditions gained a consistent winner set, including cases where no command seated. The number of observed solvable menus stayed at 14 in each arm. Which menus were solvable changed.

**First choice.** Seven paired v3 attempts seated only when sharing and five only when recapturing. Seven succeeded in both and 17 in neither. Equal weighting of the nine draws gave 46.3% shared and 40.7% recaptured. There are too few independent draws for a general policy claim. Across all commands the net five extra shared seats came entirely from pairs where shared ran first (seven versus two exclusive successes). Pairs where recapture ran first had six exclusive successes each. This order sensitivity further limits any claim of a success-rate improvement.

**Why this matters for RQ3.** The registered contrast requires all three v3 seeds to choose commands that miss on every repeat while the same alternative seats on all three. It must occur on at least two independent shared draws to advance to replication. No draw met it. In the recaptured arm, conditions 7 and 9 each produced a single +32 win, one in three attempts, while v3 chose +12. In the shared arm none of the 27 tight left attempts seated. None of the three tight/open pairs showed a repeatable change in sole winner under either arm. On condition 5 sharing even took +32 from two seats to zero. A more consistent execution can consistently fail.

**Where failure occurred.** All 216 attempts arrived. In the shared arm nine selected attempts withheld release and 13 released without seating. In the recaptured arm nine withheld release and 15 released without full seating, including one partial seat. Every selected withholding occurred on the tight left rack. Failures with no winning alternative cannot demonstrate a ranking error. They may still expose limitations of the offered grasps, the execution routine, or how the system recognizes infeasibility. The distinction between those explanations remains open.

## What happened between the camera and the hand

Replaying the live images in place of the decision images changed **zero** first choices in 216 comparisons per seed. Every measured reset joint vector matched its start. All live image pairs differed from the start pair. The 108 supplied shared pairs matched the start exactly. All 108 recaptured pairs matched their live images exactly.

| Sensor measurement in mm | Recaptured | Shared |
|---|---:|---:|
| Median tab-center XY difference from start | 0.117 | 0 |
| Median commanded grasp XY difference from start | 0.114 | 0 |
| Maximum commanded grasp XY difference from start | 0.557 | 0 |
| Median nest XY difference from start | 0.021 | 0 |
| Mean within-group range of lift correction | 0.934 | 0.487 |
| Mean within-group range of arrival finger gap | 0.095 | 0.020 |
| Mean within-group range of 3 s tracking error | 0.280 | 0.173 |

The pickup setpoint uses the estimated tab center and its axis at the commanded offset. It is a derived control target. The lift correction comes from a later wrist observation. Neither is a measurement of true object displacement. The three ranges are means of maximum minus minimum within 36 groups of three attempts. Variation after the initial observation remains even with identical initial RGB.

**Diagnostic only.** We replayed the established 0.35 mm warning on released right IO +32 attempts after exactly 90 PLACE commands. It flagged all seven shared misses and eight recaptured misses, including the partial seat. All 11 shared and 10 recaptured seats stayed below threshold. These counts share six right-side draws. The warning was never a policy input, training target, selection rule or motor command.

## Decision and next evidence

The descriptive stabilization criterion passed. The RQ3 criterion failed. This cohort cannot tell us that a new grip coordinate is needed. It also cannot establish that all rack tasks are solved. With sharing, even a hindsight choice would seat only 14/36 times.

**Recommended next step.** Qualify a controlled physical contrast before fitting another reader. Start with a matched pair in which each layout permits a repeatable seat but requires a different action, with the frozen policy missing one. Include an unchanged-layout control. Then use the existing diagnostic routes to test fixture interpretation, forecast error and limitations of the measured hand code. Only the last explanation would justify investigating a new detail. Keep the current cohort outside learning and confirmation.

## Evidence and integrity

The original source and acquisition locks are preserved. Geometry was used to set the scene and verify the fixture. The terminal evaluator alone consumed physical state for scoring and verification. Trace replay reproduced all **45,726 PLACE targets**. No attempt was missing or repeated. The aggregate physical record contains 37 seats, 178 failures and one partial seat. No model, encoder, motor routine or camera setting was updated. The archived v1.20 master remains available and the PDF is unchanged.

- [Full scored attempts](attempts.csv) · [First choices](selected.csv) · [Matched branches](paired.csv) · [All menus](menus.csv)
- [Per-command repeat groups](groups.csv) · [Conditions](conditions.csv) · [Draws](blocks.csv) · [Ranges by family](ranges.csv)
- [Sensor readback](sensors.csv) · [Pickup setpoints](pickup.csv) · [Sensor summaries by arm and order](sensor-summary.csv)
- [Regression suite](tests.txt) · [Phase-specific checks including pickup reconstruction](phase-tests.txt). The phase checks overlap the regression suite.
