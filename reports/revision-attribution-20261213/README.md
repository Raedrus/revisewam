# A forecast-related placement miss recurred on two independent draws

**ReviseWAM · Phase 2D · 13 December 2026 · Frozen Isaac Sim development study**

All three v3 seeds chose +32 mm on all 16 starts. On three starts that command seated 0/3 while +12 seated 3/3. In two of those cases, replacing only the predicted arrival grip codes with the observed codes made every seed select +12 on every repeat. This meets the registered threshold for a recurring forecast-related ranking error. Both cases used level supports at 16 mm clearance. The third miss survived substitution.

**The next decision is independent replication on fresh development draws.** No training or policy change is justified yet. The diagnostic used later wrist and finger measurements from all three branches. A robot choosing its first action cannot access them. A fixed +12 command also scored one more seat than the retrospective comparison.

[Pre-motion design](../../plans/revision-attribution.md) · [Parent study](../revision-isolation-20261213/README.md) · [Code and replay](../../training/revision_attribution/README.md) · [Decision](summary.json) · [Ledger](SHA256SUMS)

![Seating counts for every command and repeated start, with the original and retrospective rankings](placements.png)

## Three repeatable misses

| Condition | Independent draw | Stop gap | Support | Seats at −12 / +12 / +32 | Sealed choice | Retrospective choice |
|---|---:|---:|---|---|---|---|
| 7 | 2 | 4 mm | Level | 0 / 3 / 0 | +32 | +32 |
| 8 | 2 | 16 mm | Level | 0 / 3 / 0 | +32 | +12 |
| 14 | 4 | 16 mm | Level | 0 / 3 / 0 | +32 | +12 |

Each choice shown held for every seed and repeat. Each command had three independent resets at the same assigned layout. Conditions 7 and 8 share draw 2. Only draws 2 and 4 contribute evidence for the recurring correction. The three seeds share the same physical branches.

**What changed inside the ranking?** We kept the v3 placement scorer, RGB-derived nest representation, predicted lift and carry probabilities, command order and tie rule identical. The only input changed was each command's four-dimensional grip code. Positive margins in the table below favor +12. Values are the weighted +12 score minus the weighted +32 score.

| Condition | Pre-pickup margin range | Observed-grip margin range | +32 execution |
|---|---:|---:|---|
| 7 | −0.821 to −0.767 | −0.824 to −0.748 | Released three times, never seated |
| 8 | −0.816 to −0.760 | +0.844 to +0.874 | Three vertical stalls, release withheld |
| 14 | −0.817 to −0.761 | +0.008 to +0.874 | Three vertical stalls, release withheld |

The grip forecast was sufficient to change the ranking in the two 16 mm cases when replaced with the measured hold. Condition 14 includes a narrow 0.008 margin, so the correction may be fragile. In condition 7 the measured hold still scored the losing option higher. This leaves the grip reader, fixture interpretation, scorer and later execution as unresolved explanations for that miss.

[All conditions](conditions.csv) · [Individual seed checks](seeds.csv) · [Rankings and winner sets](menus.csv) · [Score replay](score-replay.csv) · [Matched pairs](pairs.csv)

## What the full experiment says

Four new jitter draws each crossed the two Phase 2C supports with both clearances. We used the existing right IO rack with 24/35 mm guides, a near lip and a 142 mm body. The one-end pad was 3 mm high. The level pair was 2 mm high. Each condition used one shared initial camera capture and three rotations of the shuffled commands. Every branch was retained.

| Support | Stop gap | −12 seats | +12 seats | +32 seats | Releases | Seats |
|---|---:|---:|---:|---:|---:|---:|
| Level | 4 mm | 0/12 | 9/12 | 8/12 | 24/36 | 17/36 |
| Level | 16 mm | 0/12 | 6/12 | 0/12 | 12/36 | 6/36 |
| Single | 4 mm | 0/12 | 0/12 | 0/12 | 19/36 | 0/36 |
| Single | 16 mm | 0/12 | 0/12 | 0/12 | 12/36 | 0/36 |

All 144 attempts lifted and arrived. There were 77 withheld releases after vertical stalls, 44 releases without a seat and 23 verified seats. The original checker required a fitted, correctly oriented, flush and stationary tab with the gripper clear after 45 settling ticks. There were no partial seats. Three of 48 condition–command groups mixed wins and losses. Ten entire conditions had zero seats across nine attempts. All six other conditions had a fixed command with three seats.

**Choice accounting.** Across the 48 repeated menus, 30 had no seat, 13 had one winning command and five had two. Every seed achieved 8/48 from its sealed choices, leaving 10 misses with an available alternative. Observed grip substitution reached 14/48 per seed, with six gains and zero losses. It left four solvable misses. The six gains represent two independent draws. The best achievable hindsight count using the executed menu was 18/48. For context, always selecting +12 yielded 15/48, +32 yielded 8/48 and −12 yielded 0/48. These are descriptive comparisons on the same data. No policy was selected from them.

**The proposed support-specific explanation failed.** The single-pad preparation had 0 seats in 72 attempts, even though 31 released. The matched control required a reliably successful original choice on the opposite support. Neither direction met that condition alongside a corrected miss. The failure to find a winning action here applies only to this menu and protocol.

## Did the physical distinction transfer?

As a supplementary diagnostic, we reused the Phase 2C wrist silhouette fit at +12. All eight support pairs had nonoverlapping arrival pitch readings, with a median single-minus-level change of −2.38°. Six pairs met the 0.50 mm depth tolerance. The two exceptions were **the same pairs as the corrected misses**, with depth changes of −0.865 and −0.650 mm. Pickup heading also shifted by a median −0.766°. The 16 mm result cannot be attributed specifically to pitch. Median predicted code changes at +12 were 0.060% to 0.126% of observed changes across seeds. These measurements are diagnostic only.

[Transfer checks](transfer.csv) · [Wrist estimates](wrist12.csv) · [Code distances](distances.csv) · [All attempts](attempts.csv)

## Information boundary and verification

- At setup the schedule positioned the rack, stop, pads and tab. The first two preflight sessions stopped before any capture or motion on the same small heading discrepancy. We preserved both [first](revision-attribution-20261213-v1-preflight-14336.sha256) and [second](revision-attribution-20261213-v1-preflight-16184.sha256) ledgers. We adjusted only the setup verification tolerance for requested versus realized orientation. Maximum heading error was 0.00217°. The pad and stop axes agreed exactly. All three assignments were identical.
- The ranker reconstructed inputs from workspace and wrist RGB, measured joints, forward kinematics, public commands and a station inferred from RGB using the known calibration. It ignored stored simulator goal-based crops and saved tip estimates. Only the frozen incumbent determined each choice. DINOv2 remained unchanged and was outside that v3 path. No stop gap, support label, hidden pose, contact, terminal value, step-90 signal or future wrist observation reached pre-pickup ranking or motor control.
- Initial localization used the same sealed RGB pair. Feedback, lift correction, carry and placement stayed live. The motor routines assume calibrated cameras, known tab appearance and nominal dimensions. The [sensor replay](sensors.csv) reproduced 38,191 GRASP, 16,499 CARRY and 32,100 PLACE targets. Static geometry was checked separately. Simulator object state entered only the post-settlement checker and its independent replay.
- We sealed the [retrospective rankings](../../outputs/revision-attribution-20261213-v1/substitutions.json) using wrist RGB and four measured finger ticks before reading terminal grades. A separate implementation reproduced all 144 original and 432 retrospective weighted scores exactly. The [input audit](boundary.json), [independent readback](independent.json) and [285 passing tests](tests.txt) cover the exercised paths. They do not certify untested future integrations. The evidence root is `outputs/revision-attribution-20261213-v1/`.

## RQ3 decision

Replicate the level-support 16 mm case on new draws with the 4 mm case as a comparison. Keep the full frozen menu, shared localization, predetermined thresholds, fixed-command comparisons and separate accounting for no-win starts. Check whether the forecast correction repeats across independent draws and whether the original policy still has starts worth preserving. A useful future repair must work from pre-pickup sensors and outperform simple choices on fresh data. This experiment establishes a candidate forecast attribution. It does not demonstrate robot-selected revision, a need for an additional grip coordinate or improved deployment performance. The confirmation split remains sealed.
