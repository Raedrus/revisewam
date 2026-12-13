# Pool A2 · A predictable pitch change, with two unresolved explanations

**Phase 2B · 13 December 2026 · Frozen rack-free development pilot**

All **96/96** attempts lifted and arrived. A raised support changed estimated pitch in the same direction at lift and arrival in all eight comparisons. The change persisted across both stop gaps. The color-only control also exceeded the pitch tolerance in six of eight comparisons, and existing v3 hand codes already carried information about pitch. **Neither intervention qualified for a larger archive. Keep training paused and confirmation sealed.**

[Registered protocol](../../plans/revision-pool-a2.md) · [Code and replay](../../training/revision_pool_a2/README.md) · [Decision](summary.json) · [Independent check](independent.json) · [Checksums](SHA256SUMS)

![Lift and arrival differences against centered control for every layout and gap](angles.png)

## What ran

Four independently drawn tab starts each received two longitudinal stop gaps and four tabletop preparations. Every block used three shuffled rounds of all eight conditions. This gives 32 captured starts and 96 separate resets. These are **four independent draws**, with two matched gap comparisons per draw. The three seeds reuse all motion. The held-out comparison always excludes the entire query block.

| Preparation | Physical difference from the centered green stop | Arrived at 4 mm | Arrived at 16 mm |
|---|---|---:|---:|
| Centered | Reference | 12/12 | 12/12 |
| Off-center | Move the stop 24 mm sideways | 12/12 | 12/12 |
| Raised | Add a 3 mm pad beneath the positive tab end | 12/12 | 12/12 |
| Color-only | Blue finish, identical hardware geometry | 12/12 | 12/12 |

The fixed +12 mm command gave full views in all stop conditions in [Phase 2A](../revision-pool-a-audit-20261213/README.md). We used it throughout with the same right carry goal. There was no rack, seating label, PLACE motion or three-second observation. Transport success here means the frozen encoder-based lift and arrival tests passed. All wrist silhouettes passed the existing image-quality checks at both stages. No test of the best action is possible with one command.

## 1. Did the physical contrast persist?

**Raised support.** Relative to the centered control, median estimated pitch shifted by −2.32° at lift and −2.48° at arrival. Across the eight comparisons the arrival shifts ranged from −4.37° to −1.86°. The three repeated arrival readings separated completely in every pair. A stricter color mask gave a median shift of −2.57°. The absolute longitudinal shift was at most 0.63 mm, inside the 2 mm limit. Changing the gap itself from 4 to 16 mm shifted longitudinal position by a median −11.76 mm across the 16 comparisons.

Two factors limit interpretation. First, the support changed estimated depth by a median **+2.03 mm**. A later placement difference could be explained by depth. Second, the control was unstable. Its median absolute pitch shift was 0.97°, although its signed median was only −0.02°. Five of eight pairs already exceeded the 0.6° threshold at lift and six did at arrival. The differences were present before carry in much of the data.

**Off-center stop.** The yaw shift varied from −0.75° to +0.38°. It did not reliably separate the two grips. No yaw pair passed the full local rule.

| Registered check | 4 mm | 16 mm | Required per gap |
|---|---:|---:|---:|
| Raised pitch pairs passing all local checks | 2/4 | 4/4 | ≥3/4, same direction |
| Color-only pitch change below 0.6° | 1/4 | 1/4 | ≥3/4 |
| Off-center yaw pairs passing all local checks | 0/4 | 0/4 | ≥3/4, same direction |
| Color-only yaw change below 0.3° | 3/4 | 3/4 | ≥3/4 |

The local rule compares each change with twice the color-only effect, repeat spread and longitudinal shift. The independent color tolerance must also pass. The four strong support comparisons at 16 mm are a lead, with the color tolerance still failing. All pose values are estimated from nominal tab geometry, camera calibration and silhouettes. These estimates do not provide independent object-pose truth.

[All attempts](attempts.csv) · [Median and range per start](starts.csv) · [Registered pair checks](contrasts.csv) · [Gap effects](gap-effects.csv)

## 2. Did the start contain usable information?

The frozen pre-pickup DINOv2 grids retrieved a similar earlier start from the other three blocks at the same gap. We compared the retrieved grip measurement with the mean of those other starts. The unit here is a three-repeat median. No model was trained to predict angles. This is a test of information accessible to a fixed comparison.

| Measurement | Gap | Reference MAE | Start-image MAE | Error reduction | Blocks improved |
|---|---:|---:|---:|---:|---:|
| Pitch | 4 mm | 1.130° | 0.775° | 31.4% | 3/4 |
| Pitch | 16 mm | 0.991° | 0.649° | 34.5% | 4/4 |
| Yaw | 4 mm | 0.175° | 0.137° | 21.5% | 4/4 |
| Yaw | 16 mm | 0.278° | 0.275° | 1.1% | 3/4 |

Pitch passed the forecast screen. A raw RGB grid also reduced pitch error by 33.8% and 29.4%. Among 32 starts the closest DINOv2 match used the same preparation 24 times and the closest RGB match did so 32 times. These results allow recognition of visible setup differences as an explanation. The gap identity restricts matched analysis only. It was never a prediction input.

**What did v3 already know?** Retrieving by measured v3 arrival codes reduced pitch error in all three seeds at 4 mm and two seeds at 16 mm. Retrieving by v3's forecast codes failed to improve pitch error in any seed at either gap. This difference suggests checking forecast quality before expanding the hand representation. The v3 model predicts a four-dimensional code, not a pitch angle. The comparison does not identify what each coordinate represents.

After subtracting a neighboring observed-code estimate, **zero of three seeds** passed the remaining-error test at both gaps for pitch or yaw. That test excludes the query block and each donor's own block. At 16 mm only seed 0 passed the pitch residual screen. A weak result could reflect retrieval noise or limited support. It does not prove the existing code contains all useful information.

The tighter reader crop showed smaller differences. For raised versus centered starts, median absolute changes were 1 pixel in visible height, 0.25 pixel in crop skew, and 0.056 mm in finger opening. Crop height and finger opening did not pass the forecast test. Full-wrist diagnostic angles have a wider field of view than the learned reader.

[Retrieval and residual results](retrieval.csv) · [Neighbor identities](donors.csv) · [Sealed v3 forecasts and code errors](forecast-codes.csv)

## 3. Why the color control matters

Each condition reused one original start image pair across its three repeats. Centered green and centered blue had separate start captures. Their estimated pickup targets differed by a median 0.122 mm. The scene audit verified the same nominal transforms in these controls. No simulator object pose entered this comparison.

In a post-hoc check, each finish provided the original image pair plus three live reset captures. We recomputed target XY for all of them. Within each layout and gap, the median of same-finish distances used 12 pairs and the cross-finish median used 16. Across the eight comparisons those medians were 0.157 and 0.192 mm respectively. These are overlapping image comparisons. The differences are comparable in scale. This pilot cannot distinguish a direct effect of changing color from capture variation, initial localization sensitivity and other reset differences. Freezing a single image within a condition can preserve a setup-specific error across repeats.

[Sensor deltas](sensor-deltas.csv) · [Control recaptures](localization.csv)

## RQ3 decision

**Retain raised support as a candidate intervention. Do not scale Pool A2, start training or build a pitch-specific Fixture D from this result.** The existing reader has a plausible route to recognizing the hold. The strongest immediate uncertainty is whether independently captured start images produce the apparent control effect.

For a compact follow-up, pair the two finishes with the *same* sensor-derived localization packet on physically identical setups, counterbalance the source finish, and include independent captures of the same finish. Keep the raised support comparison at the same gaps. If control variation disappears, check whether a matched depth control can preserve the pitch separation. Before asserting discovery, a rack must expose repeatable correctable choices and cheaper fixture or forecast repairs must fail. The diagnostic angles stay outside training and policy inputs.

## Evidence and integrity

All 96 scheduled attempts completed without retries. We sealed start features and v3 forecasts before motion, verified them after execution, reproduced **25,062 GRASP and 11,037 CARRY commands** exactly from recorded sensors, and checked every setup. Separate direct calculations reproduced all 16 registered local decisions and 32 retrieval error aggregates. The maximum retrieval discrepancy was below 4 × 10⁻¹⁵. [270 regression tests passed](tests.txt). No weights, cameras, original data, motor implementations, PDF or confirmation data changed.

The setup audit read the transforms of the two static tabletop elements solely to verify their placement. No simulator tab poses, contact labels or physical hold measurements were read. The pilot used the shared initial observation from Phase 1, kept later sensors live and omitted the older collection's extra contact-stage diagnostic renders. The unchanged servo reads joint feedback at those ticks. These differences from original Pool A limit direct comparisons of absolute variability across studies.

### Inspect one matched set

Block 2, 16 mm gap, first round. These are the recorded camera files.

| Setting | Workspace before pickup | Wrist at lift | Wrist at arrival |
|---|---|---|---|
| Offset | [Start](../../outputs/revision-pool-a2-20261213-v1/starts/c04d60cfa77fdc83b362/start-workspace.png) | [Lift](../../outputs/revision-pool-a2-20261213-v1/trials/2e580787a5f2387e499b/lift-wrist.png) | [Arrival](../../outputs/revision-pool-a2-20261213-v1/trials/2e580787a5f2387e499b/arrival-wrist.png) |
| Center | [Start](../../outputs/revision-pool-a2-20261213-v1/starts/f0353994896e43af4e42/start-workspace.png) | [Lift](../../outputs/revision-pool-a2-20261213-v1/trials/a24aed928fe38a032d80/lift-wrist.png) | [Arrival](../../outputs/revision-pool-a2-20261213-v1/trials/a24aed928fe38a032d80/arrival-wrist.png) |
| Color | [Start](../../outputs/revision-pool-a2-20261213-v1/starts/a1372244270d200940c2/start-workspace.png) | [Lift](../../outputs/revision-pool-a2-20261213-v1/trials/28cf3aad0306240601a7/lift-wrist.png) | [Arrival](../../outputs/revision-pool-a2-20261213-v1/trials/28cf3aad0306240601a7/arrival-wrist.png) |
| Raised | [Start](../../outputs/revision-pool-a2-20261213-v1/starts/eaa27fd7621c8ee42ed4/start-workspace.png) | [Lift](../../outputs/revision-pool-a2-20261213-v1/trials/dd3ee8997acea64286d9/lift-wrist.png) | [Arrival](../../outputs/revision-pool-a2-20261213-v1/trials/dd3ee8997acea64286d9/arrival-wrist.png) |
