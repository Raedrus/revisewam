# A repeatable hold change that v3 barely forecasts

**ReviseWAM · Phase 2C · 13 December 2026 · Frozen Isaac Sim development study**

The physical comparison passed in all eight block–gap pairs. All three existing grip readers distinguished the two conditions after pickup. None of the three pre-pickup v3 forecasts passed the same test. The evidence favors checking the forecast path before changing the reader. The broader prediction and missing-detail tests failed. **Keep v3 frozen and hold training, expanded Pool A2 and Fixture D.**

[Registered design](../../plans/revision-isolation.md) · [Phase 2B](../revision-pool-a2-20261213/README.md) · [Reproduction](../../training/revision_isolation/README.md) · [Decision](summary.json) · [Input audit](boundary.json) · [Ledger](SHA256SUMS)

![Paired color differences, depth-matched tilt effects and condition matching](isolation.png)

## What moved

Four fresh randomized layouts each used the same two initial stop gaps. The primary comparison used a 3 mm pad under one end and a pair of 2 mm level pads. We chose 2 mm in advance because the previous single-pad intervention also changed estimated depth by about 2 mm. Level pads at 1 and 3 mm bracketed the comparison. Each layout and gap also included green and blue bare stops with each of the two decision images used for both finishes. The 48 unique captures and 16 crossover settings each had three shuffled repeat executions. The independent units are **four layouts**. The two gaps share those layouts.

All 192 attempts met the frozen lift and arrival encoder criteria. Every wrist silhouette passed the quality checks at lift and arrival, including stricter arrival segmentation. All attempts used +12 mm and the same public right carry destination. These are rack-free transports. No command was selected by a policy, no placement was attempted and no seating outcome was measured.

### Why the color control changed

With each finish using its own decision images, five of eight comparisons reached or exceeded 0.6° of apparent pitch difference. Under identical localization **zero of 16** did. Recorded pickup XY and direction matched exactly within each shared-frame pair. The largest remaining absolute pitch shift was 0.157°. Switching the image source while keeping the hardware fixed produced median absolute shifts of 0.63° on green and 0.67° on blue. The median difference in pickup targets between the two images was just 0.071 mm.

The discrepancy follows which camera capture supplied localization. This comparison cannot separate color-dependent image effects from ordinary variation between captures. It also cannot guarantee invariance to other finishes. [Color crossover](color.csv) · [Sensor-derived targets](localization.csv)

### How well depth was matched

| Single pad minus level reference | 1 mm | 2 mm primary | 3 mm |
|---|---:|---:|---:|
| Median arrival depth change | +0.99 mm | −0.13 mm | −1.26 mm |
| Median arrival pitch change | −2.05° | −2.02° | −1.82° |
| Passing all physical checks | 0/8 | 8/8 | 0/8 |

The primary comparison shifted median pitch by −1.75° at lift, −2.02° at arrival and −2.05° under stricter segmentation. The three repeats separated in every pair. Median absolute depth difference was 0.213 mm. The largest was 0.494 mm, close to the 0.50 mm cutoff. The largest absolute longitudinal difference was 0.806 mm. These are calibrated full-wrist silhouette estimates. The fit uses nominal tab geometry and is separate from the reader.

**Limit of isolation.** The two support conditions each kept their own legal camera localization. Their pickup XY differed by a median 0.252 mm and heading shifted by a median −0.843°. Median absolute arrival yaw difference was 0.702°. A difference between these holds survives approximate depth matching. Several other cues could still drive the reader. No pitch-specific causal claim follows. [All 24 contrasts](contrasts.csv) · [Individual attempts](attempts.csv) · [Repeat medians](cells.csv)

## Where the distinction appears

For each single-pad or 2 mm level start we found the closest representation in other layouts at the same clearance and scored whether the support matched. A pass required at least three correct in each class of four, separately at both clearances. Observed codes are componentwise medians over three repeats. Every pre-pickup representation was sealed before any motion. Only own-frame settings enter these comparisons.

| Representation | 4 mm | 16 mm | Both gaps pooled, gap hidden |
|---|---:|---:|---:|
| RGB grids | 8/8 | 8/8 | 16/16 |
| Frozen DINOv2 grids | 8/8 | 8/8 | 16/16 |
| Forecast v3, seeds 0 / 1 / 2 | 4 / 6 / 3 of 8 | 4 / 4 / 4 of 8 | 8 / 10 / 7 of 16 |
| Arrival reader v3, seeds 0 / 1 / 2 | 8 / 7 / 6 of 8 | 8 / 8 / 8 of 8 | 16 / 15 / 14 of 16 |

The last column is a supplementary check that searches across both gaps without access to the gap. The distinction survives. The sole 6/8 forecast matched only two of four single-pad cases. Visible support appearance can explain start-image matches. Condition retrieval alone does not demonstrate a learned model of grip physics. [Class counts](condition.csv) · [Gap-hidden sensitivity](blind.csv)

**A direct check on the forecast.** After grading, we compared the distance between each pair of sealed forecasts with the distance between their corresponding observed codes in the same seed. Median ratios across eight pairs were 0.095%, 0.177% and 0.115%. Pairing forecasts with their own observed codes gave lower mean squared error than swapping the two targets in 6, 3 and 8 of eight pairs respectively. Even seed 2, which got the direction right in all eight, moved very little. This exploratory result points to weak sensitivity in the existing forecast. It cannot locate the responsible layer or establish an effect on a placement decision. [Paired distances and swaps](pairing.csv) · [Forecast codes](forecast-codes.csv)

**The broader screen still failed.** Across all six preparations per gap, nearest DINOv2 retrieval reduced pitch error by 7.8% at 4 mm and increased it by 11.0% at 16 mm relative to the mean of other layouts. It improved in two of four layouts per gap. The registered minimum was 10% improvement in aggregate and gains in three layouts per gap. RGB grids improved by 27.2% and 40.1%. RGB is a comparison, outside the registered DINOv2 gate. Zero of three seeds passed the nested screen for predictable error remaining after observed v3 retrieval. Identifying which support is present is easier than estimating the resulting angle across preparations. [Retrieval errors](retrieval.csv) · [Other-layout donors](donors.csv) · [Own-frame starts](starts.csv)

## Privilege audit

- Setup used the randomized schedule to place the tab, stop and pads. Static visual and physical transforms were logged separately for integrity. No simulator tab pose, contact, force, slip, gap label, support identity, reward or terminal outcome entered the learned forward calls or supplied a servo target. The crossed frames were deliberate experimental inputs on identical nominal geometry and were excluded from model comparisons.
- The pre-pickup model received workspace and wrist RGB, measured joints, their forward kinematics, the commanded offset and public destination. The lift latent was predicted. DINOv2 was a separate diagnostic. Frozen v3 retained its original encoders. The reader received a wrist crop and four ticks of finger positions and their sum. No placement score, three-second observation or future frame entered a forecast.
- Frozen motor routines include explicit priors about calibration, tab appearance, nominal dimensions and stroke. The lift correction uses live wrist RGB and joints. These are engineered assumptions. Their presence limits claims about generalization and autonomous control.
- A separate reconstruction using raw RGB and joint records reproduced all **144 forecasts and 576 observed codes exactly**. The reversed-batch DINOv2 and v3 checks had zero difference. Replay also reproduced all 50,622 GRASP and 22,222 CARRY targets. The placement head was guarded during the independent replay. This verifies the exercised paths and leaves the historical training pipeline and future integrations outside the claim.

[Independent checks](independent.json) reproduced 16 identical-localization comparisons, 24 physical contrasts, 32 class counts and 32 retrieval statistics. [277 tests passed](tests.txt). The output tree is `outputs/revision-isolation-20261213-v1/`. Its nested ledgers bind the sealed start images, forecasts and all attempted motions.

## RQ3 decision

The immediate question is whether the weak forecast changes a choice that the robot could have made successfully. Use this contrast to test that question with the reader, fixture interpretation, scorer and motors frozen. Require a recurring first-choice miss and a consistently successful alternative before any refit. Keep diagnostic hold estimates out of the model. Check whether substituting observed holds **only in retrospective scoring** would correct the ranking before attributing a miss to forecasting. If there is no solvable miss, stop this branch. If attributing the effect specifically to pitch becomes necessary, match pickup heading and XY across supports first. No training, fixture development, archive expansion or confirmation was opened here.
