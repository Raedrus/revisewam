# Can the old pickups teach a better first grasp?

[Master §21.20](../../REVISEWAM_ARCHITECTURE_MASTER.md#s21-20) · [Predeclared plan](../../plans/revision-forecast.md) · [Results](results.json) · [Replay and inference audit](replay.md)

**12 December 2026 · Development only. Keep v3.** The old recordings supplied a forecast that worked with the revised scoring head. It recovered the earlier seed-0 loss, but so did plain RGB and DINOv2 forecasts. The extra scoring loss did not change any first choice relative to the matched forecast. On all 15 fresh starts and in every seed, the new model chose exactly what v3 chose.

## The test forced a real choice

Three fresh reset blocks each contained five starts. Both right guide layouts were tested with and without a close pickup stop. IO places the inward guide at the negative end, OI at the positive end. All three commands were executed once per start in Isaac Sim. The table lists every command that seated, in mm.

| Rack and pickup | Block 1 | Block 2 | Block 3 | v3 and new choice in every block |
|---|---|---|---|---|
| Left near, free | −12 | −12 | −12 | −12 |
| Right IO, free | +12 | +12 | +12 | +12 |
| Right OI, free | −12 | −12 | −12 | −12 |
| Right IO, close | None | +12 | +12 and +32 | +32 |
| Right OI, close | None | +12 | +12 | +12 |

Changing only the guide layout reversed the sole winner on all three free right-hand pairs. With OI fixed, adding the pickup stop changed the winner from −12 to +12 in blocks 2 and 3. These comparisons demonstrate scene-dependent choice. The incumbent already made those switches.

All 45 attempts arrived. Fourteen branches seated across 13 starts, including the one start with two winners. Two starts had no winning command and remain in the denominator. The same physical branches were used to evaluate the three model seeds. This is a small experiment with three independent reset blocks.

[All executions](executions.csv) · [Issued choices](choices.csv) · [Per-command scores](actions.csv) · [Verified reset blocks](../../outputs/revision-forecast-20261212-v1/closed.json)

## What improved and what did not

| Forecast and scorer | Seats out of 15, seeds 0 / 1 / 2 | Mean pair error |
|---|---|---:|
| Original v3 | 12 / 12 / 12 | — |
| Original forecast with revised scorer | 9 / 12 / 12 | 0.063534 |
| Command and station mean with revised scorer | 11 / 11 / 11 | 0.778925 |
| RGB ridge with revised scorer | 12 / 12 / 12 | 0.026641 |
| DINOv2 ridge with original scorer | 12 / 12 / 12 | — |
| DINOv2 ridge with revised scorer | 12 / 12 / 12 | 0.030630 |
| Matched grip-only fit with revised scorer | 12 / 12 / 12 | 0.030630 |
| Grip and scoring loss with revised scorer | 12 / 12 / 12 | 0.030647 |
| Prior direct student with auxiliary grip supervision | 10 / 12 / 12 | — |
| Prior direct student | 6 / 6 / 6 | — |
| Prior structured student | 12 / 12 / 11 | — |
| RGB gap rule | 10 / 10 / 10 | — |
| Always −12 / always +12 / always +32 | 6 / 7 / 1 respectively, identical across seeds | — |

Pair error compares the three pairwise differences in predicted seating scores against the same corrected scorer using measured arrival hands. Lower is better. It measures agreement with the scorer, not correctness of the scorer. Only predictions made with that frozen head have a comparable value. The prior direct and structured students remain frozen references trained with the previous teacher. This is not a new matched direct-distillation study.

The original forecast paired with the larger correction chose +32 on all three left starts in seed 0. The archive-based visual forecasts chose −12 and recovered all three wins. Separately, on [the six earlier left starts](prior-metrics.csv), the original forecast with the correction got 0 / 2 / 2, and the two new matched forecasts each got 2 / 2 / 2. That earlier replay is diagnostic only.

The primary forecast met the predeclared directional error criterion in seeds 0 and 2. Its changes relative to the matched grip-only fit were −0.0000131, +0.0000668 and −0.00000075. The mean was slightly worse. The added loss changed **zero choices** and the simpler RGB readout had lower average error. The utility criterion failed. There is no basis to promote a model or claim autonomous discovery.

[Per-seed metrics](metrics.csv) · [Prior choices](prior-choices.csv) · [Prior score details](prior-actions.csv)

## The one solvable miss

In block 2 on the right IO rack with a close stop, +12 seated and +32 missed. Both released. The simulator's terminal audit found that the +32 part was stationary but outside the allowed footprint and tilted, with about 6.09 mm height spread across its bottom. The controller had already withdrawn. These readings are evaluation only.

| Command | Forecast seat score, range over seeds | Same scorer with measured grip | Recorded wrist | Settled outcome |
|---|---:|---:|---|---|
| +12 | 0.072–0.183 | 0.070–0.163 | [Wrist](../../outputs/revision-forecast-20261212-v1/trials/e13118fe195da9b636d2/arrival-wrist.png) | [Seated](../../outputs/revision-forecast-20261212-v1/scoring/e13118fe195da9b636d2/settled-outcome.png) |
| +32 | 0.994–1.000 | 0.994–1.000 | [Wrist](../../outputs/revision-forecast-20261212-v1/trials/ff64118ab8fffdf305e0/arrival-wrist.png) | [Missed](../../outputs/revision-forecast-20261212-v1/scoring/ff64118ab8fffdf305e0/settled-outcome.png) |

Replacing the forecast with the reader's actual output still favored +32 in every seed. A more accurate forecast of those four values alone cannot fix this particular ranking if it converges to those observations. One event cannot distinguish a missing hand detail from poor scoring support or variability after release.

**Next decision.** Reproduce the +12-only win with a +32 release and miss on independent right IO close-stop resets. Keep all failures and both alternatives. Before any new fit, check whether wrist RGB and encoder history available at arrival separate +32 seats from +32 misses. Stop if that contrast does not repeat.

## How the archive was used

The original 144 TRAIN pickups came from eight sessions. The 36 holdouts came from two other sessions. Each readout saw a workspace crop, public command and destination station. The frozen grip reader generated four-value targets from the recorded arrival wrist and finger readings. No new robot action, hand coordinate or simulator target was added.

| Forecast | Held-out code MSE | Close versus free difference MSE |
|---|---:|---:|
| Original v3 | 0.00388 | 0.00994 |
| Command and station mean | 0.32417 | 1.45626 |
| Shuffled DINOv2 labels within command and station | 0.37087 | 1.34192 |
| RGB ridge | 0.00402 | 0.01078 |
| DINOv2 grip only | 0.01236 | 0.04895 |
| DINOv2 with scoring loss | 0.01228 | 0.04860 |

The archive contains useful within-command information. Neither new DINOv2 fit beat the original forecaster on held-out rack-free code error. The original forecast's low archive error did not guarantee compatibility with the revised scorer on rack starts.

For each seed the matched copies started from the same ridge coefficients. Both ran 160 full-batch updates on 144 codes with 576 trainable coefficients. The extra term compared frozen teacher probabilities on supported synthetic pairings with TRAIN nests. A session-excluded nearest-neighbor check retained 126, 138 and 95 of 216 possible pairings. Only 0 / 1 / 0 of the 24 old left +32 pickups qualified by seed. These exclusions applied to the extra term only. All 144 codes remained in the forecast loss. Proximity in the learned code is a screening heuristic, not proof of physical equivalence.

[Archive metrics](archive.csv) · [Within-command errors](archive-cells.csv) · [Coverage](support.csv) · [Fit and support code](../../training/revision_forecast/fit.py)

## Verification

Rebuilt all endpoints in an isolated directory and reproduced the fitted tensors exactly. All pre-pickup rankings replayed from start RGB, joints, fixed calibration and frozen models before motion. No job-side field, stop dimension, simulator pose, terminal grade or future wrist was supplied to the new decision function. The sensor audit reproduced all 9,286 PLACE targets exactly. The combined suite passed 198 tests. The PDF, deployed weights, motor routines and confirmation cohorts stayed unchanged.

[Sensor replay](sensors.csv) · [Implementation](../../training/revision_forecast/) · [Prior edition](parent-v1.13.sha256) · [Checksums](SHA256SUMS)
