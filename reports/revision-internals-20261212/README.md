# How the grip forecast responds to a rack in the pickup path

[Inspect each layer and seed](inspect.html) · [Master §21.15](../../REVISEWAM_ARCHITECTURE_MASTER.md#s21-15) · [Fixed comparison](../../plans/revision-internals.md) · [Later diagnostic](../../plans/revision-internals-readout.md)

**Decision on 12 December 2026 — keep v3.** The old recordings contain a transferable signal. A simple linear predictor trained on spatially pooled workspace pixels found all available wins on two previously examined left-rack sets. The deployed predictor barely responded. No trained encoder or loss variant passed the comparison. This is a development finding with a known regression on another setup.

## What the model learned

A nearby pickup stop and a long rack base can both shorten the slide. We compared the grip change from a free pickup to a close stop with the change from a short rack base to a long one. For each pair we matched command, goal and reset. The target is the four-value output of the frozen reader on measured arrival wrist and finger data. It has no millimeter calibration.

| Recorded setting | Mean change measured at arrival | Mean change predicted by v3 | Prediction MSE over all commands |
|---|---:|---:|---:|
| Old pickups, 12 development triplets | 2.397 | 2.346 | 0.00388 |
| Left rack, 12 paired resets | 2.287 | 0.016 | 0.65733 |
| Local follow-up, 3 paired resets | 2.377 | 0.015 | 0.6949 |

The direction of the measured change was also similar between archive and left rack. The average cross-setting cosine was 0.985 when comparing the same command and carry goal. The forecast reacted to the familiar stop and largely ignored the rack. These data do not distinguish why the model learned this dependence.

## Inside the network

[Implementation](../../training/world_model/models.py#L59) · [Layer measurements](layers.csv) · [Two image paths](paths.csv) · [Scorer responses](scorer.csv)

The grip predictor has its own workspace and wrist encoders. The frozen base has a second set of encoders. Both feed the grip forecast. The CoordConv stem reduces 128 × 128 RGB to 8 × 8 through four stride-two convolutions. Only then does it add two coordinate channels from −1 to 1 to one branch. A projection and max pooling make a 4 × 4 spatial grid. Another branch estimates 24 pairs of keypoint coordinates. The two outputs feed a compact projection. Coordinate channels provide image location. They do not specify what object blocks the tab.

For each seed we fitted a separate linear ridge regression on each representation. Each command and carry goal had its own 24 training examples across eight sessions. We centered features using that cell's TRAIN mean and divided by its RMS Euclidean radius. Ridge penalty was 0.1. No feature selection, geometry input, rack label or rack image entered fitting. The 16 × 16 predictor uses an 8 × 8 average pool of the 128 × 128 workspace crop. It predicts the same four values and keeps v3 transport, nest encoding and placement scoring.

We report one minus the sum of squared errors in predicted grip differences divided by the sum of squared measured differences, averaged over seeds. A zero-change predictor scores 0%. A perfect predictor scores 100%. Differences alone can hide an incorrect absolute grip. We therefore report both metrics.

| Forecast source | Left paired error reduction | Left absolute MSE | First-choice seats per seed out of 24 |
|---|---:|---:|---|
| Workspace pixels, pooled to 16 × 16 | 69.0% | 0.137 | 7 / 7 / 7 |
| Second convolution, pooled to 16 × 16 | 41.2% | 0.370 | 5 / 5 / 5 |
| Third convolution | 30.7% | 0.445 | 5 / 5 / 5 |
| Fourth convolution | 20.1% | 0.545 | 5 / 5 / 5 |
| Projected workspace features | 8.3% | 0.656 | 5 / 5 / 5 |
| Start wrist features | 81.0% | 0.797 | 5 / 7 / 5 |
| Fused grip predictor input | 6.3% | 0.651 | 5 / 5 / 5 |
| Parallel base start state | 69.2% | 0.329 | 5 / 7 / 7 |
| Post-GRASP hidden state | 3.4% | 0.664 | 5 / 5 / 5 |
| Actual frozen prediction | 0.6% | 0.657 | 5 / 5 / 5 |

Linear transfer weakens before the coordinate channels enter. The two parallel paths retain useful signals. Exchanging the workspace image between matched rack scenes in the base path alone moved the deployed prediction by about 0.00005. Exchanging it in the grip adapter alone moved it by 0.0155. Holding the nest image fixed and changing predicted grips moved the absolute seating logit by 0.015 on average. Substituting the corresponding measured grips instead gave 5.75. These swaps isolate computational dependence, and mixed inputs can be outside the training distribution. A weak linear probe cannot prove that all recoverable information is gone.

## Matched training experiment

[All endpoints](forecasts.csv) · [Paired predictions](pairs.csv) · [First-choice scores](choices.csv) · [Checks](lead.json)

We trained 18 separate forecasters using identical initial tensors, dropout seed and order within each of three seeds. Each fit used 144 TRAIN pickups over 45 epochs of eight batches, six complete triplets per batch. No early selection or tuning. The original checkpoint uses a different training schedule and is a reference. The matched standard arm is the comparison baseline. All modified encoders affect only the forecaster's workspace branch. The wrist and frozen base still use the original architecture.

| Change from matched standard | Old development MSE | Left paired error reduction | Left seats / 24 | Local seats / 6 |
|---|---:|---:|---|---|
| Standard | 0.00297 | 1.3% | 5 / 5 / 5 | 1 / 1 / 1 |
| Zero x and y, retain keypoints | 0.00521 | 2.5% | 5 / 5 / 5 | 1 / 1 / 1 |
| Pooled CNN, zero x, y and keypoints | 0.00359 | 24.2% | 7 / 5 / 5 | 2 / 1 / 1 |
| Keep 16 × 16 through final convolution | 0.00325 | 8.4% | 5 / 5 / 5 | 1 / 1 / 1 |
| Add within-triplet grip difference loss | 0.00317 | 0.9% | 5 / 5 / 5 | 1 / 1 / 1 |
| Add cross-destination logit difference loss | 0.04658 | 17.8% | 7 / 5 / 5 | 2 / 1 / 1 |

All retained 12/12 on the right-side control. No arm improved left choices in two seeds. The score contrast used two eligible TRAIN nest images per supported pickup for 103 of the 144 training rows. These were synthetic teacher logits. All 144 retained the original grip and auxiliary objectives. Masked branches retain the nominal tensor shapes but differ in effective capacity. Disabling the coordinate channels at inference in the original model also left all three first-choice counts unchanged.

## Follow-up checks and limitations

[Readouts by layer](readout.csv) · [Every readout choice](readout-choices.csv) · [Independent reconstruction and controls](controls.csv)

We inspected first choices after seeing the layer errors. An independent singular-value implementation reproduced every 16 × 16 choice on the original 42 starts. The predictor chose +32 on each long-base left start and +12 on each short-base left start. This is enough to pick the available winners here, even though the predictor did not identify the 17 of 24 and 4 of 6 starts with no winning action. Its average grip MSE was still 0.224 on the long base versus 0.049 on the short base in the 24-start panel.

| Previously recorded panel | v3 | Spatial readout, seeds 0 / 1 / 2 | Any winner |
|---|---:|---|---:|
| Left alignment | 5/24 | 7 / 7 / 7 | 7/24 |
| Left local | 1/6 | 2 / 2 / 2 | 2/6 |
| Right retention | 12/12 | 12 / 12 / 12 | 12/12 |
| Earlier coverage | 7/12 | 8 / 9 / 8 | 9/12 |
| Earlier guide | 9/12 | 9 / 9 / 9 | 9/12 |
| Earlier nuisance | 18/18 | 18 / 18 / 18 | 18/18 |

On earlier coverage, seeds 0 and 2 lost one left near-lip seat while gaining two far-lip seats. Discarding spatial order by sorting pixels by color reduced the main left result to 5/24 in every seed. Shifting training targets within triplets gave 2/24. Swapping the two workspace images in each left pair gave 0/24. This establishes dependence on spatial input in this comparison. Rack extent, appearance and visible clearance can still be confounded.

**Next test.** Freeze the spatial readout before new motion and compare it with v3 and the authored clearance rule. Use a matched intervention that changes available slide independently of visible rack extent and retain the near-lip control. Keep the existing three commands and physical success test. Require repeated solvable reversals before drawing a first-choice conclusion. This experiment does not establish autonomous target discovery or justify replacing v3.

## Reproduction

The frozen v3 predictions, measured grips, scores and decisions matched the original records exactly on the three main panels. All endpoints and tables passed re-evaluation. The CPU replay preserves the original image strides. The combined regression suite passed 153 tests. All outputs reuse prior simulations. No new robot motion or confirmation access. The master Markdown is v1.9. The PDF is unchanged at v1.8.

Run in the lab environment with the recorded output archives. The fit command is write-once and is excluded from replay.

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m training.revision_internals.evaluate
python -m training.revision_internals.readout
python -m training.revision_internals.control
python -m training.revision_internals.view
python -m pytest -q -p no:cacheprovider training/revision_{internals,routing,discovery,alignment,arrival,clearance,qualification,stage2,study}/tests training/fixture_seat_evaluation/test_terminal.py
sha256sum --quiet -c reports/revision-internals-20261212/SHA256SUMS
~~~
