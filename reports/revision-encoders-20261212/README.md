# Which visual information helps the robot choose a grasp?

[Master §21.16](../../REVISEWAM_ARCHITECTURE_MASTER.md#s21-16) · [Comparison plan](../../plans/revision-encoders.md) · [Summary table](summary.csv) · [Per-panel results](metrics.csv) · [Every choice](choices.csv) · [Decision](decision.json)

**12 December 2026 · Development replay.** Frozen DINOv2 patches and a linear predictor selected every available winner in the archive. A neural forecaster using averaged DINOv2 patches predicted the change in grip much more accurately. It also lost one earlier success in two seeds. Neither passed the full comparison. Keep v3 unchanged.

## What did the study test?

The previous [internal audit](../revision-internals-20261212/README.md) showed that spatial RGB pixels could predict the effect of restricted travel better than a linear readout of the trained workspace embedding. We separated two questions.

1. **Does pretraining help?** We replaced RGB pixels with frozen patch features, keeping the same linear fitting rule. We also used an untrained transformer of identical architecture and checked the global mean and class token of the pretrained encoder.
2. **Does the full spatial grid need to survive through GRASP?** We trained a new forecaster with a 16 × 16 workspace grid that interacts with the command, robot state, wrist features and frozen base representation. Its control averages the grid before this interaction and broadcasts the mean. Each pair shares initial tensors, optimization, batch order and parameter count. Pooling after DINOv2 still allows the transformer to encode spatial information internally.

The 84 starts reuse 252 previous Isaac Sim executions. Each method picked one of −12, +12 and +32 mm using pre-pickup observations and the same predicted transport probabilities. Terminal grades were read from the corresponding executed branches. No command seated on 27 starts. First-choice counts have a ceiling of 57 on this archive. The three seeds share the executions. These data have previous model-development history.

## Results

Each triple lists successful first choices out of 84 for seeds 0, 1 and 2. Grip error is mean squared error on the 36 original development pickups. Change error is measured separately on the 12 paired left-rack resets. The percentage is the reduction in squared error of the predicted grip difference relative to predicting zero change. Higher is better.

| Forecast | First choices | Grip error ↓ | Reduction in change error ↑ |
|---|---|---:|---:|
| Frozen v3 | 52 / 52 / 52 | 0.00388 | 0.6% |
| Prior matched standard | 52 / 52 / 52 | 0.00297 | 1.3% |
| RGB grid, linear | 56 / 57 / 56 | 0.00402 | 69.0% |
| Random transformer patches, linear | 52 / 52 / 52 | 0.00949 | 48.6% |
| **DINOv2 patches, linear** | **57 / 57 / 57** | 0.01236 | 56.9% |
| DINOv2 mean, linear | 56 / 57 / 56 | 0.00643 | 75.5% |
| DINOv2 class token, linear | 57 / 56 / 57 | 0.00418 | 41.3% |
| RGB, neural with early pooling | 52 / 52 / 56 | 0.00838 | 31.8% |
| RGB, neural with spatial GRASP | 52 / 52 / 52 | 0.00780 | 9.0% |
| **DINOv2, neural with early pooling** | **56 / 57 / 56** | **0.00289** | **96.4%** |
| DINOv2, neural with spatial GRASP | 54 / 56 / 55 | 0.00414 | 91.0% |

**Where the five extra successes came from.** The patch predictor recovered two alignment misses, one local miss and two earlier coverage misses in every seed. It retained all 52 previous successes. On alignment, swapping long and short workspace inputs at fixed command, transport and nest took it from 7/24 to 0/24. Untrained patches stayed at 5/24 before and after swapping. This supports an effect of pretrained visual features under the tested readout. We cannot tell whether the transferred feature represents clearance, a correlated visual cue or both.

**Where prediction and action diverged.** On alignment, the actual grip changed by 2.287 learned units on average. The deployed forecast changed by 0.016, the patch linear forecast by 0.813 and the neural forecast with pooled DINOv2 features by 2.175. The last model also reduced change error by 96.1% on the separate three local pairs. The strongest predictor of grip change and the strongest first-choice result came from different models.

**Why keep v3?** The [predeclared screen](../../plans/revision-encoders.md) required better transfer than RGB in at least two seeds, archive MSE within 10% of RGB, retention of panel counts and no lost v3 success anywhere. The patch predictor missed both forecasting requirements. The pooled DINOv2 neural model missed only the individual retention requirement. Keeping the full grid through GRASP failed to improve first choices over early pooling for either input family. This limits the claim to the tested implementation. No model was promoted and no criterion was relaxed.

## Why did better forecasting lose a successful choice?

[Individual substitutions](failure.csv) · [Follow-up design](../../plans/revision-encoder-stability.md) · [Session deletions](deletions.csv)

On one left near-lip start, only −12 mm seated. The frozen v3 choice was correct. The neural forecaster with pooled DINOv2 features picked +12 in seeds 0 and 2. We kept the destination and transport scores fixed and substituted each recorded arrival grip for its forecast. The margin below is the weighted score for −12 minus the strongest alternative. Negative values favor a failed grasp.

| Input to the frozen scorer | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| Original v3 forecast | +0.88319 | +0.87138 | +0.87914 |
| Pooled DINOv2 neural forecast | −0.87824 | +0.87024 | −0.85913 |
| Replace the −12 grip only | −0.00024 | +0.87066 | −0.07708 |
| Replace all grips with observed codes | −0.00056 | +0.24908 | −0.08169 |

The −12 forecast error amplified the loss. Even exact agreement with the reader would still rank the failed +12 grasp first in two seeds. The seating logits alone have the same wrong ordering in those seeds. This implicates the combined reader and scorer on one start. It cannot isolate which component is deficient or demonstrate that a new grip variable is necessary.

**Sensitivity.** We independently reconstructed both linear fits using centered Gram matrices and left out each of eight pickup training sessions in turn. Every refit retained its full-data success count. The DINOv2 patch predictor changed one choice across all deletions on a start with no winner. This checks reliance on individual readout sessions. It does not test new scenes or remove those sessions from the original frozen teacher's training history.

## Next discriminating test

Use the existing near-lip setup for a separate, predeclared replication. Include the far lip and the successful guide reversals as controls. Freeze the two DINOv2 candidates, RGB and v3 before new motion. Keep all three grasps and the same terminal test. Check whether the measured-grip substitution repeatedly misranks a successful −12 against a failed +12 on matched resets. Require a solvable contrast in at least two of three pairs including the last. Count every failed set. A repeat would justify investigating the existing reader and scorer together before another encoder change. If the ordering holds with measured grips, focus on predicting the −12 grip. Preserve the current evaluation gates either way.

## Implementation and reproducibility

- [Feature extraction](../../training/revision_encoders/features.py) uses the cached DINOv2 ViT-S/14 checkpoint with 22,056,576 frozen parameters. The 128 × 128 production crop is resized to 224 × 224 for ViT input. The last normalized patch grid contains 256 × 384 values. RGB average pooling produces 256 × 3. All linear fits use the same ridge penalty, training-only centering and scaling, and 24 examples per command and goal. The untrained transformer uses one fixed initialization.
- [Training](../../training/revision_encoders/fit.py) used 144 historical pickups, 45 epochs and 360 AdamW updates for each of 12 neural copies. RGB has 297,044 trainable parameters and DINOv2 has 303,140. The backbone stayed frozen. Average optimizer time per fit was 2.20–2.29 seconds on the local GPU, excluding feature extraction, I/O and assessment. Parameter count and pretraining exposure differ across families. Both neural arms include the original auxiliary losses. The linear readouts estimate only the arrival target and have separate command and goal cells.
- [Replay](../../training/revision_encoders/evaluate.py) reproduced the original v3 and RGB choices. [Independent checks](../../training/revision_encoders/check.py) validated 3,420 recorded model comparisons including swaps and 4,536 [sensitivity comparisons](../../training/revision_encoders/stability.py). We reran evaluation from saved endpoints and reproduced the tables. The combined regression suite passed 160 tests. The [protocol](../../outputs/revision-encoders-20261212-v1/protocol.json) pins local source and weight hashes. Training outputs are write-once. No held-back confirmation cohort was opened.
- The [previous Markdown hashes](parent-v1.9.sha256) point to the preserved v1.9 edition. Only the master Markdown advances. The PDF stays at v1.8.

Recheck from the project root with the lab environment, recorded outputs and pinned local model cache.

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 XFORMERS_DISABLED=1
python -m training.revision_encoders.evaluate
python -m training.revision_encoders.stability
python -m training.revision_encoders.check
python -m pytest -q -p no:cacheprovider training/revision_{encoders,internals,routing,discovery,alignment,arrival,clearance,qualification,stage2,study}/tests training/fixture_seat_evaluation/test_terminal.py
sha256sum --quiet -c reports/revision-encoders-20261212/SHA256SUMS
~~~
