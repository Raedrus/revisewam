# Which part of the grip decision failed?

[Master §21.17](../../REVISEWAM_ARCHITECTURE_MASTER.md#s21-17) · [Experiment plan](../../plans/revision-grip.md) · [Diagnostic plan](../../plans/revision-grip-probes.md) · [Results](results.json) · [Commands](executions.csv) · [Choices](choices.csv)

**Decision on 12 December 2026 — retain the reader and scorer.** The four-value reader separated the −12 and +12 holds. Two seeds consistently preferred the stalled +12 grasp when the scorer saw measured grips. Only one of the three new near-lip resets had a successful alternative. That one reproduced the historical error. The requirement for two informative resets including the last remains unmet.

## What actually happened

The original left near-lip incident had only one winner, −12 mm. Three new matched blocks sampled a small neighborhood around that incident. Each included the original left near and far lips and a pair of right guide controls. We sealed all pre-pickup rankings before motion. Each of the three commands ran once per start. The models share those outcomes.

| Block | Near −12 | Near +12 | Near +32 | Far winner | Right IO / OI winners |
|---|---|---|---|---|---|
| 1 | Released, missed | Stalled | Stalled | None | +12 / −12 |
| 2 | Released, missed | Stalled | Stalled | None | +12 / −12 |
| 3 | Seated | Stalled | Stalled | None | +12 / −12 |

All 36 simulator branches arrived. The terminal test recorded seven seats, one partial seat and 28 failures. The partial seat counted as a miss. On the first two near resets −12 released but the part failed footprint and flushness checks. In the third, −12 seated while +12 stalled and withheld release. These are local tests selected around an earlier event. They cannot estimate the failure rate in ordinary operation.

**Inspect the third pair.** These are original simulator frames. The wrist frame comes immediately before PLACE. The settled view is evaluation-only.

| Grasp | Wrist at arrival | After withdrawal |
|---|---|---|
| −12 mm | [Wrist](../../outputs/revision-grip-20261212-v1/trials/6791c3f8240082b8d3af/arrival-wrist.png) | [Seated](../../outputs/revision-grip-20261212-v1/scoring/6791c3f8240082b8d3af/settled-outcome.png) |
| +12 mm | [Wrist](../../outputs/revision-grip-20261212-v1/trials/8605be5603fd257e1d8f/arrival-wrist.png) | [Release withheld](../../outputs/revision-grip-20261212-v1/scoring/8605be5603fd257e1d8f/settled-outcome.png) |

### First choices

| Source of the grip or score | Seats out of 12, seeds 0 / 1 / 2 |
|---|---|
| Deployed v3 | 7 / 7 / 7 |
| DINOv2 patches with linear predictor | 7 / 7 / 7 |
| DINOv2 features with neural predictor and early pooling | 6 / 7 / 6 |
| Spatial RGB with linear predictor | 6 / 7 / 6 |
| Original structured student | 7 / 7 / 7 |
| Direct with auxiliary grip supervision | 4 / 7 / 7 |
| Direct only | 4 / 4 / 4 |
| Measured arrival grip substituted in hindsight | 6 / 7 / 6 |

Both v3 and the patch predictor reached every available win. The substitution evaluates what the existing scorer would choose with a perfect forecast of its own reader. The reader can still omit information. An imperfect forecast can accidentally compensate for a scoring error.

## Which evidence changed the ranking?

[Cross-reset matches](neighbors.csv) · [Hand and nest substitutions](substitutions.csv) · [Scorer comparisons](diagnostics.csv) · [Historical validation](history.csv)

- **Reader.** Within each layout, match every −12 and +12 arrival to the closest code in another reset. On the near lip all six matched the corresponding command in each seed. This demonstrates coarse separation. It cannot establish that the code distinguishes success from failure under the same command.
- **Hand inputs.** At fixed near nest, swapping only the two wrist images reversed the raw score ordering in all nine seed/reset comparisons. Swapping only the finger readings reversed none. These artificial swaps test model reliance and may produce inconsistent observations.
- **Scorer.** Seeds 0 and 2 preferred +12 over −12 on every near reset, both before and after multiplying by transport. Seed 1 preferred −12 throughout. On the solvable third block, the weighted margins for −12 over +12 were −0.00055, +0.04277 and −0.01583. Seed 0 was close to a tie. For +12, the seat output before transport was 0.996, 0.946 and 0.995 even though the robot stalled. These outputs are not calibrated probabilities.
- **Destination.** At fixed left hand readings, changing just the near nest to the far nest made +32 the top raw choice in every seed and reset. None of the far starts was solvable. On the right, exchanging only the IO/OI nest reversed the preferred action for all seeds and resets, matching the actual guide reversals. The scorer uses fixture information.
- **Separate readouts.** Two archived residual scorer corrections and nine fixed hand-by-fixture kernel regressions used the original 224 TRAIN labels. None recovered the one solvable near start in all three seeds. The wider correction gave the right weighted decision in two seeds. In seed 0 its raw ordering still favored +12. Using DINOv2 for arrival wrist features with finger history recovered no near win under any of the three fixture representations. Historical Brier loss was 0.02305 for v3 and 0.02404 for the separate old-code kernel. These are session-weighted averages on 96 previously examined placements. No fresh label was used to fit a readout.

## What was missing from placement practice?

[Left practice](practice.csv) · [Distances and fixed-nest scores](distance.csv) · [All 224 TRAIN holds](all-practice.csv) · [Full-archive comparison](all-distance.csv)

The following comparison is exploratory. We applied the existing calibrated wrist estimator to the historical and new recordings. It estimates longitudinal offset in the fingers. The commanded grasp and the actual hold can differ.

| Near-lip command | 48 old left practices, same command | Three fresh delivered holds | Smallest absolute distance to any of the 224 TRAIN offsets, range across resets |
|---|---|---|---|
| −12 mm | −11.93 to −11.51 mm | −21.67 to −20.16 mm | 4.57–6.08 mm |
| +12 mm | +12.13 to +12.80 mm | +1.92 to +2.68 mm | 9.15–9.91 mm |

No old TRAIN practice had an estimated offset between −11.39 and +11.83 mm. Every fresh −12/+12 grip code was farther from its nearest training code than any training example was from its closest example in another session, separately within each seed. The new near nest embedding also exceeded the corresponding left-practice reference in every seed. The 48 left practices were all on Fixture A. Both grip and destination differed from training.

Keeping each new near nest fixed, we substituted the 16 earlier left practice grips for each nominal command. For +12, the median old-grip logit averaged across resets was −5.09, −5.76 and −5.02 by seed. The actual new +12 grips averaged +5.40, +1.88 and +5.15. These are synthetic scorer queries. They show how an unfamiliar delivered grip can reverse the assessment, without identifying whether the representation or the learned decision boundary caused the failure.

## Recommended next test

Keep the reader and motors frozen. First qualify physical placement practice with the same near nest at the two delivered hold ranges, using preparation independent of the pre-pickup forecast. Include the original familiar holds on that nest and the same new holds on the familiar fixture. This separates changed grip from changed destination. Use disjoint preparation sessions and the original seating test. Require repeated solvable contrasts before fitting any correction. If qualified, compare an isolated scoring head over the existing four values against a matched head with one extra learned hand measurement. Preserve all failed sets and the right-side guide reversals. A new measurement is warranted only if it improves beyond the old-code control and transfers to a pre-pickup choice.

## Evidence and replay

[Locked plan](../../outputs/revision-grip-20261212-v1/precommit.json) · [Predictions](../../outputs/revision-grip-20261212-v1/extra.json) · [Closure](../../outputs/revision-grip-20261212-v1/closed.json) · [Code](../../training/revision_grip/) · [Parent hashes](parent-v1.10.sha256)

The old linear predictors were reconstructed from the same 144 TRAIN pickups. The two DINOv2 paths, the RGB readout and original choices replayed before the first command. All 5,850 PLACE commands replayed with zero maximum absolute difference. Terminal grades were independently reconstructed. Simulator pose was logged for evaluation only. The deployed models, motor routines and reserved cohorts stayed unchanged. The combined suite passed 165 tests.

Recheck without simulator motion using the lab environment and pinned local model cache.

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 XFORMERS_DISABLED=1
python -m training.revision_grip.study audit
python -m training.revision_grip.check
python -m training.revision_grip.probe
python -m training.revision_grip.support
python -m training.revision_grip.coverage
python -m pytest -q -p no:cacheprovider training/revision_{grip,encoders,internals,routing,discovery,alignment,arrival,clearance,qualification,stage2,study}/tests training/fixture_seat_evaluation/test_terminal.py
sha256sum --quiet -c reports/revision-grip-20261212/SHA256SUMS
~~~
