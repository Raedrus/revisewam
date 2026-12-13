# The +12-only win and released +32 miss recurred

[Master §21.21](../../REVISEWAM_ARCHITECTURE_MASTER.md#s21-21) · [Plan fixed before acquisition](../../plans/revision-io-repeat.md) · [Sensor boundaries and replay](replay.md) · [Results](results.json)

**12 December 2026 · Isaac Sim development replication.** On the same right IO rack with a close pickup stop, the earlier failure recurred on **3 of 12 new resets** across the original range. It appeared in both halves of the schedule. On four separate starts very close to the original incident, +32 still missed three times, but +12 also failed each time. These two groups answer different questions and remain separate.

## Which command actually worked?

| Seated commands | Original range | Near the incident |
|---|---:|---:|
| +12 alone | 3 | 0 |
| +32 alone | 5 | 1 |
| Both +12 and +32 | 1 | 0 |
| None | 3 | 3 |
| Total starts | 12 | 4 |

All 48 forced branches arrived, and −12 never seated. The robot released +32 on every start. Six of those releases failed in the original range, including three where a better grasp was available. All six failed both the footprint and flushness checks. The three nearby misses had those two failures as well. There was no partial seat. The nine broad starts with at least one winning grasp include five where changing the policy to always choose +12 would lose the only success.

The primary event required all three commands to arrive, +12 to be the sole seat, and +32 to release and fail. Resets 3, 6 and 10 met this definition and reproduced the more specific physical signature. The tab lay partly outside the allowed footprint and failed to settle flat. In all three, the gripper had cleared the part, the keyed end was oriented correctly and the part was stationary. Height spread is the measured difference between the highest and lowest bottom corners after withdrawal and 45 settlement ticks. The fixed tolerance is 1.5 mm.

| Broad reset | +12 settled view | +32 settled view | +32 bottom height spread |
|---|---|---|---:|
| 3 | [Seated](../../outputs/revision-io-repeat-20261212-v1/scoring/5a994c9f9715c37cec38/settled-outcome.png) | [Miss](../../outputs/revision-io-repeat-20261212-v1/scoring/983f657dc2e41ae67079/settled-outcome.png) | 6.051 mm |
| 6 | [Seated](../../outputs/revision-io-repeat-20261212-v1/scoring/fcc4e68182babd0502d5/settled-outcome.png) | [Miss](../../outputs/revision-io-repeat-20261212-v1/scoring/f479009ba11741ad8c2d/settled-outcome.png) | 6.049 mm |
| 10 | [Seated](../../outputs/revision-io-repeat-20261212-v1/scoring/d4f0ddf048c6b089aab7/settled-outcome.png) | [Miss](../../outputs/revision-io-repeat-20261212-v1/scoring/5bd6e56584fc54c367a9/settled-outcome.png) | 6.080 mm |

[Each reset](resets.csv) · [All executions and terminal checks](executions.csv) · [All rankings](choices.csv)

## Did the model have the information to avoid it?

Both deployed v3 and the prior forecast with the revised scorer selected +32 on all 16 starts in all three seeds. That choice seated on 6/12 broad starts and 1/4 nearby starts. Every seed used the same physical executions.

Supplying the revised scorer with the actual arrival grips of all three alternatives still selected +32 every time. On the three broad repeats it assigned the failed +32 scores of 0.994–1.000 and the seated +12 scores of 0.068–0.153. These are uncalibrated model outputs. This diagnostic uses observations acquired after pickup. The pre-pickup rankings were already sealed.

To check the reader separately, we compared only the twelve broad +32 releases. Six seated and six failed. For each observation, we examined whether the closest other reset in the same representation had the same outcome. The test used Euclidean distance and no learned probe.

| Arrival representation | Misses matched | Seats matched | Total |
|---|---:|---:|---:|
| Wrist RGB crop | 2/6 | 4/6 | 6/12 |
| Four finger samples | 2/6 | 1/6 | 3/12 |
| Four-value grip code, seed 0 | 3/6 | 4/6 | 7/12 |
| Four-value grip code, seed 1 | 4/6 | 4/6 | 8/12 |
| Four-value grip code, seed 2 | 3/6 | 4/6 | 7/12 |

The ranking error is repeatable. The small [neighbor comparison](neighbors.csv) leaves open whether the reader omits relevant information, the scorer misuses it, or later motion and settling change the outcome. A more accurate forecast of the same observed code alone would still reproduce the wrong ranking on these three starts.

**Decision.** Keep the models and skills frozen. The next diagnostic is to compare the recorded +32 seats and misses through arrival, descent and release using wrist images and joint histories. Identify when observable differences first appear before proposing any learned revision. A cue seen only after pickup cannot support a first-choice claim without separate evidence that it is predictable earlier.

## Verification

The original incident was excluded. Twelve resets used independent draws across the original ±2 mm, ±3 mm and ±4° ranges. Four local draws used ±0.15 mm, ±0.40 mm and ±0.40° around the incident's prescribed start. The sample is too small for a deployment failure-rate estimate.

No training, tuning, model promotion or motor change took place. [Anonymous replay](isolated.json) reproduced the scores from two start images and nine joint readings with fixed calibration. [Arrival replay](arrival.json) independently reproduced all 48 seed-by-start measured-grip rankings with the pre-pickup nest, wrist RGB and four pairs of finger readings. All 12,694 PLACE commands replayed exactly. Simulator state served only scene setup, integrity checks and terminal evaluation. The combined suite passed 207 tests. Confirmation cohorts and the PDF stayed unchanged.

[Code](../../training/revision_io_repeat/) · [Prior study](../revision-forecast-20261212/README.md) · [Checksums](SHA256SUMS)
