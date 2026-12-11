# Milestone 2 · Fixture C frozen baseline

Confirmation used six independent reset blocks crossed with free, close and far pickup on the archived right/near Fixture C geometry. The adaptation train, adaptation development and locked test splits remain reserved. All 54 terminal verdicts were independently recomputed from their sealed USD bounds and PhysX receipts. Inference used frozen checkpoints.

**Physical gate passed**. 14/18 scenes had a seated branch. 54/54 branches lifted and arrived. PhysX recorded 1 partial seats.

## Precommitted repeatability gate

In a qualifying close-stop reset, both +12 mm and +32 mm must lift and arrive, +12 mm must seat, +32 mm must miss, and the model must pick +32 mm. At least two independent resets in each of at least two seeds are required.

**Repeatability gate failed**. Forecast qualifying seeds []. Seeds with repeatable persistence after substituting observed grip [].

| Reset | PhysX verdicts −12 / +12 / +32 | Forecast choices by seed | Observed-grip choices by seed |
|---|---|---|---|
| 0 | failed / failed / failed | +32 / +32 / +32 | +32 / +32 / +32 |
| 1 | failed / failed / seated | +32 / +32 / +32 | +32 / +32 / +32 |
| 2 | failed / failed / failed | +32 / +32 / +32 | +32 / +32 / +32 |
| 3 | failed / failed / failed | +32 / +32 / +32 | +32 / +32 / +32 |
| 4 | failed / failed / seated | +32 / +32 / +32 | +32 / +32 / +32 |
| 5 | failed / failed / failed | +32 / +32 / +32 | +32 / +32 / +32 |

## Branch metrics and first-pass seating

| Method | Input point | Ranking | Seats by seed | AUROC by seed | Brier by seed |
|---|---|---|---|---|---|
| no_grip_ablation | forecast | weighted | 12 / 1 / 1 | 0.766 / 0.460 / 0.508 | 0.222 / 0.222 / 0.225 |
| no_grip_ablation | forecast | seat | 2 / 1 / 2 | 0.516 / 0.169 / 0.571 | 0.240 / 0.242 / 0.246 |
| frozen_base_head | forecast | weighted | 2 / 1 / 1 | 0.540 / 0.502 / 0.513 | 0.229 / 0.221 / 0.230 |
| frozen_base_head | forecast | seat | 2 / 1 / 2 | 0.552 / 0.506 / 0.576 | 0.251 / 0.241 / 0.253 |
| fixed_latent_replay | forecast | weighted | 1 / 2 / 2 | 0.433 / 0.525 / 0.515 | 0.229 / 0.234 / 0.266 |
| fixed_latent_replay | forecast | seat | 1 / 2 / 2 | 0.437 / 0.532 / 0.521 | 0.238 / 0.244 / 0.282 |
| joint_finetune | forecast | weighted | 1 / 3 / 14 | 0.320 / 0.480 / 0.894 | 0.526 / 0.426 / 0.422 |
| joint_finetune | forecast | seat | 1 / 1 / 1 | 0.342 / 0.427 / 0.340 | 0.576 / 0.475 / 0.478 |
| direct_rgb_ranker | forecast | weighted | 1 / 1 / 1 | 0.356 / 0.340 / 0.432 | 0.523 / 0.465 / 0.320 |
| direct_rgb_ranker | forecast | seat | 1 / 1 / 1 | 0.356 / 0.340 / 0.432 | 0.523 / 0.465 / 0.320 |
| original | forecast | weighted | 1 / 1 / 1 | 0.330 / 0.344 / 0.354 | 0.515 / 0.483 / 0.602 |
| original | forecast | seat | 1 / 1 / 1 | 0.330 / 0.333 / 0.354 | 0.604 / 0.563 / 0.704 |
| rvq-v3 | forecast | weighted | 14 / 14 / 14 | 0.976 / 0.897 / 0.891 | 0.077 / 0.087 / 0.078 |
| rvq-v3 | forecast | seat | 14 / 14 / 14 | 0.976 / 0.897 / 0.891 | 0.088 / 0.086 / 0.089 |
| rvq-v2 | forecast | weighted | 8 / 3 / 14 | 0.863 / 0.544 / 0.988 | 0.270 / 0.271 / 0.065 |
| rvq-v2 | forecast | seat | 8 / 3 / 14 | 0.863 / 0.544 / 0.988 | 0.269 / 0.270 / 0.069 |
| original | observed_arrival | weighted | 1 / 1 / 1 | 0.328 / 0.326 / 0.335 | 0.480 / 0.484 / 0.596 |
| original | observed_arrival | seat | 1 / 1 / 1 | 0.326 / 0.326 / 0.328 | 0.567 / 0.566 / 0.697 |
| rvq-v3 | observed_arrival | weighted | 14 / 14 / 14 | 0.923 / 0.889 / 0.933 | 0.078 / 0.089 / 0.078 |
| rvq-v3 | observed_arrival | seat | 14 / 14 / 14 | 0.923 / 0.889 / 0.916 | 0.089 / 0.089 / 0.089 |
| rvq-v2 | observed_arrival | weighted | 14 / 1 / 14 | 0.962 / 0.515 / 0.991 | 0.263 / 0.271 / 0.042 |
| rvq-v2 | observed_arrival | seat | 14 / 1 / 14 | 0.962 / 0.515 / 0.991 | 0.261 / 0.270 / 0.040 |
| constant_-12 | fixed or RGB rule | one-hot | 1 | 0.315 | 0.574 |
| constant_12 | fixed or RGB rule | one-hot | 12 | 0.823 | 0.167 |
| constant_32 | fixed or RGB rule | one-hot | 2 | 0.362 | 0.537 |
| rigid | fixed or RGB rule | one-hot | 1 | 0.315 | 0.574 |
| gap_aware | fixed or RGB rule | one-hot | 1 | 0.315 | 0.574 |

+12 mm missed 2 oracle-solvable scenes. This measures the room to improve over the fixed command. Observed-grip weighting retains pre-pickup transport probabilities.

The precommitted miss did not replicate at the required frequency. Keep the reserved splits sealed.

Training runs performed during this milestone baseline = 0.
[Full results and receipts index](fixture_c.json) · [Precommit](../precommit.json)
