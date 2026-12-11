# Sealed first-pass seating on Fixtures B and C

The revised model seated 6, 7 and 9 of 16 Fixture B scenes across seeds. Joint fine-tuning seated 9 for each seed and the direct RGB ranker seated 5. On Fixture C, all three seeds selected −12 mm six times. The executed +12 mm grasp seated in all six scenes.

Three frozen training seeds chose a grasp from a common pre-pickup observation. Each scene has three executed commands. Seeds share their physical outcomes. All choices preceded execution.

B uses both lip settings, two fresh resets, all three pickup conditions on the right and free pickup on the left. Both installed stops intersect the left body in the configured CAD footprints. C uses the reserved right-side geometry, all three conditions and two fresh resets. The scene uses a fixed collider for the removable stop, positioned from the reset command.

## Fixture B

16 scenes and 48 executed branches. Blind RGB review found 11 seated, 37 missed and 0 unknown. Encoder criteria recorded 48 lifts and 48 arrivals.

| Method | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| world_model_revision | 6/16 | 7/16 | 9/16 |
| no_grip_ablation | 6/16 | 5/16 | 5/16 |
| frozen_base_head | 1/16 | 5/16 | 4/16 |
| fixed_latent_replay | 5/16 | 1/16 | 1/16 |
| joint_finetune | 9/16 | 9/16 | 9/16 |
| direct_rgb_ranker | 5/16 | 5/16 | 5/16 |

| Reference | Seated scenes |
|---|---:|
| rigid | 9/16 |
| gap_aware | 10/16 |
| constant_-12 | 5/16 |
| constant_12 | 5/16 |
| constant_32 | 1/16 |
| Best executed branch per scene | 11/16 |

The rigid RGB reference reads the lip and assumes the commanded grasp is retained. The gap-aware RGB reference also uses a hand-coded breakaway slip law. The best executed branch is a post-outcome bound.

| Side | Lip | Pickup | Reset | Seated offsets (mm) | Chosen offsets, seeds 0 / 1 / 2 (mm) |
|---|---|---|---:|---|---|
| left | far | free | 0 | 32 | 32 / 32 / 12 |
| left | far | free | 1 | none | 32 / 32 / 12 |
| left | near | free | 0 | none | -12 / -12 / -12 |
| left | near | free | 1 | -12 | -12 / -12 / -12 |
| right | far | close | 0 | none | 32 / 32 / 32 |
| right | far | close | 1 | none | 32 / 32 / 32 |
| right | far | far | 0 | 12 | 32 / 32 / 12 |
| right | far | far | 1 | 12 | 32 / 32 / 12 |
| right | far | free | 0 | 12 | 32 / 32 / 12 |
| right | far | free | 1 | 12 | 32 / 32 / 12 |
| right | near | close | 0 | 12 | -12 / 12 / -12 |
| right | near | close | 1 | none | -12 / 12 / -12 |
| right | near | far | 0 | -12 | -12 / -12 / -12 |
| right | near | far | 1 | -12 | -12 / -12 / -12 |
| right | near | free | 0 | -12 | -12 / -12 / -12 |
| right | near | free | 1 | -12 | -12 / -12 / -12 |

Maximum measured reset differences were 0 in the joint/finger vector and 0.862 mm in the RGB estimate of the tab center across matched replay starts.

| Seating AUROC by information available | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| Observed arrival | 0.808 | 0.865 | 0.885 |
| Observed lift, forecast carry | 0.794 | 0.862 | 0.919 |
| Pre-pickup forecast | 0.811 | 0.843 | 0.912 |

The table above uses physical branch labels. The primary first-pass decision additionally weights seating by predicted transport success.

| Reset-matched predicted-grip exchange | Mean absolute change in seating probability (percentage points), seeds 0 / 1 / 2 |
|---|---|
| Free and close stop | 44.7 / 23.6 / 33.2 |
| Free and far stop (sham) | 0.2 / 0.0 / 0.3 |

## Fixture C

6 scenes and 18 executed branches. Blind RGB review found 7 seated, 11 missed and 0 unknown. Encoder criteria recorded 18 lifts and 18 arrivals.

| Method | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| world_model_revision | 0/6 | 0/6 | 0/6 |
| no_grip_ablation | 6/6 | 0/6 | 0/6 |
| frozen_base_head | 1/6 | 0/6 | 0/6 |
| fixed_latent_replay | 0/6 | 1/6 | 1/6 |
| joint_finetune | 2/6 | 3/6 | 5/6 |
| direct_rgb_ranker | 0/6 | 0/6 | 0/6 |

| Reference | Seated scenes |
|---|---:|
| rigid | 0/6 |
| gap_aware | 2/6 |
| constant_-12 | 0/6 |
| constant_12 | 6/6 |
| constant_32 | 1/6 |
| Best executed branch per scene | 6/6 |

The rigid RGB reference reads the lip and assumes the commanded grasp is retained. The gap-aware RGB reference also uses a hand-coded breakaway slip law. The best executed branch is a post-outcome bound.

| Side | Lip | Pickup | Reset | Seated offsets (mm) | Chosen offsets, seeds 0 / 1 / 2 (mm) |
|---|---|---|---:|---|---|
| right | near | close | 0 | 12 | -12 / -12 / -12 |
| right | near | close | 1 | 12, 32 | -12 / -12 / -12 |
| right | near | far | 0 | 12 | -12 / -12 / -12 |
| right | near | far | 1 | 12 | -12 / -12 / -12 |
| right | near | free | 0 | 12 | -12 / -12 / -12 |
| right | near | free | 1 | 12 | -12 / -12 / -12 |

Maximum measured reset differences were 0 in the joint/finger vector and 0.947 mm in the RGB estimate of the tab center across matched replay starts.

| Seating AUROC by information available | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| Observed arrival | 0.545 | 0.545 | 0.481 |
| Observed lift, forecast carry | 0.519 | 0.545 | 0.519 |
| Pre-pickup forecast | 0.403 | 0.558 | 0.416 |

The table above uses physical branch labels. The primary first-pass decision additionally weights seating by predicted transport success.

| Reset-matched predicted-grip exchange | Mean absolute change in seating probability (percentage points), seeds 0 / 1 / 2 |
|---|---|
| Free and close stop | 54.1 / 32.3 / 64.3 |
| Free and far stop (sham) | 1.9 / 0.3 / 0.1 |

