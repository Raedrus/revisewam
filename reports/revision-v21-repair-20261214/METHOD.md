# Two repairs under the frozen ReviseWAM 2.1 actors

The [previous qualification](../revision-v21-closure-20261214/README.md) exposed different problems. The learned pre-opening correction extrapolated outside the 12 mm motion envelope on supported pickups. The wrist housing hid the tab edge on extended free grips. This study intervenes on one mechanism at a time. It preserves the [information boundary](../revision-v21-20261214/TRAINING_BOUNDARY.md), the [architecture](../../REVISEWAM_2_1_ARCHITECTURE_DESIGN.md) and all prior outcomes.

## Evidence roles

| Role | New reset groups | Assigned | Allowed use |
|---|---:|---:|---|
| Practice | 12 | 84 | CARRY optical targets and grouped cross-validation only. Seven grasps per group. |
| Optical calibration | 4 | 28 | Measure the uncertainty of each contour fit from unmasked wrist references checked against workspace images. |
| Comparison | 8 | 168 | Three fresh independent executions per matched intent. Seven intents per parent. Each pickup by rack cell has two independent parents. |
| Hand assessment | Same eight comparison groups | 56 of the 168 | Only the original arrival arm. Controlled occlusions and blackouts are transformations of those packets. |

The twelve practice groups, four calibration groups and eight assessment groups have separate identities. Group IDs partition observations and never enter the predictors. The allocator checks reset ancestry including the earlier 2,238 starts. All new roles have separate directories. Hardware was one simulated Franka in Isaac Sim, one simulator process at a time. Credits never depend on a retry. A placement prefix means the frozen P1 was allowed to proceed only through the first opening request, refusal or an earlier abort. The existing legacy sensor still controls that entry. Neither shadow reader can command the motor. There is no release or seating score.

The [initial scope](../../plans/revision-v21-repair.json) was bound before practice. The [solver and comparison](../../plans/revision-v21-repair-method.json) were specified during practice and before reading its sensor targets. The [hand protocol](../../plans/revision-v21-partial.json) preceded the separate calibration capture. The [readout rules](../../plans/revision-v21-repair-readout.json) and code were bound during acquisition, before reading calibration results or comparison outcomes. These are development records, not an externally timestamped confirmation study.

## CARRY

The existing recurrent CARRY actor uses a lift image to set its horizontal goal. The new [module](../../training/revision_v21_repair/local_worker.py) has one intervention point, the X coordinate of that goal. The recurrent and decoding weights, GRASP, P1 PLACE, cameras, physics, entry rule and reviewers stay fixed. The new motor receives no job ID, setup, rack, numerical grasp offset or outcome to choose the correction.

The [exporter](../../training/revision_v21_repair/fit.py) sends two wrist RGB exposures and five measured joint states to a reader isolated from the data tree. The reader measures signed error in millimeters against the public station coordinate using camera calibration and forward kinematics. The lift feature is the top and bottom of the orange contour. Its two coordinates use native pixel distances. Each available arrival supplies the target for correcting that arrival. A second observation just before an actual opening request supplies the additional change from arrival. A withheld release has no such target. The historical three-second frame is excluded. There is no imputation from simulation.

For each target independently the [local regression](../../training/revision_v21_repair/kernel.py) minimizes a Gaussian-weighted sum of squared errors with a unit quadratic penalty on the additional shift. At query x this gives

```text
w_i(x) = exp(−||x − x_i||² / (2 h²))
g(x)   = Σ w_i(x) y_i / (1 + Σ w_i(x))
X adjustment = original arrival calibration + g_arrival(x) + g_drift(x)
```

The zero-residual prior makes the added correction tend toward zero away from examples. Each head stays within the convex hull of zero and its observed targets. The total can still exceed the guard. The controller declines the request when its magnitude exceeds 12 mm. It never clips the answer to earn an admission. Neither the prior nor a two-coordinate input guarantees a useful prediction under occlusion.

Each head selects a bandwidth from 4, 12, 36 and 108 pixels using leave-one-parent-out absolute error. All siblings leave together. The [fit receipt](fit.json) records per-target support and all candidate errors. The errors below are for model selection on practice, so some optimism is possible. The global linear model is stronger for the second target here.

| Target | Measurements | Intents | Prior MAE | Constant MAE | Global ridge MAE | Selected local MAE |
|---|---:|---:|---:|---:|---:|---:|
| Arrival | 66 | 7 | 2.93 | 3.31 | 2.10 | 0.98 |
| Change before opening | 24 | 4 | 0.98 | 1.06 | 0.49 | 0.55 |

Both heads selected 12 pixels, independently. The [worker replay](worker-check.json) compared identical sensor inputs on three recorded practice prefixes. All 762 GRASP and 321 PLACE outputs matched bit for bit. CARRY changed all 354 predictions. The replay tests what the code changes under identical inputs. During actual execution a different CARRY endpoint can naturally change later observations and P1 actions.

The actual comparison runs the arrival-only prior, the previous center-trained correction and the local one. Only matched triplets with all three usable observations contribute to paired alignment error. All attempts remain in coverage and refusal rates. A lost or unknown previous win cannot earn retention. Replayed constant and ridge alternatives assess the guard on the same lift images. They cannot establish what another executed trajectory would do.

## Partial visibility

The [geometry code](../../training/revision_v21_repair/contour.py) uses a public nominal tab outline with two unknown corner trims. It fits translation, orientation and trims to a wrist silhouette, with a workspace containment check. A convex object's visible projection can end where an occluder begins. Treating each visible limit as the physical end of the tab then biases the fit. The new solver clips the projected edges of each proposed shape to the visible half-plane before comparing them to the wrist image. The complete-outline ablation uses exactly the same optimizer without this clipping step. H2 is the existing learned control.

The solver rejects insufficient foreground, disagreement with the other view, unstable translation, inconsistent good solutions or a pose at the fit boundary. It projects out rotation and trim effects in the local translation sensitivity check. There is no hard-coded grasp correction or assumed hidden tab endpoint. This design does assume a horizontal occluding edge, calibrated cameras, a convex tab with the specified public dimensions, and the current color-based segmentation.

The [separate calibration](optical-uncertainty.json) uses each parent's largest difference from a measurable, unmasked ordinary wrist fit with a workspace veto. Only four parent scores are available. The higher empirical 90th percentile is therefore the maximum, 3.15 mm for censored fits and 0.74 mm for complete fits. The two methods can abstain on different examples. These margins have no statistical coverage guarantee. The same 10 mm radial limit, jaw and height checks apply to both. Uncertainty crossing the limit causes abstention.

The isolated [reader](../../training/revision_v21_repair/optics_worker.py) receives only wrist and workspace RGB and the five measured joint samples. The stress test covers the top 20% and 35% of originally clear tab silhouettes with a neutral horizontal band. The reader receives no mask argument, coverage percentage or unobstructed reference. No predicted center earns credit if its call was unknown. Reference measurements come from the original unmasked views after the prediction lock. The test generator knows the silhouette extent, which makes this a controlled image stress test. It cannot demonstrate recovery under arbitrary real occlusion.

Actual clipped cases stay separate. The existing optical reference cannot supply absolute pose there. The post-lock audit checks predicted outlines in the withheld oblique view, including a control replacing the center with another parent's estimate from the same rack. Projection agreement can rule out some errors but cannot uniquely identify a hidden 3D pose. No shadow call in this study permits PLACE, and no image inspection result, experiment label or simulator grade is used for fitting or deployment.
