# Phase 2A · What can ReviseWAM recover from Pool A?

**13 December 2026 · Frozen development audit · RQ3**

**Decision.** Keep the old archive and the current model. None of 14 measurements exposed a reliable extra distinction that this audit could predict before pickup beyond the existing reader. Pitch is worth investigating as a physical effect. The evidence is insufficient to design a pitch-dependent rack, assign pitch as a learning target, or justify a full replacement archive.

[Method and gates](../../plans/revision-pool-a-audit.md) · [Implementation](../../training/revision_pool_a_audit/README.md) · [Decision by measurement](decision.json) · [Checksums](SHA256SUMS)

![Development error reduction with and without matching the stop, and pitch against depth](observability.png)

## What changed our interpretation

On all 180 queries the nearest earlier pickup in frozen DINOv2 start features had the same stop condition. The raw RGB grid gave the same result. Neither search received a stop label. The search matched public grasp offset and destination, then compared only start images across sessions. The stop identity was checked after retrieval.

This matters because the first reference mean mixes close, far and free pickups. A method can improve on that mean simply by recognizing the preparation. In the second comparison the reference mean and donor set also matched the stop. This is a diagnostic control using recorded group membership. It is unavailable to the deployed policy. The one-neighbor start predictions stayed the same, while the mean became much more competitive.

For example, mean absolute finger-opening error on development was **0.0923 mm** using the command and destination mean. Start-image retrieval reduced it to **0.0521 mm**. Once we also matched the stop, the reference mean achieved **0.0345 mm**. The apparent 43.5% improvement became a 51.3% increase in error.

## Four questions

### 1. Is there measurable variation?

Yes. Within command and destination, development standard deviation was 0.114 mm for finger opening and 0.0131 mm for signed finger asymmetry. Within the same stop these fell to 0.0355 and 0.00288 mm. The latter is comparable to the median four-tick range of 0.00310 mm. A tick range is a short-time stability check, not an independent sensor noise estimate. A close/free pair differed by a median 0.210 mm in opening, versus 0.0077 mm for far/free pairs.

We also measured the reader's actual 128-square wrist crop, the full spatial appearance of that crop and the high-resolution wrist silhouette. The full view supplies diagnostics outside the existing reader's crop. A difference visible only there would first warrant checking the observation boundary.

**Clipping is systematic.** The housing obscures an end in the +32 far and free conditions. The image boundary truncates the −12 close condition. These account for 60 of 180 views. No pose was admitted from those rows. The remaining 120 include 96 TRAIN and 24 development views. All 60 +12 views were usable. Only +12 had all three stop settings visible. All 180 records remain in the finger, crop and appearance comparisons. The measurement file retains rejected estimates with explicit flags for audit.

[Measurements](measurements.csv) · [Variation and perturbation checks](variation.csv) · [Synthetic camera checks](checks.json)

### 2. What could the starting observations predict?

Each entry below is the percentage reduction in absolute error against the corresponding reference mean on the two development sessions. Larger is better. For raw images and feature vectors the error is per-example root mean square difference. Results are diagnostic comparisons of fixed nearest neighbors. The aggregate pass also requires grouped training-session checks and three-neighbor sensitivity.

| Observable | Command + destination | Also match stop | Development count |
|---|---:|---:|---:|
| Finger opening | +43.5% | −51.3% | 36 |
| Signed finger difference | +73.9% | −9.1% | 36 |
| Crop center | +21.0% | +18.5% | 36 |
| Crop skew | −29.0% | −17.9% | 36 |
| Visible area | +95.5% | −53.9% | 36 |
| Visible height | +95.5% | −41.5% | 36 |
| Longitudinal offset | +97.2% | −25.2% | 24 |
| Lateral offset | +11.2% | +4.0% | 24 |
| Depth | +54.1% | −68.1% | 24 |
| Yaw | −74.3% | −51.1% | 24 |
| Pitch | +45.9% | −36.7% | 24 |
| Roll | −7.9% | −16.3% | 24 |
| Arrival crop RGB | +42.7% | −19.9% | 36 |
| Arrival crop DINOv2 patches | −1.3% | −24.3% | 36 |

Eight measurements passed the broad predictability criterion on their available rows. Zero passed within the same stop. Crop center and lateral offset looked promising on pooled development alone, but each failed grouped TRAIN and one development session. Raw RGB retrieval also produced no qualifying candidate in the exploratory sensitivity check.

[Per-query errors](errors.csv) · [Splits, sessions and cells](retrieval.csv) · [Screen](screen.csv) · [Donor identities](neighbor-identity.csv) · [RGB sensitivity](rgb-sensitivity.csv)

### 3. Did the incumbent reader discard a useful detail?

There is no qualified example here. Using an observed four-dimensional v3 code to retrieve an earlier arrival gave finger-opening errors of 0.0305, 0.0473 and 0.0381 mm across seeds, compared with 0.0521 mm from the start. For pitch the observed-code errors were 0.165°, 0.202° and 0.191°, versus 0.300° from the start on the 24 usable development views. The existing code carries information about both. It is measured after carry and never supplied to the pre-pickup path.

For each seed we subtracted a v3-neighbor estimate of each measurement and asked if starting images predict the remainder. We excluded the entire query session, including when constructing residuals for reference examples. No measurement passed the residual criterion for even one seed across both controls. Retrieval error can reflect a poor distance metric or limited examples. This screen cannot prove that the existing reader is sufficient, that a nonlinear predictor cannot help, or that the four-dimensional code encodes a particular angle.

**Separate redundancy finding.** In the earlier two-coordinate DINOv2 redesign, absolute correlation after subtracting command/destination means on development was 0.993, 0.949 and 0.997 for coupled Track A. The corresponding detached values were 0.300, 0.037 and 0.494. Coupled Track B gave 0.740, 0.418 and 0.919. The two Track A coordinates were nearly redundant by this measure. This is a property of the experimental residual, separate from v3's original code. It does not establish why placement scoring failed. [Full train, development and matched-triplet correlations](redundancy.csv)

### 4. Could the difference matter physically?

The calibrated wrist inversion estimates the pose of a nominal chamfered tab from the visible silhouette. On the usable development views, a one-axis rotation about a fixed tab center implies the following illustrative motion at the end or edge.

| Estimate | Lever arm | 90th percentile absolute displacement | Synthetic 90th percentile angular error |
|---|---:|---:|---:|
| Pitch | 45 mm | 1.60 mm vertically | 0.214° |
| Yaw | 45 mm | 0.40 mm laterally | 0.078° |
| Roll | 12 mm | 0.079 mm vertically | 0.347° |

The 90 synthetic masks test numerical recovery under idealized calibration. They do not validate the actual pose of the archived tab. The 90th percentile absolute pitch change under a stricter color mask was 0.113° on development. Lift and arrival pitch estimates correlated at 0.896 on TRAIN and 0.819 on development after subtracting command, destination and stop means. Both measurements use the same camera and algorithm. These are different moments in one execution, not repeated trials from the same state.

Pitch and depth were strongly associated when pooling settings (0.858 TRAIN, 0.832 development). After matching the stop as well as command and destination, their correlation was −0.019 and 0.603 respectively. Most of the pooled association comes from the change between preparations. The remaining relationship is uncertain. The predicted pitch error within stop exceeded the reference mean on both splits. Pool A has no rack outcomes, so no estimate above can establish a seating consequence.

[Physical scale](mechanical-scale.csv) · [Within-setting comparisons](within-stop.csv) · [Synthetic poses](synthetic.csv)

## Next RQ3 decision

Use a small **rack-free observability pilot** before a full Pool A2 collection or Fixture D construction. The pilot should independently vary a visible pickup interaction and a nuisance appearance under the existing motor routines. Preserve unconstrained pickup success, hold command and destination fixed within pairs, repeat each setup, and keep full views of both ends. Check that a measured difference exceeds measurement sensitivity, survives carry and recurs across independent starting draws. Test whether it can be anticipated without setup metadata. Keep the diagnostic variable out of the learner's targets. An expanded archive would be a separately budgeted claim.

A later fixture must yield repeatable successful alternatives while v3 repeatedly misses. Use observed-code substitution and a matched scorer over the unchanged code before attributing a miss to a missing representation. A discovery claim requires the robot to select its own revision and improve fresh choices. The current audit neither consumed confirmation nor qualified such a claim.

## Evidence boundary

All frozen v3 codes and original cached RGB and DINOv2 tensors replayed exactly. The archive has 10 sessions, 60 matched triplets, 180 lifted and arrived flags, and no variation in recorded starting joints or calibrated fingertips. Only eight TRAIN sessions provide references. The two development sessions have been examined previously. Comparisons are exploratory, with no model selection, fitting of learned parameters, additional robot episodes, simulator ground truth or three-second information. The geometric inverse problem estimates one pose per image without learning across examples. The prior master was preserved and only Markdown was advanced.

[Tests](tests.txt) · [Numerical verification](checks.json) · [Camera and reader replay](../../outputs/revision-pool-a-audit-20261213-v1/measured.json)
