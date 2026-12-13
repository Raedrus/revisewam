# When did the +32 mm placements start to differ?

[Master §21.22](../../REVISEWAM_ARCHITECTURE_MASTER.md#s21-22) · [Timing plan](../../plans/revision-io-timing.md) · [Primary results](summary.json) · [Separate check](../../plans/revision-io-timing-check.md)

**13 December 2026 · Frozen replay.** The earliest complete separation in the twelve recorded runs occurred at lift, but the nearest two wrist estimates were almost identical. A larger difference appeared during descent. Three seconds into PLACE, the gripper was farther from its horizontal target in every run that later missed than in any run that seated. The groups overlapped again by the decision to open. None of the observed differences passed the correction for the number of comparisons. Treat these findings as leads for a new test.

![Twelve measured gripper paths and three comparisons at lift, three seconds into descent, and the opening decision](timing.png)

## What the robot could observe

The starting view was the image available to the ranker. A second rendering from the simulator reset was used by the motor routine after choosing a command. The lift and arrival observations contain wrist RGB and joint readings. From arrival to withdrawal the available history is joint feedback, without continuous wrist images. Horizontal error is the distance in the table plane from the fingertip midpoint, reconstructed by forward kinematics, to the controller's target derived from reset RGB and the wrist-based correction at lift. It is not a measurement of the tab's true position.

| Time | Six seats | Six misses | Interpretation |
|---|---|---|---|
| Before pickup | Stereo tab height estimate 6.21–6.56 mm | 6.47–6.68 mm | Overlap. The apparent ordering in the issued view largely disappeared in the second rendering. |
| After lift | Longitudinal hold estimate 9.408–10.020 mm | 10.020–10.901 mm | All 36 seat–miss pairs ordered, but the closest gap was only 0.00035 mm. |
| Arrival, before PLACE | Hold estimate 9.487–9.809 mm | 9.790–11.038 mm | 33 of 36 pairs ordered. The strongest single reader component ordered 34 of 36 in seed 0. |
| Step 90, 3.00 s | Horizontal error 0.136–0.199 mm | 0.515–0.773 mm | Completely separate at steps 89–92. The earliest opening decision was still 23 commands away. |
| Step 94, 3.13 s | Tip height 22.61–22.94 mm | 23.40–24.16 mm | The eventual misses remained higher. Ranges were separate for steps 89–99. |
| Opening decision | Horizontal error 0.912–1.825 mm | 1.473–1.931 mm | The difference had narrowed. All twelve released. |

The gap at the lift boundary is a difference between numerical image estimates, not credible submicron sensor precision. The controller itself uses this lift estimate to set the horizontal target. Lift and descent are therefore related observations. Finger asymmetry changes also separated outcomes at steps 44–55, with a median difference of only 0.00043 mm at step 50. These tiny differences are especially sensitive to measurement precision. The stronger movement around steps 86–99 is consistent with different physical interactions during placement. Joint feedback alone cannot identify what touched the rack or prove what caused the miss.

[Each primary trial](records.csv) · [Strongest contrast at each stage](stages.csv) · [Complete comparison table](screen.csv) · [Sensor-only trajectories](../../outputs/revision-io-timing-20261213-v1/features.json)

## How much weight to give this result

The twelve primary trials were the six seats and six failed releases from the broad IO close-stop replication. The same +32 action was executed in every trial. The earlier outcomes were known. Raw signal extraction and the analysis code were sealed before joining the twelve binary grades. The only outcome field used to form the groups was the existing full-seating verdict. Raw simulator object poses, contacts, configured perturbations, settled images and diagnostic geometry were excluded from the signal calculations. No model or motor routine changed. All 3,262 recorded PLACE commands replayed exactly.

Each observation counts once per comparison. AUC is the fraction of the 36 seat–miss pairs for which the seat value was higher, with half credit for ties. Zero and one are both complete separation. Common time runs from the start of PLACE through step 113. The other eleven runs continued descending until step 180. We also compared each run at its own last closed reading, at each of the 22 opening steps and through ten steps of withdrawal. These later windows cannot establish what was available before the opening command.

The analysis tested 2,084 correlated signal and time combinations. For each of the 924 possible balanced seat/miss assignments, it kept the largest absolute rank difference anywhere in the comparison. A completely ordered single observation has an unadjusted two-sided p of 2/924. In this search, 304/924 assignments produced at least one such observation. **The smallest adjusted p was 0.329.** No onset met the planned 0.05 criterion. This argues for testing a narrow, fixed observation on new starts. It does not establish that the signals are uninformative.

### Seven other recorded trials

After the primary analysis, we fixed the directions and times for a separate check on the four nearby starts plus the three earlier IO close-stop starts. They provided two seats and five misses. The original incident is among them. Their outcomes had already been examined, so this is a consistency check only.

| Measurement | Two seats | Five misses |
|---|---:|---:|
| Lift offset | 8.199–9.427 mm | 9.976–10.904 mm |
| Step 90 horizontal error | 0.210–0.233 mm | 0.445–0.706 mm |
| Step 94 tip height | 22.75–23.33 mm | 23.74–24.26 mm |
| Opening decision horizontal error | 1.096–1.552 mm | 1.529–2.056 mm |

The direction at step 90 held for all ten pairs. The full height window did not transfer intact. At step 89 only six of ten pairs agreed, followed by all ten from steps 90 through 99. The opening decision again showed overlap. No decision threshold was fitted or deployed.

[Other records](other-records.csv) · [All specified checks](consistency.csv)

**Decision.** Keep v3 and the same GRASP, CARRY and PLACE routines. On fresh +32 runs, test horizontal error at exactly step 90 as the primary comparison, with lift offset as a separate earlier diagnostic. Do not search for a replacement step on that cohort. If the effect repeats, it would support an execution-monitoring signal. The original first-grasp question still requires a separate test using only observations available before pickup.

## Replay

Use the lab environment from the project root. No simulator launch or fitting is required.

~~~bash
set -e
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py="$HOME/miniconda3/envs/lab/bin/python"
for stage in sensors compare check plot
do
    "$py" -m training.revision_io_timing."$stage"
done
"$py" -m pytest -q -p no:cacheprovider training/revision_{io_timing,io_repeat,forecast,sliding,placement,grip,encoders,internals,routing,discovery,alignment,arrival,clearance,qualification,stage2,study}/tests training/fixture_seat_evaluation/test_terminal.py
sha256sum --quiet -c reports/revision-io-timing-20261213/parent-v1.15.sha256
sha256sum --quiet -c reports/revision-io-timing-20261213/SHA256SUMS
~~~

[Source](../../training/revision_io_timing/) · [Primary method hashes](method.sha256) · [Check hashes](check-method.sha256) · [Primary input seal](../../outputs/revision-io-timing-20261213-v1/lock.json) · [Earlier study](../revision-io-repeat-20261212/README.md)
