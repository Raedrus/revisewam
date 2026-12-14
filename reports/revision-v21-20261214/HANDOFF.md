# A camera failure between CARRY and PLACE

**The new handoff estimator remains offline.** It estimates tab position to within 1 mm at the median on measurable challenge cases. Its camera filter declines most valid entries. Neither test family qualifies. All motor tests continue using the original entry instrument in the free pickup envelope.

## What was measured

All 144 simulation starts were charged. GRASP and CARRY were the identical frozen learned parent policies. No PLACE action occurred. Each reset parent had four commanded offsets. We used 12 parents for fitting, eight for calibration, and 16 for challenge. Each split crossed both guide layouts with free pickups and pickups with a level support at 16 mm clearance. One challenge lift failed. All 143 arrivals were visually judged to hold a tab in anonymous wrist and workspace pairs. Consequently these data cannot establish possession recognition on empty grippers.

A separate optical fit used the wrist and an oblique image, public nominal tab dimensions, camera calibration and measured joints. It had to predict visible boundaries in the workspace view withheld from fitting. The oblique view was withheld from both learned estimators and the actor. The optical result is a reference with possible systematic error. It does not certify absolute metrology. Neither simulator poses nor contact verdicts supplied reference labels.

| Split | Assigned | Reached | Pose supported | Housing clip | Failed projection check |
|---|---:|---:|---:|---:|---:|
| Fit | 48 | 48 | 38 | 6 | 4 |
| Calibration | 32 | 32 | 28 | 4 | 0 |
| Challenge | 64 | 63 | 52 | 8 | 3 |

Three independently initialized heads per estimator, 900 updates per head, used fit evidence only. Both use five finger readings, FK and fine wrist detail. The multiview head also receives foreground-masked workspace tokens. The wrist-only control suppresses those tokens. Calibration sets uncertainty scales and visibility thresholds. All challenge predictions and corruption controls were locked before the independent visual read.

## The original decision stands

| Pickup condition | Instrument | Valid accepted | Known invalid accepted | Unknown accepted | Unsupported among reached | Median center error |
|---|---|---:|---:|---:|---:|---:|
| Free | Incumbent XY | 24/24 | no invalid cases | 8/8 | 0/32 | unavailable |
| Free | Wrist | 11/24 | no invalid cases | 0/8 | 21/32 | 0.60 mm |
| Free | Multiview | 11/24 | no invalid cases | 0/8 | 21/32 | 0.73 mm |
| Level support | Incumbent XY | 22/23 | 0/5 | 0/3 | 9/31 | unavailable |
| Level support | Wrist | 8/23 | 0/5 | 0/3 | 23/31 | 0.84 mm |
| Level support | Multiview | 6/23 | 0/5 | 0/3 | 23/31 | 0.87 mm |

The registered acceptance floor on valid cases was 75%, with at least two documented invalid cases per family. An unsupported decision is an abstention. It cannot earn a correct rejection on an unmeasured pose. The multiview head abstained on all full blackouts and accepted four truncated supported views out of 31. Its error was inside the calibrated radius on 21/24 free and 25/28 supported references. The descriptive parent-level mean error reduction versus wrist alone was 0.065 mm (95% bootstrap interval −0.142 to 0.325) and 0.083 mm (−0.082 to 0.275) respectively. Eight parents per family leave considerable uncertainty.

## What went wrong

Of 30 valid arrivals the multiview pipeline left unsupported, 28 triggered the clipping bit. Two fell in the uncertainty band. The original bit uses the extrema of **every** orange-like pixel in the wrist crop. A shaded yellow rail can pass the color filter and touch the lower image edge even when the held object is fully visible. This creates a path from fixture appearance to the handoff decision.

![Selected training observations with tab contour in green, other color matches in red and housing threshold in blue](handoff-edges.png)

The [fit-only component test](handoff-edges.json) removed disconnected color regions and reran the unchanged clipping expression. It cleared the flags in 22 of 38 measurable training cases while retaining all six housing clips. All 48 artificially truncated wrist views were declined by the candidate preprocessing. The four cases that failed independent projection still passed its visibility check. A clear silhouette alone cannot certify an accurate pose.

The [candidate preprocessing](../../training/revision_v21/foreground.py) separates the hand region from background components and fails closed on missing, ambiguous, clipped or implausible evidence. Changing the view mask changes the trained input distribution. A new estimator fit, independent calibration and a **different** challenge with known bad as well as good entries would be necessary before deployment. This development run has no revised holdout score or permission to replace the incumbent.

See the [allocation](../../plans/revision-v21-handoff.json), [fit](handoff-fit.json), [calibration](handoff-calibration.json), [prediction lock](handoff-locked.json), [challenge](handoff-challenge.json) and [reason audit](handoff-diagnosis.json).

## A separate fit-only test of what the two cameras see

We estimated the held outline using the nominal tab dimensions and unknown end trims, first from the wrist, then by fitting wrist and workspace silhouettes together. A third variant keeps the wrist pose unchanged and lets the workspace view reject an inconsistent visible projection. The comparison camera remains outside all three estimators.

| Sensor calculation on 48 training images | Accepted measurable poses / 38 | Median discrepancy in mm on that subset | Unresolved poses considered stable / 10 | Valid passes / 36 | Invalid passes / 2 |
|---|---:|---:|---:|---:|---:|
| Wrist contour | 38 | 0.71 | 4 | 36 | 0 |
| Joint contour fit | 36 | 3.20 | 0 | 31 | 0 |
| Wrist with workspace check | 36 | 0.74 | 0 | 36 | 0 |

![The workspace view often hides half the tab. The lower row shows the two predicted outlines, wrist in cyan and joint fit in red.](handoff-projection.png)

The workspace view often hides the far end behind the arm. Pulling that edge toward the visible half changes the estimated depth and position. In the checked version the workspace view vetoed six estimates. Both known invalid poses were among those six. It declined them, without independently classifying the reason. Another six cases had a clipped wrist view.

These exploratory comparisons use [the handoff fit records](stereo-fit.json). They share scale, wrist contours and projection criteria with the reference, which also checks the workspace image. Different rows retain different subsets. Their apparent agreement cannot validate a sensor or authorize a change to the actor. A diagnostic on [new arrivals](../../plans/revision-v21-projection.json) freezes the predictions before looking at the independent oblique view. See the [visibility check](visibility-fit.json) and [sensor code](../../training/revision_v21/visibility.py).
