# How the new reviewer learns

The robot can finish its withdrawal while the tab sits a few millimetres above the floor. A camera looking straight down can make both situations look similar. The change of viewing angle matters. If a tab moves sideways, both views move in a related way. If it rises, the outline moves differently in the oblique view. This experiment asks whether the two images together let a compact learned rule recover that distinction for the same gripper pose.

The [amendment](../../REVISEWAM_2_1_FEEDBACK_AMENDMENT.md) permits a simulator inspector for **initial reviewer training only**. During autonomous use the reviewer would see only the two empty-reference and two settled RGB frames. No controller in this experiment took a command from a reviewer. The skill policies ran once per allocated attempt. All reviewers judged the same underlying executions.

## What could be used for training?

The [inventory](inspector-eligibility.json) checks registered roles, reset ancestry and camera availability. It never opens an evaluation label to choose training examples.

| Existing cohort | Assigned | Settled camera pairs | Complete four-image packets | Used in first fit |
|---|---:|---:|---:|---:|
| 2.0 demonstrations | 140 | 140 | 0 | 0 |
| 2.0 actor roll-ins | 84 | 73 | 0 | 0 |
| 2.0 reviewer fit | 24 | 24 | 0 | 0 |
| 2.0 pickup pool A | 168 | 0 | 0 | 0 |
| 2.0 original placement pool B | 96 | 80 | 0 | 0 |
| 2.1 actor roll-ins | 32 | 26 | 26 | 0 |
| 2.1 dedicated reviewer fit | 48 | 48 | 48 | 48 |

The historical collector did not save the empty near-camera view. Pairing a settled image with an empty image from another trial would break the identity of the reference. The 26 motor-training withdrawals include seven with confirmed opening and measured clearance. They supply a range of **training-only joint targets for scene setup**. No motor roll-in images enter either reviewer fit. Five other roll-ins ended before withdrawal and one is a charged interruption. Handoff fit examples end before placement. All validation, threshold calibration, qualification, challenge, control, intervention, transfer, selection, revision and confirmation roles stay outside the reviewer fit.

Of the 48 staged reviewer-fit packets the inspector supplied 16 seats, 28 misses and 40 usable clearance triples. Four visibly corrupted observations remained unknown. Four empty-rack negatives had no clearance target. Four failures had a high corner between 1.5 and 4.5 mm, and every one also failed lateral fit. The original set has **zero isolated slight perches** under the registered definition.

## One physics instrument with separated uses

The [terminal evaluator](../../training/fixture_seat_evaluation/terminal.py) measures all four bottom corners against the seat floor. Its height checks require the lowest corner at least −1.5 mm, the highest at most +1.5 mm and the spread at most 1.5 mm. Lateral fit, keyed orientation and motion limits must pass as well. For the object verdict, omit just the robot-clear check. For executed success include that check too. A legitimate physical pass requires the tool tip at least 90 mm high and finger gap at least 45 mm. The operational [event reducer](../../training/revision_v21/events.py) independently checks command history, confirmation, withdrawal and the visual decision from sensors.

During initial training a [restricted exporter](../../training/revision_v21/inspector_teacher.py) binds each image seal to the measurement. Only the object verdict, low and high corner clearances and spread supervise the predictor. No root transform, fixture CAD, joint target, physics state, release label or setup height is an image feature. Controlled occlusion masks supervision. All unsupported images remain in coverage counts. The two assessment studies reuse the same physical definition on fresh trials. This is an independent read on disjoint data using a common simulator metric. It cannot validate the simulator itself.

## First comparison on unmodified racks

The [plan](../../plans/revision-v21-inspector.json) was [registered](inspector-plan-authority.json) before [allocation](contrast-assignments.json). The [freeze](inspector-fit.json) precedes the first execution. The original 2.1 reviewer, its calibration, the [failed 96-trial transfer](REVIEW.md) and the conventional image-only comparison remain available. The original model uses a convolutional comparison over two dates and views.

The new [descriptor](../../training/revision_v21/inspector_rgb.py) checks registration on the static rim and extracts the largest orange component in each calibrated native crop. Project its boundary onto eight directions, taking five quantiles per direction. The two cameras together produce 80 pixel measurements. A learned seat reference and signed and absolute deviations from it form the features. A regularized logit estimates a seat. A second regularized fit predicts the three clipped clearance statistics. A prediction requires at least 0.65 confidence and consistency with the height tolerances. A score at most 0.35 gives a miss. Other cases are unknown. Scores are decision statistics without a calibrated-probability claim.

A matched feature control uses the original visual consensus and no clearance head. Any improvement shared by both models can come from the foreground representation. A gap between them can reflect both changed binary targets and clearance supervision. Neither comparison alone identifies the incremental effect of numerical heights.

## Targeted study of small height differences

The [second plan](../../plans/revision-v21-inspector-matched.json) introduces a [physical insert](../../sim/revisewam_v21/seat_probe.py) in a dedicated environment. A 40 × 12 × 5 mm solid with a matching dark rendered surface sits under the tab. Its top can protrude through the unchanged seat floor. Zero-height controls recess the support. Setup code checks the collision and displayed positions agree. The image model uses the orange silhouette and static rim. It cannot read the insert setting. The [exporter](../../training/revision_v21/inspector_matched_teacher.py) labels the measured resting result, never the assigned height.

Within a staged group the arm target, finger opening, initial tab XY, yaw, layout and reset are shared. The height order is randomized. Train on 32 groups with six levels each. Reserve different parents and different nonzero heights for a 32-group, four-level camera challenge. A second independent 32-group panel uses the actual frozen GRASP, CARRY and PLACE actors at the centered intent. Each receives fresh images. Every attempt counts. The insert changes the physical task and may affect opening. The unmodified-rack and insert results stay separate.

The [matched learner](../../training/revision_v21/matched_fit.py) standardizes native contour coordinates on its dedicated fit set. It trains a logistic classifier plus ridge regression for the continuous targets. For the latter, squared absolute error and squared within-group centered error have equal weight. Centering lets the learner use changes between images of the same pose. There is no need to supply a partner, group ID or robot pose at inference. A support check allows the earlier wide-range classifier to reject gross misses outside that training range. It cannot grant an out-of-range seat.

The numerical margin in mm is 1.5 minus the maximum of negative low clearance, high clearance and spread. The fixed decision score is 25% binary score plus 75% sigmoid of that margin divided by 0.20 mm. Use the same 0.35 and 0.65 cutoffs. The binary-only control shares the fitted classifier and support rule. Near-only and overhead-only versions suppress the other view's geometric features while retaining the common two-camera health check. A reference pair is counted as gripper-matched only when the measured tips and gaps each differ by at most 1 mm. The [scorer](../../training/revision_v21/matched_audit.py) counts every other trial in the ordinary metrics too.

## Information boundary and interpretation

The [first isolated worker](../../training/revision_v21/inspector_lock.py) and [matched worker](../../training/revision_v21/matched_lock.py) run from separate temporary directories with frozen numerical payloads. They accept fixed-length RGB bytes and disable subsequent file opens, imports and network calls through a Python audit hook. The parent broker strips trial identities before inference. These checks test application-level separation. They do not provide operating-system sandboxing. Detailed outputs including predicted clearances are offline diagnostics. The operational adapter exposes a categorical decision only. No model receives the measured clearances while making a decision. During assessment the auditor verifies prediction locks and the complete sensor record before loading the independent physics verdicts.

No trial serves twice as an independent sample. Bootstrap intervals resample whole reset parents. A zero-error bootstrap interval can collapse to zero and gives no assurance of zero population error. Staged scenes test perception only. Executed results test the reviewer under actuation. Neither demonstrates that using feedback improved the robot. That would require a separate controlled revision experiment with a frozen qualified reviewer.
