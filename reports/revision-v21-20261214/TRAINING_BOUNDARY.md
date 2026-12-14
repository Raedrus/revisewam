# What can influence a training adjustment

The final instruction for this run excludes simulator truth and privileged information from all training adjustments. The earlier, explicitly authorized initial reviewer fits are preserved for comparison. They are frozen. No subsequent fit or adjustment in this run can use the inspector, its measurements, its verdicts, its reviewer predictions, test outcomes, role identities or post-hoc audit results as labels. No previously assessed trial may become training data. This applies to CARRY, the other actors, progress routing, model repair and reviewer changes. Read this clarification alongside the [initial reviewer amendment](../../REVISEWAM_2_1_FEEDBACK_AMENDMENT.md).

## What the motor pilot can learn

The [practice ledger](carry-assignments.json) separates 24 new practice starts from 72 new assessment starts. Practice ends at CARRY, before PLACE. Sensors yield the upper and lower extent of the orange tab in the lift wrist image. At arrival a separate fit estimates the center from the wrist outline, calibrated camera, public nominal dimensions and measured arm joints. The public target X is 340 mm. The regression learns the difference between that destination and the optical estimate. It receives no true tab pose, contact state, simulator clearance, rack tag, support setting, gripper target from setup, terminal review result or seating result. The model has access to the same two lift image features as the existing CARRY policy.

The [fit](../../training/revision_v21/carry_fit.py) leaves every other motor weight unchanged. Only the first three X coefficients in the CARRY endpoint polynomial can change. The constant arm learns one mean. The conditioned arm learns an intercept and two slopes with fixed regularization. The unchanged arm is the paired reference. Unsupported or excessive adjustments cannot trigger a substitute command. The original GRASP, handoff instrument, P1 PLACE and assigned order remain fixed.

## How to audit the claim

A [separate runner](../../training/revision_v21/carry_run.py) must obtain a second fit before releasing the assessment. The [independent solver](../../training/revision_v21/carry_rgb_replay.py) starts in an empty temporary package with camera calibration, FK and image-processing code. Each practice arrival contributes exactly two 1280 × 960 RGB wrist frames and five nine-channel encoder readings. No trial ID, metadata, action, workspace, independent camera, instructor label, original weights or grade enters this wire. The solver reconstructs the optical target and uses augmented least squares. It must recover both sets of coefficients within 1e−7. These are application-level checks under a trusted operator. The Python audit hook is not a security sandbox.

The policy worker receives the resulting checkpoint as an ordinary anonymous base policy. A separate [readback](../../training/revision_v21/carry_score.py) verifies the predicted endpoint in the actual CARRY recurrent summary at every issued tick. The primary sensor measurement is horizontal alignment, with a held-out camera check. Frozen reviewer decisions on new assessments are locked before the later physics read. Physical success can falsify a proposed explanation, but it cannot alter the parameters, trigger retraining or promote a repair.

## What was actually fitted

All 24 practice starts across 12 reset groups produced stable readings. These were new IO pickups, ending before PLACE. The public destination was the same fixed fixture target supplied to the original actor. There is no access to the actual hidden tab center. Calibrated cameras, robot kinematics, the known tab shape and a foreground extraction rule are engineering assumptions. The optical target can itself be wrong.

In the [primary implementation](../../training/revision_v21/carry_fit.py) the shared image checker also opens the workspace frame for size and format checks. The independent fit replaces it with a blank frame and reconstructs every coefficient from the wrist and joint wire. The [replica](carry-reproduction.json) received 7,372,980 bytes per practice case. Its maximum coefficient difference from the first implementation was 2.85 × 10⁻¹⁴ or less. Both fits closed before the first evaluation start.

The original [actor](../../training/revision_v2/actors.py) has a ten-term polynomial for its horizontal CARRY endpoint. For the change in X, let a be 18 times the difference between the upper foreground edge as a fraction of image height and 0.37. Let b be 6 times the difference between the lower edge fraction and 0.72. The [frozen fit](carry-fit.json) yields the following increments in millimetres, rounded for display.

| Version | Increment to the existing endpoint | Mean absolute prediction error on held-out practice groups |
|---|---|---:|
| Original | 0 | 3.536 mm |
| Common shift | −2.381 | 3.536 mm |
| Image dependent | 1.087 − 14.060 a + 11.185 b | 0.374 mm |

These errors compare candidate offsets to optical residuals on the **original** trajectories, leaving one entire reset group out each time. Testing the candidate's effect requires executing the changed actor. The [new comparison](../../plans/revision-v21-carry-residual.json) does that. The two additional analyses were specified after practice and during the assessment, before seeing its scores. The [donor test](../../plans/revision-v21-carry-specificity.json) asks whether another lift image from the same setup predicts just as well. The [transfer test](../../plans/revision-v21-carry-transfer.json) fixes both checkpoints and changes the rear stop. Neither can update the fit.
