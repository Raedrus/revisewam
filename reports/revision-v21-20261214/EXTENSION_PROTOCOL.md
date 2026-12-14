# Continuation after the original allocation

The user authorized additional sensor-only studies with separate registrations. All original cutoffs, allocations, fits and negative verdicts remain intact. Each extension study has its own identity and cannot serve as an independent repeat of another study. A held-out score can show that a claim failed. It cannot provide a target, select a repair or change a threshold.

## Can an earlier skill anticipate motion during the next one?

The [opening study](../../plans/revision-v21-opening.json) starts with the image-dependent CARRY version that improved alignment at arrival. Its remaining error is a question about timing. On the [two filmed supported trials](CARRY.md#following-the-tab-through-place) the tab moved forward during PLACE. Measuring only the accuracy of CARRY at its own finish could miss a later shift.

**Training boundary.** The [collector](../../training/revision_v21/opening.py) ran 24 new IO practices with the same centered intent. One handoff failed. The other 23 ended after applying the first opening command. The camera observation used as a target was the last regular exposure available to the robot before issuing that command. There was no extra camera trigger, future frame, settlement or physical score. A frame age over two ticks or the historical PLACE tick 90 disqualifies a target. The readback verifies the saved pixels against both wrist crops from the actor and the exposure index before exporting them.

| Information | Allowed use |
|---|---|
| One lift wrist image | Input to the two visual coordinates in the existing CARRY polynomial |
| Last pre-request wrist image and five synchronized joint samples | Measure a practice target via camera calibration, visible outline and forward kinematics |
| Public station goal | Compute signed X error in mm |
| Parent identities | Separation, held-out practice scoring and uncertainty analysis only |
| Actuator request | Select a causal exposure at collection time, outside the fitting process |
| Support, gap, fixture, hidden transforms, contact, instructor, reviewer, post-release image and seat grade | Excluded from training |

The first fit and a fresh isolated least-squares calculation agreed to within 1.6 × 10⁻¹⁴ on every new coefficient. The [portable validator](../../handoff/check_extension21.py) solves the centered two-variable ridge again using scalar sums. Both new policies add their residual to the same earlier calibration. Total changes over 12 mm lead to abstention. Neither GRASP nor PLACE was refitted.

| Held-out practice estimate | Mean absolute error in mm |
|---|---:|
| Retain arrival calibration | 0.976 |
| Add one common residual | 1.112 |
| Add a lift-dependent residual | 0.586 |

The [fit receipt](opening-fit.json) covers 12 reset groups. These values measure how well a correction predicts an optical error on the untreated trajectory. Applying that correction can change the motion, the contact and the available evidence. The [execution comparison](../../training/revision_v21/opening_score.py) uses new groups and the same three variants on both racks and both pickup conditions. The assigned first group is shown in full, independent of outcome.

## Can the camera check the top of the tab without learning from physics?

The [visual study](../../plans/revision-v21-face.json) uses the same 48 original blind fit pairs as the original visual control. The [fit program](../../training/revision_v21/face_fit.py) reconstructs the broad visual classifier exactly from the two anonymous visual judgments and the original RGB packets. It reads no simulator measurement file. Reproduction is byte-exact. No dense or inspector-trained weights are available to the [isolated worker](../../training/revision_v21/face_isolation.py).

The new [surface check](../../training/revision_v21/face.py) looks for the lighter upper face in the calibrated oblique and workspace images. It jointly fits translation, rotation and two unknown corner trims using a nominal 90 × 24 mm rectangular outline. The outer silhouette of the whole tab can include the side wall and guide occlusions. Following the same surface in both views measures relative height more directly. This is a fixed-color and calibrated-camera assumption. Fitting the whole silhouette or using a broader saturation interval on the fit images gave poor support. We narrowed the mask using the **fit images only** before freezing the candidate.

Fifteen of 16 visually positive fit pairs supported a top-surface estimate. Their median height and apparent span supply the optical reference. This is a relative image measurement, independent of the true simulated floor. Compute excess span above the median, clipped at zero. The risk measurement is the larger of that excess and the absolute estimated change in center height plus half the excess. The 90th percentile of the training positives sets a conservative buffer of 0.507 mm around the public 1.5 mm specification. This buffer is a heuristic with no distribution-free coverage guarantee. A positive requires a broad visual seat and a sufficiently small measured departure. A large departure rejects the seat. If the top surface cannot be measured, the broad head alone cannot grant a positive. See the [frozen values](face-fit.json).

The [registered qualification](../../training/revision_v21/face_qualification.py) uses new independent groups for staged review, a fine-height challenge and, only on a passing optical screen, ordinary motor executions. The fine-height challenge cannot qualify a reviewer because the old independent visual reference cannot resolve its hardest cases. Physical inspection follows the decision locks and measures how often the instruments were right. During autonomous revision the four-image contract would remain unchanged. No feedback repair loop has been authorized by these studies.

## Can an earlier exposure show an invalid handoff?

The [entry study](../../plans/revision-v21-entry-timing.json) keeps the original learned GRASP and CARRY, new foreground handoff sensor and earlier calibration. It broadens the initial yaw on an unobstructed surface and records an ordinary camera exposure 24 to 26 ticks before each true CARRY exit as a separate diagnostic. There is no extra command or scripted displacement. Access to the later exit time is retrospective. No live model could use it as a transition rule. The [analysis](../../training/revision_v21/entry_timing.py) checks predictions before blind interpretation and the optical measurement from the withheld camera. A valid interior pose does not imply that transitioning then is useful. A wider heading or earlier tick cannot fill a missing class among ordinary terminal exits.
