# Why a different pickup choice alone could not fix the support condition

**The centered action already reaches the best success count available to a perfect selector on this menu.** Among 32 menus, it seats in all 16 free cases and none of the 16 supported cases. No alternative rescues a supported case. This leaves no opportunity to improve first-attempt seating on this panel by predicting a better choice among these four actions. A meaningful evaluation needs a different set of achievable results.

## Fixed actors and assigned intents

The [study](../../plans/revision-v21-contrast.json) crossed four fresh reset parents, two pickup conditions, two racks, two repetitions and four offsets at a 13 mm pickup height. There were 128 attempts and no replacement or retry. Within each matched group the actor got a common reset image if the independently checked localization and joints agreed. All 128 matched. IO and OI reverse the guide arrangement. Free has an unobstructed pickup. The supported pickup uses a level 2 mm platform with 16 mm clearance. Only the external analysis knows these strata.

| Pickup and rack | Handoff accepted | Open and clear | Physical seats at −12 | At 0 | At +12 | At +32 |
|---|---:|---:|---:|---:|---:|---:|
| Free IO | 32/32 | 17/32 | 0/8 | 8/8 | 8/8 | 0/8 |
| Free OI | 32/32 | 16/32 | 8/8 | 8/8 | 0/8 | 0/8 |
| Supported IO | 20/32 | 12/32 | 0/8 | 0/8 | 0/8 | 0/8 |
| Supported OI | 15/32 | 14/32 | 0/8 | 0/8 | 0/8 | 0/8 |

The ±12 mm choices really do respond to the guides. Their ordering reverses across racks on free pickups. Centering solves both, so the reversal alone is insufficient evidence for a better planner. See the [blinded sensor table](contrast-sensor.json) and the later [external audit](contrast-external.json).

GRASP and CARRY reached the arrival boundary 128 times. On 29 supported trials the [legacy handoff](../../training/revision_v2/handoff.py) returned unknown. The executor records this as `sensor_fault`. The recorded camera was present. On the remaining 99 slots PLACE withdrew, with 40 withheld openings and 59 clear releases. The blind reference gave 32 seats, 26 clear misses and one unknown among those 59. The independent score resolved the unknown as a miss, making 27 actual clear geometric failures. Keep the 29 stopped starts and the 40 withheld openings in the denominator. No one knows what would have happened had those attempts proceeded with a valid release.

## Evidence before placement

A [separate test](../../plans/revision-v21-projection.json) predicted the tab's visible contour in a third camera withheld from fitting. The wrist outline fit passed that check in 111 of 111 measurable arrivals. Fitting both views jointly passed 44 of 98. The workspace view can hide one edge behind the fingers, which pulls a joint silhouette fit inward. Using the workspace only to reject inconsistent wrist fits retained 97 arrivals, with 97 consistent projections. On the 97 common cases, the joint fit passed 44. These are [camera consistency checks](projection-test.json), without absolute position ground truth. Unknown poses remain unknown.

An exploratory [decomposition](../../training/revision_v21/contrast_diagnosis.py) then reconstructed the existing actor's learned horizontal endpoint from the two wrist-image extrema at lift. It estimated the tab center relative to the hand at lift and arrival and checked both projections against the withheld camera. Expressing both offsets in the arrival hand orientation gives the following identity, in mm.

```
final center error = (commanded endpoint + lift offset − public target)
                   + (measured tip − commanded endpoint)
                   + (arrival offset − lift offset)
```

| Centered pickup | Checked at both times | Aim term | Arm tracking | Relative shift | Arrival error | Pitch at lift | Pitch at arrival |
|---|---:|---:|---:|---:|---:|---:|---:|
| Free | 16/16 | −1.04 | −0.07 | +0.01 | −1.22 | +0.06° | +0.10° |
| Supported | 16/16 | +6.72 | −0.30 | −0.03 | +6.42 | −7.47° | −7.32° |

Values are medians of separate terms. The identity holds per attempt. The pitch is the optical estimate relative to the hand. The supported error is already visible at lift. Under this estimator the motor tracks the old aim closely, and little further relative movement is required to explain the arrival error. A systematic optical bias or a poor grip for PLACE could still explain failure. No seat labels or simulator states entered these estimates. All offsets, including the 16 unsupported free +32 estimates, remain in the [receipt](carry-decomposition.json).

Two separate interventions follow from this observation. The [height study](../../plans/revision-v21-height-probe.json) changes only the remaining legal grasp variable. The [CARRY pilot](../../plans/revision-v21-carry-residual.json) learns a small change to the existing endpoint calibration from entirely new practice. It holds pickup intent and the installed handoff fixed. Their measurements cannot be pooled or used to train each other.
