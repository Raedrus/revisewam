# What improved when CARRY learned from its wrist camera?

**The calibration moved the tab much closer to the center at arrival. It recovered three supported placements, short of the required repeatability.** All 12 ordinary free pickups still seated. This is an experimenter-initiated motor change. No learned router, policy selector, planner or autonomous revision system chose it.

[Watch all twelve first-group executions](carry-comparison.mp4) · [Practice data and independent reproduction](TRAINING_BOUNDARY.md) · [Registered experiment](../../plans/revision-v21-carry-residual.json) · [Per-trial optical record](carry-sensor.json) · [Independent scores](carry-external.json)

## A paired test on 72 fresh starts

Each of six independent resets supplied both pickup setups and both IO and OI guide arrangements. The robot ran three policies in randomized order on each combination with the same centered intent. Free means an unobstructed pickup. Supported means a level 2 mm platform with a stop at 16 mm. All 24 triplets matched at reset. All 72 wrist estimates were measurable and consistent with the visible outline in the held-out oblique camera. These are camera estimates with possible common bias. Each arm had 12 assigned starts per setup.

| Pickup | CARRY change | Mean absolute X error at arrival | Entered PLACE and cleared | A1 optical credit | Physical seats |
|---|---|---:|---:|---:|---:|
| Free | Original | 1.008 mm | 12 | 12 | 12 |
| Free | Common shift | 3.282 mm | 12 | 6 | 12 |
| Free | Lift image | **0.211 mm** | 12 | 12 | **12** |
| Supported | Original | 5.874 mm | 11 | 0 | 0 |
| Supported | Common shift | 3.886 mm | 10 | 0 | 0 |
| Supported | Lift image | **0.335 mm** | 10 | 3 | **3** |

The image-dependent correction reduced mean absolute error against both alternatives in all six resets for each setup. Five trials stopped at handoff, four for a missing estimate and one for a failed arrival. They all remain in the task denominator. The changed policy gained two physical seats on IO and one on OI, distributed over two parents. Only **one** parent improved on both racks against both alternatives. The [rule](../../plans/revision-v21-carry-residual.json) required at least two such parents with no matched free loss. Neither the declared sensor measure nor the independent score passed that rule.

The [video](carry-comparison.mp4) uses the first parent, fixed in advance. It shows two supported failures for the changed policy as well as both free successes. [Replaying the complete commands](carry-film-replay.json) reproduced all 6,778 recorded decisions in those 12 executions with zero overrides. The [endpoint check](../../training/revision_v21/carry_score.py) separately recomputed the endpoint in the recurrent summary on every issued CARRY tick across all 72 starts.

## Does the image distinguish two pickups on the same setup?

The [supplementary test](../../plans/revision-v21-carry-specificity.json) was specified while execution was in progress, before reviewing the results. On each unmodified trial the frozen calibration predicted the negative of the subsequent horizontal arrival error. We then changed only the source of the lift features. Each substitute from the same setup and rack came from one of the five other parents. Absolute errors were averaged after making the individual predictions. Neither the motor nor the fitted weights changed.

| Error in predicting the original miss | Free | Supported |
|---|---:|---:|
| Opposite setup, same parent and rack | 6.591 mm | 6.793 mm |
| Same setup and rack, another parent | 0.241 mm | 1.345 mm |
| Actual lift observation | **0.181 mm** | **0.413 mm** |

The actual image improved on the same-setup substitutes in six of six supported parents and five of six free parents. The [record](carry-specificity.json) supports sensitivity to individual holds within a setup. It cannot establish generalization to another support or the physical effect of executing a mismatched forecast.

## How trustworthy was visual feedback?

The [prediction lock](carry-predictions.json) covers all starts with 67 paired image decisions. There were 39 physical seats and 28 clear misses. The original CNN missed all seats. A1 recognized 33, rejected 20 misses and abstained on six seats and eight misses. Its visual-only control recognized 39 seats but falsely accepted one miss. The two frozen matched dual-view variants both recognized all 39 seats, rejected 23 misses and abstained on five. No reviewer drove an action. Even a correct image call cannot recover a stopped handoff.

## Following the tab through PLACE

A [post-hoc camera reconstruction](../../training/revision_v21/landing.py) fit the nominal tab outline independently at settlement. The only height reference was the blindly judged positive portion of the original reviewer training images. This description uses no measurement from the physics evaluator. The solver marked several actual seats indeterminate, including two of the three supported wins. It is unsuitable as a standalone judge.

- At supported arrival under the image-dependent policy, the median pitch was −6.87° and the two ends differed in height by roughly 11 mm. Free pickups were close to level.
- Every one of the seven clear supported misses under that policy showed the same tilted resting configuration. The two-camera fit estimated about 4° of tilt and 6.3–6.7 mm of bottom height variation. [All fits and unknowns](landing-optics.json) are retained.
- Holding the arrival-to-hand transform fixed while replaying the measured joint angles estimates a median forward error of 2.57 mm when opening was requested. That approximation breaks when the tab slips or touches the rack. A [separate wrist-frame read](approach-optics.json) therefore tracked the actual visible contour on the filmed first group. On the two supported attempts with the conditioned policy, X went from −0.01 to +1.89 mm on IO and from +0.19 to +1.75 mm on OI. Both missed. On the two corresponding free trials X moved from −0.01 to −0.61 mm and from −0.34 to −0.93 mm. Both seated. The first group alone cannot identify the cause.

This motivates a new [pre-opening experiment](../../plans/revision-v21-opening.json). Practice stops at the first opening command. Its training wire contains only the lift wrist image, the last ordinary wrist image available before the command and five synchronized joint readings. The independent read and current study outcomes cannot supply targets. The experiment tests whether anticipating a later spatial error improves actual seating beyond a common adjustment. Tilt, guide contact and later motion can still defeat a well-centered release.

## A gap absent from practice

The [separately registered transfer](../../plans/revision-v21-carry-transfer.json) changed the rear stop to 4 mm. It retained the level support and both familiar racks. All 12 new pairs matched, all 24 wrist estimates passed the held-out projection test and the same six independent parents supplied both layouts. The two motor versions were fixed before the earlier comparison closed.

| CARRY version | Arrival error, absolute mean | Clear releases | Seats on IO | Seats on OI | Total |
|---|---:|---:|---:|---:|---:|
| Original | 3.359 mm | 5/12 | 0/6 | 0/6 | 0/12 |
| Frozen image-dependent | 0.471 mm | 6/12 | 0/6 | 3/6 | 3/12 |

Each parent had lower average error, with reductions of 2.23 to 3.38 mm. Physical seating gained three and lost zero. No parent gained on both racks. All 24 withdrew, including 13 attempts that withheld opening. The primary visual-only control credited the same three seats, with three unknowns on the changed arm. [Paired image lock](transfer-predictions.json) · [Optical assessment](transfer-sensor.json) · [Physical audit](transfer-external.json).

The 4 mm gap was unseen in the practice for this calibration. It is an existing development setting, not a new downstream fixture. Alignment improved at a second clearance. The data still do not establish reliable seating across racks.
