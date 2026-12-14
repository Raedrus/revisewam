# An earlier motor can learn from what the next motor will do

**The image-conditioned policy seated 20 of 24 starts, compared with 17 for the arrival calibration and 19 for a common shift.** It improved the primary pre-opening alignment measure on supported pickups. It also lost a free placement. Only one of six parents gained on both racks against both controls. The experiment therefore missed the predeclared repeatability and retention requirements.

[Watch the three executions side by side](opening-comparison.mp4) · [Method and input restrictions](EXTENSION_PROTOCOL.md) · [Allocation](../../plans/revision-v21-opening.json) · [Locked decisions](opening-predictions.json) · [Sensor results](opening-sensor.json) · [External scores](opening-external.json)

## The physical trade-off

In the first recorded supported IO example, the prior motor arrived only 0.18 mm forward of the target. By the time PLACE requested opening, the tab was 2.34 mm forward and it perched. The new motor stopped CARRY 0.82 mm short. At opening it was 0.52 mm short and the tab seated. The comparison uses new executions with matching starting observations. The subsequent grasp can vary. The three columns do not share an identical physical grasp.

![First matched IO executions, showing a failure under both controls and a seat under the lift-dependent adjustment](opening-flat2-IO.png)

The [replay](opening-replay.json) verified all 7,076 motor decisions on the first parent's 12 executions, with zero overrides. All three arms share the same GRASP, PLACE, original handoff, commanded intent and fixed order. The only updated parameter entries are in the X column of the lift-to-CARRY polynomial. Researchers chose the training signal and ran the comparison. Neither an automated planner nor a repair selector picked it.

| Setup and variant | Arrival error | Pre-opening error | Reached clear release | Physical IO | Physical OI | All seats |
|---|---:|---:|---:|---:|---:|---:|
| Supported, previous arrival calibration | 0.294 mm | 1.271 mm | 10/12 | 2/6 | 3/6 | 5/12 |
| Supported, add common shift | 0.448 mm | 0.928 mm | 10/12 | 3/6 | 4/6 | 7/12 |
| Supported, add lift-dependent shift | 1.262 mm | **0.648 mm** | 9/12 | 5/6 | 4/6 | **9/12** |
| Free, previous arrival calibration | 0.168 mm | 0.661 mm | 12/12 | 6/6 | 6/6 | 12/12 |
| Free, add common shift | 0.375 mm | 0.879 mm | 12/12 | 6/6 | 6/6 | 12/12 |
| Free, add lift-dependent shift | 0.389 mm | **0.457 mm** | 12/12 | 6/6 | 5/6 | **11/12** |

Every reset matched. Errors are mean absolute horizontal center estimates from RGB and encoders. The arrival columns cover all 12 matched triplets in each setup. **Only seven supported triplets** had usable pre-opening observations under all three variants. Twelve free triplets had complete coverage. Among supported trials each variant's observation count was 10, 10 and 9. A measurement taken only at the opening request would hide the seven total pre-PLACE stops. Those stops remain in every task rate.

The change beat the earlier calibration by six gains against two losses on the supported pairs, and the common shift by three against one. The same free start lost against both controls. The descriptive 95% bootstrap intervals for the supported gain are −8.3 to +75.0 percentage points against arrival calibration and −16.7 to +58.3 against the common shift. These are the 2.5% and 97.5% empirical quantiles over all 46,656 ordered resamples of six whole parents. Each parent retains its two racks and all three arms. This small sample cannot establish a reliable population improvement.

The designated visual-only sensor credited the same seat totals. It called 56 of 65 eligible withdrawals seated, one a miss and eight unknown. Those eight were misses in the external audit. An unknown cannot certify a paired gain, so the sensor record alone gives fewer known comparisons. No audit result was fed back into either fit.

## What happened to the four failed starts?

The [sensor reconstruction](opening-diagnosis.json) examines all 24 image-conditioned attempts after release of the result. The previous gate assumes a horizontal tab. Three tilted supported grasps failed its 10 mm center check before PLACE. Tip height and jaw spacing met their respective limits. The independent camera estimate used the wrist and an oblique view and checked the projection in a third camera. These estimates have shared sensor error and do not establish the counterfactual landing.

| Stopped draw and rack | Old horizontal estimate | Independent optical estimate | Estimate from the frozen H2 reader | Optical pitch |
|---|---:|---:|---:|---:|
| 2 IO | 11.06 mm | 2.49 mm | 2.87 mm | −7.87° |
| 3 OI | 10.15 mm | 2.02 mm | 2.09 mm | −7.40° |
| 5 OI | 10.12 mm | 2.23 mm | 2.59 mm | −7.34° |

The [shadow replay](opening-handoff-shadow.json) would have accepted the three blocked transfers and kept the other 21 responses. No extra seat can be credited from replay. An [isolated process](gate-isolation.json) reproduced all 24 decisions, distances, uncertainty radii and workspace vetoes exactly. The first isolated implementation changed intermediate floating point results by a few millionths of a millimeter. Reinstating the original feature batching and evaluation path restored exact reproduction before any live assignment.

On free OI draw 2, the handoff was accepted. The camera fit put the center 0.93 mm from the station with a pitch near zero. By the last ordinary wrist exposure before opening, horizontal error reached +2.03 mm and pitch was −3.90°. The independent settled fit showed −3.99° and 6.56 mm of vertical span. Changing the handoff check alone cannot explain that failure.

## What the follow-up can establish

The [supported-only comparison](../../plans/revision-v21-handoff-live.json) freezes the same pre-opening motor and tests which sensor authorizes PLACE. It uses the earlier H2 development pass on the level support and fresh parents. Both sensors see the same arrival within an attempt. A randomized assignment decides which one is binding. The other cannot issue an action or rescue a rejection. This study is an evaluation of handoff sensing, separate from learning when to switch skills or which model to repair.

[Read the completed handoff experiment](HANDOFF_LIVE.md), including both failures and every newly admitted placement.
