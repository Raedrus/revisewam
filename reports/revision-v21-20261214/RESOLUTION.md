# How close to the seat limit can the cameras decide?

**The earlier perfect result does not extend to the tolerance boundary.** The frozen matched two-view model with a clearance head made 51 correct decisions on 64 executions, abstained on 13 and made no wrong definitive call. All 13 abstentions fell in the narrowest band. Uncertainty is a lost opportunity for feedback and remains in the denominator.

The [protocol](../../plans/revision-v21-boundary.json) chose full execution with the original CARRY and P1 PLACE. There were 16 new parents on IO and 16 on OI, with two symmetric support settings per parent in random order. The old fit, physical environment outside the controlled support, review thresholds and motors remained frozen. Every start reached a clear withdrawal. The 64 [image calls](boundary-predictions.json) and [sensor results](boundary-sensor.json) were locked before the [external audit](boundary-external.json). Actual measurements gave 32 seats and 32 slight perches. Experimenter-set distances are strata only.

| RGB reviewer | Seats found / 32 | Seats called misses | Misses rejected / 32 | False seats | Total unknown | Matched pairs resolved correctly / 30 |
|---|---:|---:|---:|---:|---:|---:|
| Original CNN | 0 | 32 | 32 | 0 | 0 | 0 |
| Contour model with blind visual training labels | 32 | 0 | 0 | 32 | 0 | 0 |
| Broad inspector A1 | 0 | 0 | 0 | 0 | 64 | 0 |
| Matched binary A2 | 29 | 0 | 23 | 0 | 12 | 22 |
| Matched binary and clearance A2 | 27 | 0 | 24 | 0 | 13 | 23 |
| Oblique A2 | 12 | 4 | 32 | 0 | 16 | 11 |
| Overhead A2 | 26 | 2 | 7 | 14 | 15 | 5 |

Of 32 candidate pairs, 30 had both jaw gaps and both fingertip positions within 1 mm. Two were outside the matching limits and stayed in the overall counts. The independent outline reference called all 64 positive, including all 32 perches. The reference itself cannot certify fine height discrimination. The new study uses physics only to evaluate already-locked decisions. No one used it to revise a parameter or authorize deployment.

| Assigned distance either side of 1.5 mm | Binary correct / all | With clearance correct / all | Correct matched pairs with clearance | Mean absolute high-corner error |
|---|---:|---:|---:|---:|
| 0.025–0.100 mm | 5/16 | 3/16 | 0/7 | 0.0254 mm |
| 0.125–0.250 mm | 23/24 | 24/24 | 12/12 | 0.0245 mm |
| 0.275–0.475 mm | 24/24 | 24/24 | 11/11 | 0.0231 mm |

The clearance head changed only three calls. It resolved one missed decision on a perch and lost two correct seat calls to abstention. The matched-pair measure and the individual count favor different variants. Overall coverage for the clearance model was 79.7%, with a descriptive 95% interval of 65.6–92.2% over whole parents. Its mean absolute high-corner error of 0.0242 mm is specific to these fixed rendered views. Neither that error nor 0/32 false seats guarantees safe feedback on other conditions. No threshold has been changed.
