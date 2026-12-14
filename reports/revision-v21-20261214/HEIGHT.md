# Does changing the pickup height rescue the supported start?

**No rescue on this menu.** With fixed GRASP, CARRY, the old handoff and P1 PLACE, every free pickup seated. No supported pickup did. Moving the fingers higher also increased how often the handoff check stopped the attempt.

The [plan](../../plans/revision-v21-height-probe.json) fixed the horizontal intent at zero and crossed four fresh reset parents with two supports, two guide arrangements, two repetitions and three heights. All 32 three-choice groups matched, giving 96 executed starts. The criterion required the same alternative to rescue the same setup and guide arrangement on both repeats in at least two independent parents.

| Pickup | Height in mm | Starts | Handoff stopped | Open and clear | Physical seats |
|---|---:|---:|---:|---:|---:|
| Free | 13 | 16 | 0 | 16 | 16 |
| Free | 15 | 16 | 0 | 16 | 16 |
| Free | 17 | 16 | 0 | 16 | 16 |
| Supported | 13 | 16 | 2 | 14 | 0 |
| Supported | 15 | 16 | 8 | 8 | 0 |
| Supported | 17 | 16 | 14 | 2 | 0 |

For each rack separately all three heights tied at 8/8 free and 0/8 supported. Every fixed height earned 16/32. Even a selector given the outcomes afterward could only seat 16/32. There were zero paired gains or losses and zero repeated rescues. Only 17 groups had known optical results for all three heights. A handoff stop counts as no seat in the task denominator. It supplies no evidence about how the tab would have landed if released.

## How the calls were checked

The [frozen reviewers](height-predictions.json) closed before the blind optical read and independent scoring. On the 72 completed withdrawals the anonymous assistant read agreed with the separate optical reference on 48 seats and 24 misses. This was an algorithmic cross-check, without a human panel. A1, the primary broad reviewer, its visual-only control and both matched dual-view reviewers gave the same 72 decisions. The old CNN missed all 48 seats. Each single-view matched reader abstained on all 24 misses. The [sensor record](height-sensor.json) retains the stopped attempts and the [independent audit](height-external.json) agrees on the 72 observed outcomes.

This result limits claims about choosing among the three tested heights with these actors. It leaves other horizontal and vertical combinations untested. The separate [CARRY pilot](../../plans/revision-v21-carry-residual.json) uses its own practice and assessment starts. No height observation, score or reviewer output entered that fit.
