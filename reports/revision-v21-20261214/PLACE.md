# PLACE development screen

**The learned PLACE replacement recovered nine executions lost during withdrawal.** Under matched assigned grasps, physical seating rose from **7/24 to 16/24**. All 16 openings by P1 ended in a clear withdrawal and a seated tab. P0 also opened 16 times. Four of those attempts ended with the fingers reclosed and five hit the withdrawal limit. The additional eight P1 attempts withheld opening.

The [comparison video](place-comparison.mp4) uses the six matched starts from the first recorded draw. It shows actual RGB from the two executions, the applied jaw target and encoder measurement, followed by the settled comparison camera where available. Pairs run on a common control clock with the last frame held during settlement. The independent visual close-up is unavailable after an abort. These are assigned intentions and ordered learned skills in Isaac Sim.

## The experiment

Four fresh reset draws crossed two rack layouts, three horizontal offsets and six policy variants at 13 mm grip height. All 144 attempts were charged. All 24 comparisons per arm met the registered reset tolerances. Repeated layouts, intents and actors on one draw are related. There are four independent reset groups.

| Treatment | Opened | Final clear withdrawal after opening | Final reclosure | Limit abort after opening | Sensor completion | Physically seated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| P0 · incumbent | 16 | 7 | 4 | 5 | 7 | 7 |
| P1 · bounded continuous refit | 16 | 16 | 0 | 0 | 16 | 16 |
| P2 · categorical refit | 16 | 16 | 0 | 0 | 16 | 16 |
| P3 · plus withdrawal corrections | 16 | 16 | 0 | 0 | 16 | 16 |
| P4 · plus a measured opening bit | 16 | 16 | 0 | 0 | 16 | 16 |
| P5 · P3 with a hard override | 16 | 16 | 0 | 0 | 16 | 16 |

The [sensor-only decision](place-screen.json) tied P1 through P4 and selected P1 by the fixed smallest-index rule. P5 was never eligible. The [exact readback](screen-readback.json) precedes [external grading](place-external.json). The two decisions agreed on all 144 starts. Four additional P0 objects met the object-only checks but the gripper failed to clear. They receive zero task credit.

P1 gained nine wins and lost zero against P0. The differences by independent draw were +1, +2, +3 and +3 seats out of six, listed in ascending order. The descriptive whole-draw bootstrap interval was +25 to +50 percentage points around a +37.5-point observed difference. Four groups cannot establish population reliability. The P1 refit updates the recurrent network and the arm and event heads in addition to bounding the jaw. The experiment does not identify which P1 change caused the gain. None of P2, P3, P4 or P5 improved the observed success rate further.

## The remaining obstacle to a world-model claim

Physical seats per four assigned draws for each layout and offset were as follows.

| Layout | P0 at −12 | P0 at 0 | P0 at +12 | P1 at −12 | P1 at 0 | P1 at +12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| IO | 0 | 1 | 2 | 0 | 4 | 4 |
| OI | 0 | 4 | 0 | 4 | 4 | 0 |

The two extreme offsets reverse across fixtures. **The centered choice already seats on all eight P1 layout starts.** The entire three-offset panel therefore offers zero observed headroom over a fixed centered policy. These nominal assigned outcomes cannot establish a benefit from learning which offset to select. Report the centered baseline in every finite-menu experiment.

No clear withdrawal ended in a confirmed geometric miss on this panel. There are no eligible negative geometric labels here. The eight P1 refusals must not enter the seat classifier as geometric failures. A later test needs independent evidence of both classes and genuinely varying best decisions, with the same action rights for every competitor. Never recycle these validation starts for learning.

[Protocol](../../plans/revision-v21-place.json) · [Event and physical diagnosis](place-diagnosis.json) · [Instrumentation](INSTRUMENTATION.md) · [Video chapters and hashes](video.json)

## What actually ran

In a clean directory the frozen actor re-created [all 84,632 motor decisions](screen-policy-replay.json) on the 144 recorded trajectories. This includes all 13,854 proposals of the selected P1 ensemble. Its outputs went through the common actuator guard. During PLACE the incumbent hit the jaw limit on 782 of 5,129 proposals and the selected actor on zero of 5,103. Only the ineligible P5 comparator applied a hold-open override. [Motion audit](motion-diagnosis.json).

The test verifies sensor-to-command reproducibility given recorded observations. The actors learned from demonstrations and corrections. The experimenter assigned the grasp intent and fixed the skill sequence. A selection benefit needs an independent decision experiment. The [event timing study](TIMING.md) measures a separate limitation on predictive rollouts.
