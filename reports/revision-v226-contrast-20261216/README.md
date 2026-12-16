# ReviseWAM 2.2.6 · The grip moved, but the same grasp still worked

16 December 2026 · I-10 · [Explore every attempt](inspect.html) · [Watch the 3 min 54 s replay](paired-replay.mp4) · [Study design](../../plans/revision-v226-contrast.json) · [Reproduction](REPLAY.md)

**The grip prediction gain replicated. The grasp-choice hypothesis failed on this panel.** With all weights frozen, the RGB height difference model reduced error in the predicted grip change by **11.7%** on two fresh setups. Its top-ranked command matched the command-only model on **112/112** initial views. The centered grasp, 0 mm offset at 13 mm height, physically seated **16/16** times. It covered all eight combinations of starting setup, rack and pickup condition with the same action.

**Decision — KEEP.** Retain this task as a regression and as a control for unnecessary revision. End the search for a better forecaster on this particular decision problem. No autonomous repair, promotion, reviewer qualification or planning advantage was earned. The formal D1 and D2 panels and Phase E remain unopened.

## Did changing the pickup change what worked?

The host randomly ordered the seven assigned commands within each setup and rack. Each ran twice free and twice on two level 2 mm supports. Both conditions lacked a pickup stop. The original IO and OI racks had no added central obstruction. All 112 attempts lifted and reached the handoff gate. The maximum within-block pre-motion discrepancy was 0.546 mm in measured XY, 0.331° in axis angle and zero in initial joints. All four blocks passed their registered limits.

The table gives **independently scored seats out of four assigned attempts** in each cell, covering two starting setups and two repeats. The separately locked sensor outcome, confirmed opening followed by clear withdrawal, happened to agree on every trial.

| Offset / height in mm | IO free | IO supported | OI free | OI supported | All |
|---|---:|---:|---:|---:|---:|
| −12 / 13 | 0/4 | 0/4 | 4/4 | 4/4 | 8/16 |
| **0 / 13** | **4/4** | **4/4** | **4/4** | **4/4** | **16/16** |
| +12 / 13 | 4/4 | 4/4 | 0/4 | 0/4 | 8/16 |
| +12 / 17 | 4/4 | 4/4 | 0/4 | 0/4 | 8/16 |
| +22 / 13 | 0/4 | 0/4 | 0/4 | 0/4 | 0/16 |
| +32 / 13 | 0/4 | 0/4 | 0/4 | 0/4 | 0/16 |
| +32 / 17 | 0/4 | 0/4 | 0/4 | 0/4 | 0/16 |
| **All assigned** | **12/28** | **12/28** | **8/28** | **8/28** | **40/112** |

The racks changed which off-center grasps succeeded. Support changed **0/56** paired outcomes at a fixed command, rack, setup and repeat index. All 56 repeat pairs agreed within their condition, with 20 double wins and 36 double failures. No pair reversed even on one setup in the 84 rack-specific directional comparisons. The historical four-offset subset produced the same conclusion.

The best repeated outcome with hindsight covered 8/8 menus. A single constant grasp also covered 8/8. The observed room for improvement over that comparator was **zero percentage points**. More elaborate rack, preparation and rack-by-preparation rules could not improve it. This is a finite-panel finding. The 112 executions share two independent starting setups.

[Sensor results and every pair](sensor-results.json) · [Independent scores](external-scores.json) · [Exact trial order](assignments.json)

## What the robot did on the failures

All 112 runs returned the legacy status `withdrawn`. Only **40** requested jaw opening, opened, sustained the opening and cleared the fixture. On the other **72**, the learned PLACE policy never requested opening. The independent evaluator rejected all 72. Ending the withdrawal routine alone cannot show seating. This result identifies the immediate failure, without establishing whether a different release decision would have been physically safe or successful.

The frozen RGB reviewer called 40 seats and 72 misses. There were **zero clear-withdrawal geometric misses** to challenge its discrimination between a flush seat and a perch. The raw agreement on this panel therefore leaves the blind reviewer requirement open.

The [video](paired-replay.mp4) includes every attempt with both repetitions shown together. The first centered comparison begins around **00:09**, followed by the other centered comparisons around **01:09**, **02:07** and **03:05**. Use the [viewer](inspect.html) to select any of the 28 four-attempt groups and toggle the independent scores.

## Did the previous result hold up?

The two frozen I-09 training conditions and all 18 predictors were replayed without adaptation. The primary comparison uses the previously specified balanced training condition. Values below are mean squared errors in the frozen hand reader's learned coordinates. Four readers are scored separately after averaging seeds. Each independent test setup has equal weight.

| Predictor | Arrival grip, 112 | Change in grip, 56 pairs | Top choice differs from command-only |
|---|---:|---:|---:|
| Command-only neural network | 0.04238 | 0.05180 | 0/112 |
| Training mean per command | **0.03012** | 0.05180 | 0/112 |
| Overall image projection | 0.04131 | 0.05927 | 0/112 |
| Paired image projection | 0.04574 | 0.06160 | 1/112 |
| Neural height correction | 0.03908 | 0.05278 | 0/112 |
| Height difference model | 0.04086 | **0.04576** | 0/112 |

For the height difference model the grip-change error fell by 11.0% on the first setup and 13.0% on the second, consistent with the earlier [11.2% result](../revision-v226-redesign-20261216/README.md). Overall grip error fell 3.6% against the refitted command network. The empirical command mean still gave substantially lower overall error. The height difference model and both command baselines ranked +12 / 17 first on all 56 IO images and −12 / 13 first on all 56 OI images. These are frozen, offline release predictions on the initial views. The experimental host assigned the actions, so 40/112 is the observed seating fraction across assigned interventions. The deployed policy success rate is unmeasured.

An independent optical reconstruction could resolve 64 of the 112 arrival poses. The housing clipped the other 48 exposures at +22 and +32 mm. The 16 measurable setup–rack–command groups had a median height shift of **+2.09 mm**. Thirteen had repeat ranges separated by at least 1 mm and twelve retained this separation under the optical sensitivity check. For the centered action alone, the four mean shifts ranged from +1.94 to +2.09 mm. All four groups retained their separation and every centered attempt seated. No optical pose measurement was passed to the forecaster.

## Evidence boundary and next decision

The [implementation](../../training/revision_v226_contrast/) preserved BC05 GRASP and CARRY, P1 PLACE, the guards, physics, handoff, and RGB reviewer. All 60,243 learned proposals reproduced, with 27,833 GRASP, 12,985 CARRY and 19,425 PLACE calls, zero vetoes, and 5,040 additional fixed settling writes. [Actuator replay](motors.json) reconciled 65,283 writes. No interrupted or substituted attempts occurred. One resource pause occurred before an assignment. The timing check found 12,071 of 60,131 policy write intervals above 33.3 ms. Real-time operation remains unqualified.

[Predictions](forecasts.json) and [rankings](rankings.json) were sealed after collection and before grip decoding. Raw RGB responses were locked at execution. A separate host process scored terminal snapshots only after the sensor disposition was sealed. No privileged value entered a policy, forecast, reviewer, ranking, matching rule or repair choice. The scorer cannot enable a positive decision. The combined suite passed 321 tests. Fresh replays reproduced forecasts, rankings, grip measurements and sensor metrics. The source ledger, actuator trace and external score reconstruction also passed. See the [verification guide](REPLAY.md) and [signed manifest](manifest.json).

For RQ3 the useful role of this case is to test whether a future system **keeps a working strategy despite a real change in its observations**. This run was never an autonomous KEEP trial. A positive repair claim needs a separately justified task where one constant action and simple condition tables leave repeatable losses that another supported action can recover. Establish that need, the independent instruments and the held-out comparison before any further fitting. Do not remove the centered action, restrict the result to a favorable subset or change the fixture to improve this verdict.
