# ReviseWAM 2.2.4 · Predicting a grasp before the first movement

**The combined model predicted the direction of all 10 usable offset changes. A command average did too.** The combined forecast reduced mean error from 20.11 to 12.93 pixels relative to that simple control. Fast-only prediction reached 13.31 pixels. The 0.38 pixel advantage varied sharply across training seeds. The two-timescale experiment failed its incremental evidence gate.

[Watch the four assigned comparisons](assigned-grasps.mp4) · [Read the protocol](../../REVISEWAM_2_2_4_PROTOCOL.md) · [Check all 42 assignments](assignments.csv) · [Inspect all comparisons](contrasts.csv) · [Verify locally](../../handoff/V2_2_4.md) · [Plan the next decision test](NEXT.md)

![Measured shifts and three-seed forecasts for two offsets across six registered scenes](lift-offsets.png)

## What the robot did

A frozen learned GRASP policy executed the assigned offset and height. A frozen learned CARRY policy then moved the tab to the station. The separate forecast service saw RGB, encoder history, previous target and the public alternatives. It predicted all seven options from a common observation before the first GRASP proposal. It made a separate CARRY prediction at the measured lift. The predictions never controlled which option ran. All 41 executed starts passed the existing sensor handoffs. There were no PLACE calls, seating scores, reviewer calls, policy updates, simulator labels or M5 trials. Handoff success alone cannot measure calibration on failures.

The short model predicts individual motor ticks near two estimated events. The slow model predicts events and the outcome of an entire skill, using six predicted input samples to advance the frozen actor memory across long gaps. This is an upstream prototype of [master §5.3](../../REVISEWAM_2_2_ARCHITECTURE_DESIGN.md#53-dynamics-must-influence-a-decision). It predicts a visible feature of the tab. The full learned hand code, fixture scoring, selection of a skill and revision between attempts remain separate work.

**One lost start.** I omitted an import in the initial collector. The first assigned +12 mm offset at 17 mm height reached reset, then stopped before any forecast, actor proposal or motor command. The signed record retains that charge and its empty write log. I supplied the missing import for the 41 unspent assignments. The original first observation therefore has no forecast. Scene 1 contributes its executed individual measurements but no primary pair. The recovery rule was fixed before the first executed movement. There was no replacement or imputation.

This is a separate **rotation generalization** screen. The original spacing constraints left room for at most one more independent parent in the nominal region. The registered sample uses six disjoint rack-free setups with absolute yaw 4.10°–5.90°, beyond the original 4° limit, under the original translation bounds. Setup and group descriptors stay outside the model. It is inappropriate to pool this with earlier nominal trials as one identically distributed sample.

## Which part of the prediction worked?

Each setup contributes two offset and two height changes. The primary comparison uses the first registered camera exposure of that setup. The table scores the change in the tab's vertical bounding-box midpoint in native wrist pixels, **lower error is better**. Each entry averages within setup, then across setups and seeds. Both endpoints are predicted before pickup. Arrival here is distinct from forecasting after seeing a real lift.

| Forecast | Offset at lift | Height at lift | Offset at arrival | Height at arrival |
|---|---:|---:|---:|---:|
| Action blind | 76.45 | 10.70 | 76.45 | 10.60 |
| Historical command mean | 20.11 | 14.11 | 22.72 | **3.83** |
| Direct endpoint | 16.09 | **8.76** | 14.52 | 4.08 |
| First 18 fast ticks | 13.31 | 15.39 | **10.64** | 4.36 |
| Slow only | 15.09 | 9.67 | 14.40 | 7.86 |
| **Combined** | **12.93** | 15.14 | 11.79 | 11.12 |
| Exchange fast effects across grasps | 70.94 | 24.75 | 83.96 | 34.54 |
| Predict recurrent memory directly across gaps | 23.30 | 12.45 | 13.16 | 6.44 |

Exchanging the imagined effects while keeping the slow features, proposed grasp and readout fixed raised offset error from 12.93 to 70.94 pixels. The model uses those features. Exchanging them can produce inconsistent inputs, so this does not prove the features capture scene-specific physics or improve decisions. Direct memory regression was worse than advancing the real GRU for lift offsets in every seed, although this advantage did not extend to lift height.

**The observed offset shifts were nearly constant.** Across the five matched scenes, −12 → +12 mm moved the tab upward by 97.5–100.5 pixels. +12 → +32 mm moved it upward by 52.5–54.0 pixels. The model could infer direction from the command alone. Height was harder. At offset +32 mm a 4 mm increase in height consistently moved the tab 6.5–7.5 pixels down. The combined model's three-seed mean ranged from 7.1 pixels up to 21.4 down. The error here is substantially greater than the observed variation across scenes. This is a descriptive check on the recorded contrasts and gives no basis for fitting on these trials.

The [39.6 second film](assigned-grasps.mp4) shows all four comparisons on scene 2, [selected during collection](film-selection.json) before scoring. The camera crops play at twice real time, followed by the native lift views. Colored marks indicate each measured midpoint. The predicted shift shown is the mean of three locked forecasts. All error scores use individual predictions before averaging. The video shows assigned experiments under the learned actors, with some recordings reused for different contrasts.

## Decision against the registered gates

| Requirement | Observation | Verdict |
|---|---|---|
| At least 10/12 usable offset pairs with every setup represented | 10/12 pairs on five of six setups. Missing first anchor. | Incomplete |
| Correct material offset direction on at least 75% of assignments | 10/10 usable and 10/12 assigned in each seed. The direct, command, fast and slow controls also reached this. | Pass |
| Beat every required control in every seed and on at least four setups per control | Only three of five setups favored combined over fast and direct. Seed 22203 lost to both. | Fail |
| GRASP duration error no higher than direct | 30.32 ticks versus 15.19, roughly 1.01 versus 0.51 seconds at 30 Hz | Fail |
| Separate height test with at least eight material shifts and at least 75% agreement on them | 10 material pairs. Correct counts were 8, 2 and 10 out of 10 per seed, averaging 66.7%. | Fail |

The interruption alone prevents the full coverage claim. Independent of that, duration and cross-seed performance fail. All three seeds were fixed before motion.

| Seed | Combined offset error | Fast only | Slow only | Direct endpoint |
|---|---:|---:|---:|---:|
| 22201 | 8.02 | 14.24 | 7.82 | 17.41 |
| 22202 | 6.17 | 12.88 | 19.40 | 15.95 |
| 22203 | 24.60 | 12.80 | 18.05 | 14.92 |

The gain over fast only was +6.22, +6.71 and −11.80 pixels across seeds. Averaging seeds and enumerating all 3,125 resamples of five supported parents gave a descriptive 95% range of −2.06 to +2.81 pixels. The gain over direct averaged 3.16 pixels with a range of −0.38 to +6.69. These intervals describe parent variation with the observed seeds. They do not account for a new seed or the missing scene.

**Matching sensitivity.** All 35 starts with the original forecast anchor met the measured limits of 2 mm position, 2° axis and 0.0001 maximum joint difference. Requiring all sibling comparisons gave the same results. Using the first *available* observation of scene 1 only for sensitivity gives 12 offset pairs over six scenes, 12.30 pixels combined versus 12.76 fast only and 15.97 direct. Height agreement rises to 69.7% on 11 usable pairs. The missing attempt stays missing.

## How well did the two clocks work?

| Event predicted at skill entry | Mean error in ticks | Within four ticks |
|---|---:|---:|
| GRASP finger gap below 35 mm | 5.37 | 43.9% |
| GRASP upward pass through 50 mm | 8.02 | 31.7% |
| CARRY peak horizontal speed | 2.73 | 78.0% |
| CARRY slowing to half speed | 0.98 | 100% |

Each marker occurred in 41 invocations. Each forecast used at most 18 detailed motor ticks, against measured mean durations of 247.8 ticks for GRASP and 114.5 for CARRY. The nine-tick windows often missed the GRASP landmarks. A more accurate CARRY clock still did not establish more accurate endpoints. These data cannot isolate timing error as the cause of the forecast errors.

| Measured entry and outcome | Combined | Direct | Fast only | Slow only |
|---|---:|---:|---:|---:|
| GRASP entry → lift midpoint, px | 19.16 | 21.94 | 31.47 | 20.79 |
| GRASP entry → arrival midpoint, px | 24.36 | 30.67 | 30.47 | 16.58 |
| GRASP final jaw gap, mm | 2.57 | 1.19 | 0.75 | 4.45 |
| CARRY entry → arrival midpoint, px | 19.82 | 14.58 | 9.58 | 14.86 |
| CARRY final jaw gap, mm | 1.73 | 1.07 | 1.78 | 1.53 |
| CARRY duration, ticks | 10.44 | 9.81 | 7.88 | 6.92 |

All individual endpoint rows include 41 real executions, including those on scene 1. The CARRY actor had just one destination. No comparison can show which CARRY action to choose.

## Evidence and implications

The six bundles were trained on 84 permissible historical GRASP and 80 CARRY invocations. There were 82 logged predictions for the executed skills, 10,159 GRASP and 4,693 CARRY actor calls. Each actor output replayed exactly. Each of the 14,852 bounded commands matched its simulator readback. Registration and signing establish a reproducible chain for the recorded run. They do not turn a visible proxy into a task outcome.

- [Fit sources](fit-authority.json), [models](models.json), [motion authority](motion-authority.json), [schedule](schedule.json), [signed allocation](v224-timescales-allocation.json) and [closed roster](v224-timescales-sources.json)
- [First-slot charge](interruption.json), [readout amendment](interrupted-readout.json), [prediction lock](prediction-lock.json) and [dispatch receipts](dispatch.json)
- [Sensor measurements and all forecasts](evidence.json), [registered metrics](assessment.json), [video receipts](assigned-grasps.json) and [verification](verification.json)

**Decision.** Preserve the mixed forecaster as a research comparison. Keep the direct, fast-only and command controls. Do not promote the mixed model, pick a favorable seed, enlarge the cohort retrospectively or start another motor tuning cycle. The [next study](NEXT.md) should establish whether predicted hand differences matter to actual placement under the frozen skills. Qualified old-task feedback, policy-compatible placement data and independent route practice remain prerequisites. RQ1, full RQ2, RQ3 and Phase E are open.
