# What two ordinary RGB views can establish

This study tests a reviewer fitted from blind image labels and camera calibration. It never reads simulator measurements during fitting or inference. The [isolated process](../../training/revision_v21/face_isolation.py) contains only the reconstructed visual classifier and optical reference. The original permission for inspector-supervised initialization applies to earlier comparison models only. The [protocol](EXTENSION_PROTOCOL.md) explains the fit and the input restrictions.

## Fresh staged qualification

There were 24 independently assigned scenes on each rack, including dim views, empty racks, obstructions, upright tabs, rotated tabs, perches and nominal placements. All [predictions](face_stage-predictions.json) were fixed before the anonymous paired-camera reading. The first reading was an assistant visual judgment. The separate template matcher supplied a second judgment. The [consensus ledger](face_stage-sensor.json) marks disagreements and ambiguous cases unknown.

| Rack | Both calls known / assigned | Correct on known pairs | Known seats | Known misses | False seats on known misses |
|---|---:|---:|---:|---:|---:|
| IO | 20/24 | 20/20 | 8 | 12 | 0 |
| OI | 20/24 | 20/20 | 8 | 12 | 0 |

Both the broad visual-only classifier and the surface check passed the staged threshold, with identical decisions. The optical reference was unknown on eight frames. The candidate rejected four of those and abstained on four. The [independent audit](face_stage-external.json) found 16 real seats among the positive calls and one further seat among the abstentions. That grading supplied no target.

## Fresh pairs near the physical threshold

The [separate precision challenge](face_resolution-predictions.json) used 32 new matched gripper poses with two different supports per pose. No motor credit is available. The 64 actual measured outcomes included 32 seats and 32 perches. The broad visual-only classifier called every case seated. The new check made two correct seat calls, five correct rejections and **57 abstentions**. No definitive call was wrong. With only seven definitive answers, the reviewer cannot establish reliable fine-height perception.

| Assigned distance to 1.5 mm | Correct seat calls | Correct rejections | Unknown / 16 |
|---|---:|---:|---:|
| 0.05 mm | 0 | 0 | 16 |
| 0.10 mm | 0 | 0 | 16 |
| 0.25 mm | 0 | 0 | 16 |
| 0.50 mm | 2 | 5 | 9 |

A top-surface fit was available on 60 of 64 cases. The main source of missing decisions was uncertainty. The optical reference learned a 0.507 mm buffer from the training positives, larger than any of the tested distances. We kept it fixed. A [different earlier assessment](RESOLUTION.md) used a different grid, executed trajectories and an initially simulator-supervised reviewer. Do not compare their absolute rates as a paired effect of supervision. The [new external scores](face_resolution-external.json) are held out and cannot be used for threshold tuning.

## What the timing probe says about the handoff

The [wider-heading sensor study](../../plans/revision-v21-entry-timing.json) assigned three legal pickup intents per parent over eight unobstructed resets at ±10°, ±18°, ±26° and ±34°. Three starts hit lift command limits and one lift timed out. All 24 count. Twenty complete CARRY episodes yielded both an ordinary arrival and an earlier observation. The earlier view came from 24–26 ticks before the actor's finish and was chosen afterward for analysis. It is a real camera exposure. The endpoint time is unavailable to an online router.

All 40 anonymous wrist and workspace pairs showed the tab between the fingers. The independent pose procedure measured 38. The [frozen sensor calls](entry_timing-entry-predictions.json) preceded blind interpretation. Both readings from the previously qualified supported-family instrument had zero measured false acceptances.

| Observation | Optically valid | Optically invalid | Unmeasured | Accepted | Explicitly rejected | Abstained |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary CARRY finish | 19 | 0 | 1 | 18 | 0 | 2 |
| Earlier in the same movement | 0 | 19 | 1 | 0 | 18 | 2 |

The installed check also rejected every measurable premature handoff. The new one accepted one fewer valid handoff at the finish. This [measurement](entry_timing-entry-assessment.json) supports a distinction between being in transit and being close to the station. It does not show that a planner recognized the best moment to switch. The wider-angle test again lacks invalid natural exits. An earlier camera frame, an imposed displacement and a failed lift cannot stand in for a bad handoff at normal termination.

## Sixty decisions on executed placements

**The visual-only control and the new top-surface check both passed the live development criteria on the ordinary racks.** The two systems gave identical judgments on this cohort. Each rack contributed 16 new reset parents, each crossed with a free pickup and a supported pickup. These were ordinary executions with **original CARRY**, the installed handoff and P1 PLACE. The experiment asked whether the instruments could judge the outcome, independently of the later motor improvements.

| Rack | Starts | Stops before PLACE | Eligible releases | Both readers and blind reference agreed | Seats | Clear misses |
|---|---:|---:|---:|---:|---:|---:|
| IO | 32 | 2 | 30 | 30 | 16 | 14 |
| OI | 32 | 2 | 30 | 30 | 16 | 14 |

All [image predictions](face_live-predictions.json) were locked before blind review. All 60 available judgments agreed between the assistant and the separate optical matcher. The [sensor qualification](face_live-sensor.json) passed on both racks. The [later physical audit](face_live-external.json) confirmed all 32 seats and all 28 clear misses. Four supported attempts had no release image, giving 60 decisions over 64 starts. A missing opportunity does not count as a correct rejection.

The 32 seats all followed free pickups. Every observed miss followed a supported pickup. Thus success is confounded with the pickup condition on this panel. The visual input contains no condition tag, but the distribution can still make recognition easy. The precision test above separates this broad success from the difficult case of a tab resting just above the tolerance. Zero observed errors on 28 ordinary misses is compatible with a nontrivial failure rate.

### How reliable was the entry measurement on the same executions?

The [frozen shadow estimates](face_live-entry-predictions.json) covered all 64 CARRY exits. All 64 anonymous wrist and workspace pairs showed a tab between the fingers. The [withheld-view optical check](face_live-entry-assessment.json) measured a pose on all of them. The old handoff was binding in this panel.

| Pickup | Valid poses | Invalid poses | Old sensor accepted valid | New sensor accepted valid | New sensor accepted invalid | New median center error |
|---|---:|---:|---:|---:|---:|---:|
| Supported | 30 | 2 | 28 | 30 | 0 | 0.256 mm |
| Free | 32 | 0 | 32 | 32 | No negatives available | 0.228 mm |

The new sensor abstained on both invalid supported handoffs. It passed the separate sensor criterion on that family. The free family still lacks the two required invalid terminal examples. These data cannot establish whether the two extra supported admissions would have seated. Only a separate intervention where the new sensor actually controls entry can measure an effect on placement. The [registered comparison](../../plans/revision-v21-handoff-live.json) does that with a different, frozen CARRY calibration and entirely fresh groups.

The [completed intervention](HANDOFF_LIVE.md) reports the results and separates paired physical outcomes from decisions on a single arrival.
