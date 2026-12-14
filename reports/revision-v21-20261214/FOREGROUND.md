# Can the next skill trust the handoff?

**The revised multiview instrument accepted 47 of 48 valid arrivals and accepted no invalid or unmeasured cases.** The supported condition passed the registered development test. In the free condition, every measurable natural arrival was valid. That leaves no evidence for rejecting an invalid free pickup during ordinary operation. The joint qualification stays open. This study stopped at handoff. A [later intervention](HANDOFF_LIVE.md) put H2 in control on supported starts only.

## What changed

The [earlier diagnosis](HANDOFF.md) found an orange-looking region of the fixture touching the wrist crop boundary. A disconnected region could make the [original encoder](../../training/revision_v21/handoff.py) conclude that the held tab was clipped. The [new foreground extraction](../../training/revision_v21/foreground.py) checks the largest connected component and rejects ambiguous, missing and physically clipped views. Training kept the original 48 dedicated handoff examples, sensor-derived references, architecture, 900 updates per model and three seeds. No seating outcome was available. A fresh sensor calibration supplied 26 measurable references in 32 arrivals.

The [primary proposed instrument](../../training/revision_v21/foreground_study.py) uses the refitted multiview head and a check on whether the wrist estimate projects consistently into visible workspace pixels. It can decline a positive decision. It cannot move the predicted center. The actuator, the CARRY calibration and the installed handoff stayed unchanged.

## Natural arrivals

There were 64 fresh starts, eight independent parents per pickup family with four intents per parent. All reached the recorded boundary, where execution stopped. Before reading the challenge references, every prediction was [locked](foreground-locked.json). My blinded digital review of the two views found a visible tab between the fingers in every case. A separate three-view optical procedure measured center position on 53 of 64 arrivals. The 10 mm entry test uses camera estimates and encoder measurements. There was no simulator pose input and no inspector supervision. These observations cannot establish empty-gripper detection.

| Instrument | Valid accepted, free | Valid accepted, supported | Invalid accepted, supported | Unmeasured accepted, free / supported |
|---|---:|---:|---:|---:|
| Installed legacy check | 24/24 | 23/24 | 0/5 | 8/8 and 1/3 |
| Previous learned multiview | 8/24 | 8/24 | 0/5 | 0/8 and 0/3 |
| Revised wrist only | 24/24 | 23/24 | 0/5 | 0/8 and 0/3 |
| Revised multiview | 24/24 | 23/24 | 0/5 | 0/8 and 0/3 |
| Revised multiview with projection check | 24/24 | 23/24 | 0/5 | 0/8 and 0/3 |

For five known-invalid supported arrivals, the checked arm explicitly rejected two and abstained on three. It also abstained on one valid supported case and all 11 unmeasured cases. All blackout, truncation and combined occlusion controls failed to obtain a positive acceptance. The checked arm's median center error was 0.346 mm on the 24 measured free arrivals and 0.713 mm on the 29 measured supported arrivals. Wrist alone measured 0.303 and 0.612 mm. These errors use an independent optical fit that shares the wrist camera.

The revised and previous learned multiview instruments differed in foreground processing and fitted calibration. Acceptance on valid cases increased in all eight parents per family. [Descriptive resampling](foreground-pairs.json) over parents gives +66.7 percentage points on free pickups, constant over these parents, and +62.5 points on supported pickups with a 95% interval from +54.2 to +66.7 points. The installed legacy check tied the accepted-valid total, but it also accepted nine unresolved cases. The projection check changed zero multiview decisions. The available evidence supports better foreground processing. There is no demonstrated advantage of the extra view or veto over wrist alone on the primary counts.

## Separate stress test

The [allocation](../../plans/revision-v21-handoff-repair.json) includes one controlled displacement after each of those 64 ordinary arrivals. A scripted change in joint one moved the held tab before a second image. The direction did not label the case. The independent sensor reference found 55 invalid positions and nine unknowns. The revised multiview instrument explicitly rejected 47 invalid positions and abstained on eight, with no acceptances among the 64 shifted examples. Both pickup families meet the metrics when ordinary and shifted observations are combined. That combined result cannot substitute for the missing natural negatives and gives no learned-action credit.

[Original handoff study](HANDOFF.md) · [Fit](foreground-fit.json) · [Calibration](foreground-calibration.json) · [Locked challenge](foreground-locked.json) · [All readings](foreground-challenge.json) · [Paired analysis](foreground-pairs.json)
