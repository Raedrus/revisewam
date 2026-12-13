# ReviseWAM · Pickup clearance and grasp selection

[Guided film](ReviseWAM-clearance.mp4) · [Continuous three-camera view](ReviseWAM-three-views.mp4) · [Trial verification](verification.json) · [Original study](../revision-qualification-20261212/README.md)

Both videos use Isaac Sim replays of four tested branches. The historical acquisition retained snapshots and traces. For the replay, the original reset images supplied the localization inputs and the original lift-wrist image supplied the held-offset estimator. The same motor code and physical scene ran again in an isolated directory with two new external camera angles and the wrist view. No model fitting, new policy choice or change to the frozen experiments occurred.

The guided film runs for 66.5 seconds at 1080p and 30 fps. Its first slide is shown at half speed. Original wrist and terminal camera stills are labeled. The continuous view runs at one frame per 30 Hz control tick. Each pair is aligned at reset. The shorter branch holds its final frame while its partner finishes. The two comparisons use different reset blocks from separate studies.

| Guided film | Three views | Comparison | Recorded trial IDs |
|---|---|---|---|
| 00:00 | 00:00 | Same +12 mm grasp, 142 mm and 104 mm rack bodies. Guide study, left far lip, block 1. | `738db2985b426d257f0e` and `a62b85cb8c7dbfffbb6b` |
| 00:34.77 | 00:21.77 | Same rack and reset, v3's +12 mm choice and the successful +32 mm alternative. Coverage study, left far lip, block 1. | `4fdded611dd261cfd533` and `775bf5e44c220400d82d` |

The first comparison changed the geometry. None of the three tested commands seated on that standard-rack start. The second comparison shows an avoidable miss on a different start. The +32 mm branch was a tested alternative, not an updated model decision. All four replays matched the original stored encoders, PLACE targets and joint sequences, observation ticks, release diagnostics and terminal verdicts. The two guide trials also matched every logged pickup pose. Coverage did not have a per-tick pickup pose log. The replays are visual explanations of the existing evidence, with no additional trials counted.

The tab-travel bars show displacement along the measured slide axis from light close to the end of the stroke, relative to a 28 mm command. The arrival offsets come from the wrist estimator. The seating scores in the introduction are rounded v3 seat-only scores. A release also requires adequate jaw opening and lateral alignment.

[Reproduction scripts](source/) use the original lab environment. [Intermediate frames and replay receipts](../../outputs/clearance-film-20261212/) remain separate from both sealed studies.
