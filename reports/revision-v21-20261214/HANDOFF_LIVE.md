# What changed when the learned handoff controlled entry to PLACE?

**The robot seated 30 of 32 supported starts with the new sensor and 24 of 32 with the old one.** The new sensor prevented unnecessary stops. All 63 arrivals that could be examined were acceptable, so a rule that let every arrival through would have made the same decisions on these recordings. This trial cannot show whether the learned check protects the robot from bad handoffs. It also failed the registered test of repeated gains.

[Registered comparison](../../plans/revision-v21-handoff-live.json) · [Assignments](gate-assignments.json) · [Live controller](../../training/revision_v21/gate_live.py) · [Predictions](gate-predictions.json) · [Sensor record](gate-sensor.json) · [Independent physical scores](gate-external.json)

## What the robot decided

I restricted the comparison to the pickup family that passed the [earlier handoff test](FOREGROUND.md). Every start used a 2 mm support, a stop at 16 mm and the centered grasp intent (X = 0 mm, Z = 13 mm). IO and OI reverse the guide arrangement. The 16 independent reset groups each contributed both racks and both treatments. All 32 pairs passed the reset match. Each arm ran a fresh grasp, carry and, if admitted, placement. No retries were available. Matching the reset cannot make two physical grasps identical.

The same learned GRASP, [pre-opening CARRY calibration](OPENING.md) and P1 PLACE weights ran in both arms. At the end of CARRY both checks read the same observation. Only the assigned check could admit the next skill. The new H2 estimate uses wrist and workspace images and five joint readings. Only the independent optical measurement uses the extra oblique camera. The controller still specifies the order of the skills.

The [isolated rehearsal](gate-isolation.json) reproduced all 24 earlier decisions before enrollment. No grades or reviewer outputs changed a controller. The [blind-trained RGB reviewer](CLEAN_FEEDBACK.md) finished its calls before the independent simulator audit. The original inspector-trained models remained frozen and outside the decision path.

## All starts, including the stops

| Rack | Old seats | H2 seats | Matched gains | Matched losses | Gains on both racks for the same group |
|---|---:|---:|---:|---:|---:|
| IO | 13/16 | 15/16 | 3 | 1 | |
| OI | 11/16 | 15/16 | 5 | 1 | |
| Combined | 24/32 | 30/32 | 8 | 2 | 0 of 16 |

The physical difference was +18.75 percentage points. Seven reset groups gained one seat, one lost one and eight were unchanged on balance. One of the unchanged groups gained on one rack and lost on the other. An exploratory two-sided sign test on eight non-tied groups gives p = 0.0703. The prespecified repeatability test required at least two groups with a gain on both racks. **Zero qualified.** The two rack results share the same reset groups.

The original check rejected six arrivals and could not measure two. All 24 of its admissions seated. H2 admitted 31 and all 31 completed withdrawal. One perched. The other H2 failure came before CARRY on draw 6 OI, where the [requested shift](handoff-examples/4b3e9e049638fabccecc/outcome.json) was −13.33 mm, beyond the unchanged 12 mm limit. The [lift view](handoff-examples/4b3e9e049638fabccecc/lift-wrist.png) is the last available wrist image for that case. The controller abstained. Both failures count.

The sensor ledger independently credited 30 and 24 seats. It identified six definite paired gains and two losses. Two old checks returned unknown and blocked dispatch. The physical task counts both as uncompleted attempts, explaining why that comparison has eight gains. The withheld optical measurement put all 63 arrivals within the 10 mm entry tolerance. H2 would admit every one, including where it ran in shadow.

## All seven H2 admissions the other check would have stopped

These rows compare two decisions on the **same arrival** with H2 in control. They answer a different question from the matched gains above, which compare **separate executions**. Six admissions seated and one failed. The links preserve the original camera bytes with the corresponding slot seals. The draw numbers match the zero-based assignment ledger.

| Draw | Rack | Old check | H2 distance | Withheld optical distance | Outcome | Original frames |
|---:|---|---|---:|---:|---|---|
| 2 | OI | Blocked | 1.84 mm | 1.73 mm | Seated | [Arrival](handoff-examples/aad9041eaa5fa22055a5/arrival-comparison.png) · [Settled](handoff-examples/aad9041eaa5fa22055a5/settled-comparison.png) · [Workspace](handoff-examples/aad9041eaa5fa22055a5/settled-workspace.png) |
| 3 | OI | Blocked | 1.70 mm | 1.61 mm | Seated | [Arrival](handoff-examples/a09f1a9655899948a52a/arrival-comparison.png) · [Settled](handoff-examples/a09f1a9655899948a52a/settled-comparison.png) · [Workspace](handoff-examples/a09f1a9655899948a52a/settled-workspace.png) |
| 7 | IO | Blocked | 1.59 mm | 1.35 mm | Seated | [Arrival](handoff-examples/18d11c650033b9c46132/arrival-comparison.png) · [Settled](handoff-examples/18d11c650033b9c46132/settled-comparison.png) · [Workspace](handoff-examples/18d11c650033b9c46132/settled-workspace.png) |
| 7 | OI | Unknown | 1.71 mm | 1.28 mm | Seated | [Arrival](handoff-examples/457d6d09427cbf1af375/arrival-comparison.png) · [Settled](handoff-examples/457d6d09427cbf1af375/settled-comparison.png) · [Workspace](handoff-examples/457d6d09427cbf1af375/settled-workspace.png) |
| 8 | IO | Blocked | 1.40 mm | 1.17 mm | Seated | [Arrival](handoff-examples/b555cc72a481b4a42b2a/arrival-comparison.png) · [Settled](handoff-examples/b555cc72a481b4a42b2a/settled-comparison.png) · [Workspace](handoff-examples/b555cc72a481b4a42b2a/settled-workspace.png) |
| 11 | IO | Unknown | 1.23 mm | 0.70 mm | **Miss** | [Arrival](handoff-examples/2180bd158a443b562190/arrival-comparison.png) · [Settled](handoff-examples/2180bd158a443b562190/settled-comparison.png) · [Workspace](handoff-examples/2180bd158a443b562190/settled-workspace.png) |
| 13 | IO | Blocked | 1.99 mm | 1.93 mm | Seated | [Arrival](handoff-examples/1193264af2d1aa4a47a1/arrival-comparison.png) · [Settled](handoff-examples/1193264af2d1aa4a47a1/settled-comparison.png) · [Workspace](handoff-examples/1193264af2d1aa4a47a1/settled-workspace.png) |

On draw 11 IO the gripper opened and cleared the rack. The tab failed both the flushness and footprint checks. Its arrival center was well inside tolerance. This is why an entry decision and a seating verdict must remain separate.

[Watch the prespecified first group](gate-comparison.mp4) · [IO final views](gate-IO.png) · [OI final views](gate-OI.png) · [Command replay](gate-replay.json)

The movie shows the four executions of draw 0. Both checks agreed and all four seated. The camera schedule selected this group in advance. None of the seven changed decisions has a full-rate movie. Replay recovered 2,428 motor decisions with zero overrides. The [other comparison movie](opening-comparison.mp4) shows two failures and a seat on the first supported IO example.

## Decision

Keep the current candidates separate. The earlier CARRY study lost a free pickup and failed its repeatability test. The new handoff improved observed completion on this narrow family, with no way to estimate rejection on the revised motor's natural bad exits here. The earlier sensor challenge included invalid supported entries under a different calibration. An [earlier-exposure study](CLEAN_FEEDBACK.md) still found no measurable invalid natural free exits. A prematurely interrupted carry cannot be counted as one.

The next useful test is whether a single candidate can preserve free starts and reject naturally poor arrivals under its own policy. Freeze one candidate and its operating range before a new, disjoint seven-intent qualification. Compare the handoff to the original and to unconditional admission in shadow, retaining all abstentions. Require both classes of reference examples for each claimed family, run the individual motor controls and preserve the old wins. Exclude a family with insufficient evidence. Do not retune on this panel. Before an M3 ranking experiment, demonstrate a choice where each alternative repeatedly wins under equal authority. The earlier [action panel](CONTRAST.md) had no such headroom.

During post-run inspection, memory pressure stopped the audit after the predictions, command replay and all 64 slot seals were complete. The [recovery record](gate-readback-incident.json) binds those exact files. Only the sensor readback and grading were restarted. No simulation, prediction or fit was rerun.
