# Which parts of the learned skills mattered?

Each row used the same two independent reset parents, two racks and four assigned offsets (−12, 0, +12 and +32 mm at 13 mm height). Arms ran in randomized order with fresh real camera measurements from Isaac Sim. There were 128 executions in total. The direct comparison is per start. The gains and losses below count P1 relative to the method on that row. They describe two parents, with multiple related outcomes on each.

| Condition | Lifts | Arrivals | Confirmed openings | Physical seats / 16 | P1 gains | P1 losses |
|---|---:|---:|---:|---:|---:|---:|
| Learned P1 | 16 | 16 | 8 | 8 | — | — |
| Scripted teacher | 16 | 16 | 8 | 8 | 0 | 0 |
| Fixed timed command playback | 16 | 16 | 8 | 4 | 4 | 0 |
| Older learned bc04 | 16 | 16 | 0 | 0 | 8 | 0 |
| One-row actor one00 | 0 | 0 | 0 | 0 | 8 | 0 |
| Fixed donor vision in GRASP | 8 | 8 | 6 | 6 | 6 | 4 |
| Fixed donor vision in CARRY | 16 | 4 | 2 | 2 | 6 | 0 |
| Fixed donor vision in PLACE | 16 | 16 | 0 | 0 | 8 | 0 |

A mask substitutes one fixed demonstration's images and derived visual inputs for that skill. Live joint feedback remains. For GRASP this includes visual localization. The intervention is deliberately disruptive. It tests dependence on the complete visual pathway. It cannot isolate a single learned feature. Four starts favored the GRASP mask, so the full visual input did not help uniformly. The control results are consistent with a feedback-driven library trained to imitate the teacher. The experiment assigns both skill order and intent.

## Two ways a score can be misleading

![Original camera crops from the staged fit set and two matched controls](feedback-evidence.png)

The teacher had eight physical seats. Its script held a new arm target equal to measured joints at the start of settlement. The original event contract requires repeating the previous command for 45 ticks. In all eight openings the new target was stable and the jaw stayed open, yet that exact command continuity check failed. The registered outcome is **eight unknown, eight failures**. The separate physical score is 8/16. Comparing P1's eight sensor credits to zero teacher credits would exaggerate its benefit.

Playback received five positive calls from the incumbent sensor rule. The evaluator found four true seats. On the [partial seat](feedback-evidence.json), the footprint was inside the rack, the gripper clear, the tab stationary and its highest bottom corner **6.05 mm** above the floor. The limit is 1.5 mm. All P1 sensor wins in this control panel survived the independent check.

## Why a successful staged review failed on robot footage

The actual placement leaves the withdrawn gripper in the workspace camera. In the staged task the arm stays at rest. The newer frozen reviewer was run after closure on every settled control pair. Among 32 observed openings followed by withdrawal, the evaluator found 28 seats and four misses. This includes the eight teacher cases as an appearance diagnostic only. The reviewer called zero seats, 31 misses and one unknown. The original P1 result on the eight seats was seven misses and one unknown. This failure would starve an autonomous repair selector of reliable feedback.

Two frozen-input comparisons locate the problem.

1. Exchanging only the upper 80 rows of a 330-row overhead crop lowered mean seat confidence on the eight paired staged presentations from 0.994 to 0.543. In the reverse direction only one live seat was called positive. The upper band alone cannot explain the failure.
2. In each view, preserve the convex hull of every orange-like pixel, plus an eight-pixel margin. Outside it substitute the corresponding pixels from the same attempt's empty-rack image. No simulator masks enter the process. On P1's eight seats, changing just the oblique view recovered zero positive calls. Changing the overhead view recovered five, and changing both recovered eight. Holding the quality flags fixed left all eight recovered. A wider 24-pixel margin recovered six. With the eight-pixel margin across the 32 opening examples the reviewer called the 28 physical seats positive and rejected four misses.

This is sensitivity to visual context including gripper, shading and background. These diagnostic inputs are artificial. Preserving orange pixels does not preserve every geometric cue. The 32 examples were already inspected and cannot serve as evidence of measured transfer, qualification or deployment accuracy. The [prospective secondary comparison](../../plans/revision-v21-review-context.json) fixes the unchanged reviewer and both versions in advance. None are used to grade the independent action study.

[Registered assignments](../../plans/revision-v21-qualification.json) · [Sensor decisions](controls.json) · [Physical scoring](controls-external.json) · [Paired analysis](controls-diagnosis.json) · [Review calls](control-review.json) · [Strip swaps](review-intervention.json) · [Context tests](review-context.json)
