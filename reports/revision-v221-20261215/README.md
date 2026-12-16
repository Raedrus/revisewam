# ReviseWAM 2.2.1 · Candidate A opportunity screen

**Stop here. Candidate A failed the preregistered opportunity screen.** The two layouts favored different grasps in independent scoring. One direction lacked repeatable wins, and the frozen RGB reviewer abstained on every physical seat. Neither the actor nor the reviewer was changed. No new training, M2 repair, model promotion or confirmation followed.

[Watch the seven side-by-side comparisons](seven-grasps.mp4) · [Every attempt](starts.csv) · [All fixed actions](fixed-actions.csv) · [Protocol](../../REVISEWAM_2_2_1_PROTOCOL.md) · [Verification guide](../../handoff/V2_2_1.md)

## What was tested

Could the robot improve seating by choosing a different grasp according to what it sees? We measured the available choices before fitting a planner. Four independent reset groups each contributed two layouts, seven targets and two repeats. The resulting 112 starts include every failure, refusal and unknown. All 112 passed the reset compatibility check against the first sensed reset and the stricter all-sibling check.

The harness assigned an intent and the order GRASP, CARRY, PLACE. The trained actors proposed the arm and finger commands. No instructor, retry or scripted release was present. This design measures the opportunities available to a selector. It cannot establish that a WAM chooses the correct grasp, routes skills autonomously or learns to revise itself.

The [frozen actor](authority.json) is the unpromoted extra_demo bundle from [the earlier qualification](../revision-v22-release-20261215/QUALIFICATION.md), including its original two-axis CARRY, optical handoff and RGB-only reviewer. Later CARRY changes were excluded. That earlier study's retention failure stands. The supported flat2 preparation and existing reset range were retained. Four disjoint groups were available without widening the range.

## What changed in the scene

The [setup](../../sim/revisewam_v221/candidate_a.py) adds two visible overhangs on the negative Y side. Their lower and upper heights are 50 and 66 mm. One spans −3 to +3 mm along the station, and a wing spans −40 to −10 mm on IO or +10 to +40 mm on OI. The inner edge is 16 mm from the centerline. The nominal tab half-width is 12 mm. The underlying keyed seat and its terminal envelope are unchanged. The bars and the existing guides vary together, so this is a comparison of complete layouts.

![Native RGB and actual policy-sized rack crops](rack-views.png)

The largest difference within a layout was 4.40 RGB levels RMS across the matched groups. The smallest between layouts in the same group was 26.14. The cameras carried a visible distinction. This test does not show what a trained decision model extracts from it.

## Primary result under the frozen RGB rule

| Outcome | IO | OI | All |
|---|---:|---:|---:|
| Assigned | 56 | 56 | 112 |
| Lift measured | 56 | 55 | 111 |
| Entered PLACE | 48 | 45 | 93 |
| Opening measured | 31 | 10 | 41 |
| Eligible open and clear withdrawal | 24 | 7 | 31 |
| Known review on eligible withdrawal | 8 | 3 | 11 |
| Confirmed sensor seats | 0 | 0 | 0 |
| Physical seats after lock | 15 | 4 | 19 |

The [sensor verdict](sensor-verdict.json) had zero confirmed wins, 91 known failures and 21 unknown task outcomes. The 31 reviewable releases yielded 11 clear misses and 20 uncertain calls. One additional attempt had an unconfirmed opening. Eligible review coverage was **33.3% on IO and 42.9% on OI**, below the required 85% on each. There were no confirmed seats for either layout. Only one of eight menus had all failures known. In seven menus at least one trial was uncertain.

The best fixed grasp and the per-menu hindsight envelope both had 0/16 confirmed credits. Crediting all seven unknowns for the most favorable fixed alternative lowers the adverse headroom to −7/16. This conservative comparison expresses missing evidence. It is not a measured loss by a planner. No action pair qualified in both directions.

[See all 112 sensor outcomes and physical discrepancies](opportunity.png). Each dot marks a difference in credit.

## What the independent score rules out

The [independent evaluator](independent-score.json) counted 19 physical seats in 112 starts (17.0%). Forty attempts reached the terminal snapshot. The other 72 received zero credit without inventing a geometric label. The scorer was allowed to inspect the simulator only after the optical locks. No grade entered the actor, handoff, reviewer, model selection or training.

![Physical seats by action and paired repetition](physical-repeats.png)

The +22 mm grasp at 13 mm height seated **6/8 on IO and 0/8 on OI**. The −12 mm grasp at the same height seated **0/8 on IO and 3/8 on OI**. The primary rule required two wins against two known losses on at least two independent groups in each direction. The positive grasp won both repeats in IO groups 1 and 3. The negative grasp did so in OI group 4 alone. No other pair achieved the required reversal. The result is unchanged with stricter reset matching.

As a diagnostic, the best fixed physical action achieved 6/16. A hindsight choice using the best repeat count in each menu achieved 11/16, a gap of 31.25 percentage points. A descriptive layout lookup using the other three groups to rank grasps reached 9/16. Both calculations use recorded outcomes and the latter explicitly groups by the experimental layout. Neither is a sensor-only deployed model or a new execution. The diagnostic gap cannot override the failed sensor or repeatability gates.

The intervening motor events also differ. For +22 mm at 13 mm both layouts reached PLACE on 8/8 starts. The gripper opened and withdrew clear on 8/8 IO starts and 0/8 OI starts. For −12 mm IO had zero measured openings across eight entries. On OI six of eight entered and opened, but only three withdrew clear. This identifies where attempts diverged without attributing contact to a particular part. A reviewer repair alone could not supply the missing repeated physical wins.

## Why the reviewer credited zero

The [post-lock diagnostic](reviewer-diagnostic.json) reproduced every optical call on all 40 terminal packets without changing a threshold. The initial visual classifier proposed seat on 18 of the 19 physically seated cases and unknown on one. The required top-face check could not verify any. In 15 the inspection view's largest segmented contour was smaller than the frozen 600 px² threshold while the workspace contour was available. In four both contours passed extraction and the joint fit rejected the pose. No physical seat was labeled a definite miss. The absence of false positive seats here is uninformative because there were no positive calls.

![Two physical seats and their actual top-face masks](inspection.png)

These illustrations are the first observed case of each diagnostic category, chosen after scoring. [The inspection receipt](inspection.json) lists all contour areas and selection identifiers. They are separate from the preselected movie. The evidence isolates a failure of surface extraction and fitting on these views. It does not isolate lighting, shadow or occlusion as a unique cause.

## Reproduction and stopping point

The [video](seven-grasps.mp4) contains 14 actual attempts, the first repeat of every target in group 1 on both layouts. At **1:01** the +22 mm pair begins. Near **1:15** the IO tab is physically seated and the reviewer says uncertain. The OI arm times out. Playback runs at 2× with held endpoint images. All [chapter times](seven-grasps.json) are bound to the assignment list.

The [pre-motion plan](../../plans/revision-v221-candidate-a.json), [assignment manifest](assignments.json), [readout implementation lock](readout-authority.json), [RGB commitments](blind-lock.json) and [verification receipt](verification.json) separate the stages. The readout implementation was frozen during acquisition before the roster was opened. Independent workers replayed every original proposal and RGB judgment. The 64,397 policy calls included 23 terminal vetoes. There were 64,374 learned writes and 1,800 settlement holds, totaling **66,174 verified actuator writes**. The normal guard clamped at least one component on 3,286 calls.

This was a single development screen. No fixture variants, training updates, further M2 studies or sealed confirmation trials were run. The result does not establish RQ1, RQ2 or RQ3. The open research question is whether a visible condition can reliably reverse a feasible choice while preserving enough independent feedback for revision.
