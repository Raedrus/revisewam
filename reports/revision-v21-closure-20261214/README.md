# ReviseWAM 2.1 · Can the robot safely advance from CARRY?

**M2 remains partial. The seven-intent controller did not qualify for PLACE on either pickup condition.** We found where the robot could consider a skill switch, and where its current sensing and calibration prevent such a choice. The run ended at the registered handoff decision. It produced no new seating score.

[Full tables](TABLES.md) · [Original 42-start replay](A1.md) · [Protocol and verification](PROTOCOL.md) · [Frozen decision](A2-decision.json) · [Next-stage enrollment](A3-scope.json)

## What changed since the 30/32 result?

The [previous 30/32](../revision-v21-20261214/HANDOFF_LIVE.md) was a physical seating result for one centered intent on a level support. Here the same frozen candidate faced all seven intents, two pickup conditions and both guide arrangements. Four independent reset groups supplied 112 starts. Every lift passed its encoder check. The controller stopped 21 times before CARRY and completed 91 carries. It never ran PLACE. No trial was replaced.

| Pickup | Starts | Reached station | Valid by optical reference | Invalid | Unknown | H2 would allow PLACE |
|---|---:|---:|---:|---:|---:|---:|
| Unobstructed | 56 | 56 | 32 | 0 | 24 | 32/56 |
| On level support | 56 | 35 | 34 | 1 | 0 | 34/56 |
| Combined | 112 | 91 | 66 | 1 | 24 | 66/112 |

H2 accepted every independently measured valid arrival. It abstained on the only measured invalid one and on all 24 unresolved arrivals. The legacy sensor admitted only 17 of the 34 valid supported arrivals and all 24 unresolved free arrivals. A rule that always admitted would also have admitted the one invalid pose. H2 declined all 91 blackouts, all 91 occlusions and all 91 truncated observations in the separate stress checks.

The [original sensor test](../../plans/revision-v21-handoff.json) requires at least two measured natural invalid arrivals **per pickup family**. Neither had two. The remaining sensor criteria passed, with median center errors of 0.376 mm and 0.769 mm on measurable poses. Given how few invalid poses were observed, the risk of admitting one remains poorly determined. The 24 unknowns cannot be used as negatives.

The [joint motor test](../../plans/revision-v2-acquisition.json) poses a different question. It requires entry on at least 75% of lifts. On this sample, 42 of 56 would be needed for each family. The free and supported runs fell short by 10 and 8 respectively. This comparison illustrates the coverage problem. The independent motor test itself did not run.

## Two different reasons for stopping

**The camera loses sight of one end of the tab.** On free pickups, all 24 commands at +22 or +32 mm put the edge behind the wrist housing at both lift and arrival. The same occlusion defeats the optical reference. The tab was visibly held. Its center was not established. Treating the occlusion as an invalid grip would create artificial negative evidence.

**The motor correction extrapolates.** On supported pickups, 21 proposed corrections exceeded the unchanged 12 mm limit. Five came from (+12, 17), two from (+22, 13), and seven from each +32 intent. The requested shifts ranged from −22.07 to −12.33 mm. These attempts stopped at lift and could never test H2. All 21 fell outside the observed feature bounds of both practice sets. Many in-range commands were also extrapolations, so a simple feature-range filter would discard useful attempts.

A [post hoc calculation](range-diagnosis.json) compared frozen formulas on the exact same lift images after the qualification decision closed. The arrival-only and common-shift versions would each exceed the limit once. The extra image-dependent pre-opening term pushed 20 additional requests over the limit. This explains the change in the guard response. No alternate motion or seat was observed. The [registered diagnostic](range-authority.json) had no power to select a replacement.

## Is there a real decision for the world model?

At a pickup height of 13 mm, all three offsets −12, 0 and +12 passed both the handoff check and optical measurement in all 48 starts. Every group of seven intents had multiple viable handoffs, and the centered choice was always among them. These are descriptive subgroups of the seven-intent study. They do not constitute a new qualified action menu. Seating headroom and fixture-dependent ranking remain unknown.

H2 first found an eligible earlier observation on 66 of 112 starts. The additional camera measurement supported each of those 66 poses. Each had a different non-vetoed first PLACE target from the continuing CARRY command. The opportunity preceded normal CARRY completion by 7–21 ticks, a median 14 ticks or 0.47 seconds at 30 Hz. The median difference between commanded tip positions was 0.72 mm. This measures the separation of two commands. Only CARRY moved the robot. All 66 also qualified at the normal finish. None demonstrates a rescue by switching early.

The early calls come from the same four reset groups as the end observations. No live router selected a skill. The [first-command comparison](B2-command-replay.json) used no future finish time as an input. The [per-start diagnostics](feasibility.json) keep every earlier refusal and every unresolved arrival.

## Four examples from this run

These diagnostic examples were chosen after the records closed. The selection shows each obstacle and the longest recorded switch opportunity. The [source links](examples/links.json) and copied seal lists allow byte checks. The examples are stills from actual simulator cameras.

| Observation | What happened | Unedited views |
|---|---|---|
| Free +32 mm, IO | The wrist housing covered the far end. H2 abstained. | [Wrist](examples/d6be66ced908b6e8ac0f/arrival-wrist.png) · [Workspace](examples/d6be66ced908b6e8ac0f/arrival-workspace.png) |
| Supported +32 mm, IO | The actual correction was −13.52 mm. The older formula gave −8.17 mm in replay. Only the lift was executed. | [Wrist at lift](examples/a12c650a03ff1361391a/lift-wrist.png) · [Workspace](examples/a12c650a03ff1361391a/lift-workspace.png) |
| Supported +32 mm, OI | The optical center estimate was 10.51 mm from the station, beyond the 10 mm limit. H2 estimated 7.59 mm with 4.87 mm uncertainty radius and abstained. | [Wrist](examples/ede6280e5f7833e43ed1/arrival-wrist.png) · [Workspace](examples/ede6280e5f7833e43ed1/arrival-workspace.png) |
| Supported −12 mm, OI | H2 first passed at tick 345. CARRY finished 21 ticks later. | [Earlier wrist](examples/25a7001c4f5228ddb50e/near345-wrist.png) · [Earlier workspace](examples/25a7001c4f5228ddb50e/near345-workspace.png) · [Arrival](examples/25a7001c4f5228ddb50e/arrival-workspace.png) |

## Decision and next test

A3 allocated zero starts. The motor controls, new live reviewer qualification, B1 placement ranking, live switch experiment, policy-matched archive training and autonomous revision remain gated. The study cannot promote the candidate. Phase E remains sealed.

The next experiment should distinguish two repair mechanisms while keeping GRASP, P1 PLACE, H2 and both limits fixed.

1. Use fresh practice across the seven intents to test whether the extra CARRY correction is predictable from the available lift images. Learn a bounded residual only from ordinary wrist and encoder evidence before the first opening request. Keep missing targets missing. Compare against retaining the prior, a common shift and the present conditioned rule. Never force execution past 12 mm. Track whether new calibration also preserves the centered command.
2. Separately test whether the normal views can recover the hidden end from an earlier visible contour or another visible edge. Keep a withheld camera for independent measurement. If both views remain insufficient, record the unsupported region and evaluate a camera change separately. Simply lowering the housing cutoff would mistake the gripper edge for a tab endpoint.
3. Freeze the revised candidate before any new qualification. Obtain support for natural rejection within the intended operating conditions. Keep controlled disturbances and missing visibility separate. Before any routing claim, compare physically authorized early versus continued actions on new matched starts where each can win. Compare the model against a simple first-valid policy as well as the fixed sequence.

These are proposed interventions. A researcher identified the two mechanisms here. RQ3 requires the system to select a useful repair or KEEP on a blind stream and retain earlier performance on independent draws.

## Checks and access

The local readback verified all 112 seals and 37,993 issued command records, including their sensor packets, motor limits and CARRY endpoints. The visual possession judgment covered 157 shuffled image pairs, including 66 earlier observations. I made those judgments before the separate pose fit. All showed a tab between the fingers. This provides no empty-gripper rejection evidence. The 42 old starts remained diagnostic only. The [software suite](tests.log) passed 227 tests. No model, controller, reviewer threshold or simulator parameter was trained or adjusted. No simulator object state, grade, contact or inspector-trained prediction entered the analysis. The reference uses calibrated RGB and encoder geometry.

Run `python3 -B handoff/check_closure_evidence21.py --local` on the experiment host for the full decision and diagnostic checks. Omit `--local` for the portable package. The [protocol](PROTOCOL.md) covers the local data and replay boundaries.
