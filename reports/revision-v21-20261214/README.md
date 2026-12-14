# ReviseWAM 2.1 development record

**Scope** · This is a development build. M5 has no execution authority. The [design](../../REVISEWAM_2_1_ARCHITECTURE_DESIGN.md) is preserved byte for byte. The [feedback amendment](../../REVISEWAM_2_1_FEEDBACK_AMENDMENT.md) changes initial reviewer supervision. The [training clarification](TRAINING_BOUNDARY.md) keeps those fits frozen and requires every subsequent adjustment to exclude inspector information. Read the [implementation handoff](../../handoff/V2_1.md) for audit commands and the local archive boundary.

**M1 passed. M2 remains partial.** See the [milestone check](VERIFICATION.md) for the evidence behind each decision. The original six-hour allocation closed with 1,766 starts across 404 reset groups, one charged interruption and no confirmation use. Later experiments have disjoint assignments and separate authority.

## Latest result and decision

**The learned handoff controlled whether PLACE could start. It seated 30 of 32 supported attempts against 24 of 32 with the old check.** This was a centered grasp on a 2 mm support with a 16 mm stop. Both arms had identical motor weights. Six of seven additional admissions seated. All measured arrivals were valid. No reset group gained on both racks, where the protocol required two. The result establishes an improvement on these starts only. See the [full matched results and all seven changed decisions](HANDOFF_LIVE.md) and [first-group video](gate-comparison.mp4).

The [preceding CARRY experiment](OPENING.md) learned from wrist exposures and joint samples before opening. The three arms seated 17, 19 and 20 of 24. The best aggregate result lost a free start. [Watch two perches and a seat in the first supported IO comparison](opening-comparison.mp4). The [new RGB-only feedback test](CLEAN_FEEDBACK.md) correctly identified 32 seats and 28 misses after withdrawal on 64 fresh starts. Four starts stopped before placement. On a separate fine-height challenge it abstained on 57 of 64 images.

The [separately registered continuation](EXTENSION_PROTOCOL.md) added 360 starts. In total, 2,126 starts across 558 reset groups include practice, sensor-only captures, controls, incomplete attempts and full tasks. The overall count cannot be used as a seating denominator. The next decision is whether one policy can keep earlier wins and reject bad handoffs across its claimed operating range. Live planning and autonomous revision remain unqualified.

## The original experiment in brief

The old PLACE sometimes opened and then reclosed during withdrawal. On the 24-case development screen, the bounded continuous refit P1 kept all seven old wins and added nine. The more complex variants tied it. The prespecified tie-break selected P1. In a second sample with seven intents the selected actor seated 15 of 42. It completed every confirmed opening and withheld opening on the other 27 attempts. The centered intent seated on all six of its draws. The robot still has to show that a model can choose better than that simple default.

That change exposed a measurement problem. A staged image reviewer that looked reliable in isolation missed all 64 actual seats on a separate 96-attempt transfer test. It called the 32 closed-gripper failures seats. The motor checks prevented those false credits. Replacing a bad reviewer can improve the feedback available to learning while leaving every physical outcome unchanged.

A controlled experiment then matched gripper positions while changing how high the tab rested. On 128 fresh executed trials the robot seated 64 and left 64 perched. The original reviewer called every case a miss. Both new matched models recognized all 128 outcomes. The [video](inspector-comparison.mp4) shows the same executions and the separate decisions. These are controlled supports with a substantial distance between the two classes. The [full results](INSPECTOR_RESULTS.md) separate object recognition, readiness to provide feedback and physical success.

On the unmodified racks the four-intent comparison exposed 27 actual misses after opening and withdrawal. The centered grasp already achieved every available win on this menu. The [camera diagnosis](CONTRAST.md) localizes a large supported-pickup error to the existing CARRY endpoint estimate.

Changing [pickup height](HEIGHT.md) rescued none of those difficult setups on a fresh 96-start panel. A [new CARRY calibration](CARRY.md) learned from 24 pickups ending before PLACE. On supported starts, mean absolute optical alignment error fell from 5.87 to 0.33 mm at the practiced gap and from 3.36 to 0.47 mm at a different gap. In each study the changed policy gained three seats in twelve attempts. Neither demonstrated repeatable improvement across both racks. The [side-by-side video](carry-comparison.mp4) shows all variants on the first recorded parent, including supported failures.

The [narrow reviewer challenge](RESOLUTION.md) showed where the earlier 128/128 result breaks down. The frozen clearance head gave 51 correct answers and abstained 13 times on 64 new attempts. The blind template reference and the blind-label-only contour model both missed all 32 perches. The [subsequent motor](../../plans/revision-v21-opening.json) and [visual](../../plans/revision-v21-face.json) protocols use only sensor evidence to change parameters.

## What is learned and who decides?

- GRASP and CARRY use learned recurrent imitation policies. The later motor studies recalibrate the CARRY target from lift RGB while keeping the recurrent weights fixed. PLACE is a refitted ensemble. The named skills, actuator interface, geometric preprocessing and assigned order come from the experimenter. The controller still invokes the skills in order and can stop on a failed check. The library was supplied and the behavior inside each policy was learned.
- The offline nearest-entry model recognized all 168 supplied nominal boundaries and replayed all 126 first motor commands, with 42 STOP decisions. A consequence model did worse than its shuffled control on the earlier diagnostic. A supplied boundary removes the hard decision of when to switch. No live actor has received a dispatch from the new router.
- One-step action conditioning improved the response prediction in a restricted perturbation study. The gain was small and only negative perturbations were supported for PLACE. A benefit to multi-step choice is still open.
- The sensor-only revision harness has software tests. No live blind stream selected and independently verified an autonomous repair. The three research questions remain open.

## Evidence map

| Question | Evidence |
|---|---|
| What did imitation and correction change? | [Instruments](INSTRUMENTATION.md), [paired PLACE screen](PLACE.md), [comparison video](place-comparison.mp4), [independent qualification](QUALIFICATION.md) |
| Does vision or memory affect the actions? | [Executed controls](CONTROLS.md), [recurrent replay](RECURRENCE.md), [skill invocation and routing](SKILLS.md) |
| How good are the original handoff and seat sensors? | [Initial handoff](HANDOFF.md), [foreground retest](FOREGROUND.md), [baseline seat reviewer](REVIEW.md), [camera examples](feedback-evidence.png) |
| Can a physics inspector teach an RGB reviewer? | [Eligibility and method](INSPECTOR_METHOD.md), [results](INSPECTOR_RESULTS.md), [video](inspector-comparison.mp4), [registered comparison](../../plans/revision-v21-inspector.json), [targeted height study](../../plans/revision-v21-inspector-matched.json) |
| Was there a better action at the same start? | [Fixed-policy study and lift-image diagnosis](CONTRAST.md), [height comparison](HEIGHT.md) |
| What can the motors learn without inspector information? | [Adjustment boundary](TRAINING_BOUNDARY.md), [CARRY, donor and transfer results](CARRY.md), [second fit from sensors](../../training/revision_v21/carry_rgb_replay.py) |
| What is the limit of the calibrated reviewer? | [Fine-height comparison](RESOLUTION.md), [individual predictions](boundary-predictions.json) |
| Can it predict a commanded change? | [Motion probe](MOTION.md), [complete responses](motion-probe.json), [timing](TIMING.md) |
| What is implemented beyond the evidence? | [Model, planning and revision software](METHOD.md) |

## Integrity and incident record

The original run charged one interrupted motor-training start with 97 issued targets before the actor deadline. It was excluded from teacher queries and never replaced. One interrupted training process had no completed checkpoint. The restart kept the registered seed. Earlier host memory pressure caused the kernel to close ChatGPT and Feishu. Review capture paused, preserved its sealed records and resumed only unstarted cases. See [training incident](rollin-interruption.json), [fit incident](fit-interruption.json) and [capture receipt](review-host-pause.json). The extension used serial simulator launches and limits on background jobs. Memory pressure later stopped the [final audit](gate-readback-incident.json) after all 64 attempts had been sealed. Readback and scoring completed from those files without repeating any trials.

The counts in different studies cannot be added into one performance estimate. They use different intents, evidence roles and units of replication. Report sensor failures, unsupported cases, withheld releases and physical seating separately.
