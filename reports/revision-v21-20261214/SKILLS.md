# Who controls the robot?

**In the recorded simulations the neural policies generate the motion. An external loop determines the order and supplies the grasp intent.** The engineer chose the three skill names, motor interfaces, goal ranges and handoff rules. The robot has not discovered a library of skills from scratch.

| Responsibility | What generated the recorded behavior |
|---|---|
| Which grasp to try | A randomized experimental assignment. No learned planner received credit. |
| Which skill runs | The [ordered executor](../../training/revision_v21/executor.py) invokes GRASP, CARRY and PLACE in that order if learned termination and measured handoff checks permit. |
| GRASP and CARRY motion | The frozen [parent actors](../../training/revision_v2/actors.py) learned from 140 teacher demonstrations. The bc05 refit copied both upstream policies unchanged from bc04. CARRY uses a fitted offset from wrist features. |
| PLACE motion | P1 uses three recurrent networks refitted on demonstrations and matched prefix corrections. Their averaged output supplies the applied proposal. |
| Action representation and boundaries | The networks decode bounded arm increments using a kinematic basis, gripper requests and termination scores. The controller executes the first row of each eight-row proposal and reads the next observation. Generic limits, timeouts and handoff checks remain engineered. |
| Seating result | Sensor confirmation of opening, sustained clearance and image review. The separate physical settlement check runs after decisions close. |

## Can a skill actually start independently?

Yes, on recorded input. The [invocation worker](../../training/revision_v21/invocation.py) loads the frozen parent actors and only the selected PLACE weights. Each invocation uses a fresh entry context. The recurrent hidden state stays inside the worker. A continuation must acknowledge the issued target and next history. The worker rejects entry reuse within an attempt and cannot issue another command after a veto.

In each of 24 closed P1 trajectories the [reverse-order check](invocation-replay.json) ran PLACE first, CARRY next and GRASP last. Each recorded skill was played forward internally. The worker saw each skill's original entry RGB, five measured joint observations, previous target, public goal and wrist features. There were no synthetic earlier skill calls and no carried-over GRU state. All 5,103 PLACE, 2,759 CARRY and 5,992 GRASP proposals, event scores, recurrent outputs and guarded targets matched. This is 72 independently initialized invocations. The comparison uses the original observations at every tick. It does not test a new physical trajectory.

## Can it decide for itself?

The [sensor controller](../../training/revision_v21/route_control.py) connects a shared belief to candidate-specific support, predicted successors, decision logging and the selected motor worker. A test exchanges continuation values on identical evidence, observes a changed winner, then tests terminal STOP and support-based ABSTAIN without a fallback command. Those examples use synthetic predictions. The worker can execute a selection. No trained live routing policy has established the value of that selection.

The decisive test needs physically feasible alternatives on the same starts, including interruptions and already-held states. A qualified controller must choose among them using pre-dispatch sensor evidence. It must improve task outcomes against fixed order, direct recognition and shuffled consequences while counting abstentions, inappropriate advances and lost wins. Smooth motion or correct recognition of a demonstrated boundary cannot answer that question.

## Could the earlier selector do it?

I reconstructed the 2.0.2 shadow selector from its archived demonstration bank. The [post hoc audit](progress-transfer.json) presented the same current four camera crops and five joint readings to each model, in a randomized order across the 42 closed nominal attempts. No query contained an option ID, timestamp, previous action, result or prescribed successor. The reference says which stage the original ordered executor used. It cannot tell us whether a different decision would have worked better.

| Logged opportunity | Historical selector agrees | Shuffled consequences agree | Nearest entry agrees |
|---|---:|---:|---:|
| GRASP | 32/42 | 39/42 | 42/42 |
| CARRY | 23/42 | 37/42 | 42/42 |
| PLACE | 18/42 | 39/42 | 42/42 |
| STOP | 42/42 | 42/42 | 42/42 |
| All boundaries | 115/168 | 157/168 | 168/168 |

The historical selector abstained on the remaining 53 boundary opportunities. No query supported two competing motor skills. Both the original and shuffled variants abstained on all 126 snapshots taken one third through the demonstrated invocations. The nearest lookup always returns an entry, even outside calibrated support. Reproducing the ordered sequence does not identify which successor is preferable. This comparison generated no new actions or successful placements.

## A sensor lookup can invoke a real actor offline

The [entry test](../../training/revision_v21/entry_replay.py) randomized all 168 boundary observations from the closed nominal study. Every observation had the same initial clock. The historical nearest-entry model saw just the four RGB crops and five joint readings. Only after selection did the isolated worker receive the relevant goal, previous target, hand features and current sensors.

The [recorded comparison](entry-shadow.json) reproduces 42 GRASP, 42 CARRY and 42 PLACE **first commands**, including the guarded targets and the actor output, with 42 STOP calls. All 126 first commands agreed exactly. This shows the plumbing works when someone supplies an appropriate decision instant. The baseline always picks the nearest entry even when off distribution. Each example starts a new invocation. It never has to decide when to switch or observe what its choice caused. A STOP matches the end of the trace, including unsuccessful attempts.

## Where a switch could change a command

In the [six validation trajectories with full native RGB](switch-window.json), the existing ±10 mm arrival check accepted an earlier PLACE entry **13–16 control ticks** before CARRY actually ended (0.43–0.53 seconds at 30 Hz). There were 31 eligible readings out of 229 interior camera exposures across these siblings of **one reset**. In [this replay](../../training/revision_v21/overlap.py), a fresh P1 call on each such observation produced a different first target than continuing CARRY. All passed the first-step limits. The median maximum per-joint arm difference was 6.72 mrad. The median distance between the two *commanded* finger-tip positions under forward kinematics was 1.35 mm. The actual six entry commands were reproduced exactly at the original boundary.

A second [training-only check](switch-training.json) found the same geometric opportunity before all 31 observed handoffs across eight other resets, 9–17 ticks early. The remaining assigned run ended before CARRY and stays charged. This check only applies the earlier sensor test to the original P0 training roll-ins. The upstream policies are unchanged. No place command was applied early.

These tests isolate a plausible interruption window. The inherited wrist estimate can accept an unsupported hold. It does not certify a safe PLACE entry or prove that moving early improves seating. A valid experiment still needs independent handoff and entry qualification, a comparison of both actions on matched siblings, a task distribution where each can win, and single live decisions on untouched starts.

## Calibration and routing are separate decisions

The later [motor comparison](TRAINING_BOUNDARY.md) varies the CARRY target polynomial under an experimenter-assigned condition. The isolated worker still decodes the recurrent motor commands. GRASP, the rest of CARRY and P1 PLACE remain fixed. All sequences in that calibration comparison used the same stage order and the same handoff check. No reviewer or router picks a motor variant during these trials. A placement gain from changing this calibration would count toward understanding the motor error, without establishing autonomous skill choice or autonomous model revision.

## The later live admission decision

In the [supported intervention](HANDOFF_LIVE.md), a learned handoff estimate could block or admit the scheduled PLACE call. The larger controller still picked the task order, the intent and the decision time. A model that selects among competing skills based on forecast consequences has yet to control the robot.
