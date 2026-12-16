# ReviseWAM 2.2 · Learning the first release from measured motion

**The new jaw decoder failed its live development gate.** Both policies earned 30 sensor-confirmed seats on 42 assigned starts. The challenger gained five and lost five. In three of those losses the arm finished withdrawal without requesting a full opening. The earlier development policy remains frozen. Neither policy has cleared M2.

[Watch all five losses and five gains](all-discordant.mp4) · [Watch the four pairs selected before review](temporal-place.mp4) · [All 84 starts](validation-attempts.csv) · [Full sensor results](validation-result.json) · [Pair audit](pair-audit.json)

A learned predictor identified 71 of 89 first release commands at the exact control tick. The existing PLACE actor proposed the first full opening at that tick in 9 of 89 cases. These numbers score the match to a sensor-only instructor on recorded trajectories. A release-timing prediction earns no seating or routing credit.

[Design](../../REVISEWAM_2_2_ARCHITECTURE_DESIGN.md) · [Previous transfer failure](../revision-v22-observer-20261215/README.md) · [Motor response video](../revision-v22-stability-20261215/withdrawal-feedback.mp4) · [Last independent qualification](../revision-v22-release-20261215/QUALIFICATION.md) · [Build verification](../../handoff/V2_2_BUILD.md)

## What the robot observed

The earlier demonstration set did not capture the learned arm's hardest approaches. The [new training allocation](../../plans/revision-v22-learner-coverage.json) fixed eight new reset groups, both familiar rack layouts and seven assigned pickup goals. We preserved the same frozen learned actors and the same optical reference. A separate sensor-only instructor commanded the fingers during PLACE. It never changed the learned arm or supplied the actor's termination decision. Each learned proposal, applied action and measured response was logged.

[Assignments](assignments.json) · [Signed allocation](../revision-v22-release-20261215/learner-coverage-allocation.json) · [Signed recordings](../revision-v22-release-20261215/learner-coverage-sources.json) · [Independent command replay](support.json)

- All 112 starts were charged. Of these, 93 entered PLACE, including 89 first requests across all eight groups. Four complete non-opening trajectories came from three groups and both layouts, meeting the predeclared minimum exactly. Their smallest absolute height errors were 0.040, 0.270, 0.299 and 0.658 mm relative to the frozen command reference.
- Nineteen stopped upstream. These include nine sensor faults, five failed admissions, two unresolved lifts, one unsupported case, one adjustment bound and one lift abort. Of the 93 PLACE invocations, 90 reported finish and three expired. Finish alone does not prove release.
- Replay reproduced 59,956 policy calls, including 20,799 assisted PLACE calls. All 64,005 applied targets were checked, including 4,050 settlement holds. There was no seating reviewer or simulator grade on this cohort.

## The representation

The [first-event study](../../plans/revision-v22-temporal-margin.json) trained on the 93 learner-state trajectories alone. It uses the earlier command-height camera regression as a fixed feature extractor. Its four inputs are horizontal distance, absolute height error, rotation error and tip displacement since the preceding measurement. Each input comes from arm encoders, forward kinematics and a camera-derived reference. There is no elapsed time, instructor state, previous command, visible jaw gap, outcome, shift or setup ID in this predictor.

The model has two learned numbers for each of four measured errors at each of eight lags. Larger measured discrepancies can only reduce the modeled propensity to open. For transformed error $x_{t-k,j}$, learned location $b_{kj}$ and positive scale $a_{kj}$, the logit and probability are

$$
z_t=-\log\sum_{k,j}\exp\{a_{kj}(x_{t-k,j}-b_{kj})\}, \qquad p_t=\sigma(z_t).
$$

This is a smooth minimum of learned margins. The network can give high weight to one recent error and little to another. No hand-set millimetre limit or number of stable samples enters the readout. Each closed observation contributes $-\log(1-p_t)$ until the first request, which contributes $-\log p_t$. Inputs stop before its measured response. A complete non-opening contributes only observed closed ticks.

One entire reset group was held out per fold. The current-only control repeated one measurement in every lag. A second control used a 40-unit recurrent network on the real history. All three received the same training budget, three seeds and sensor inputs. Probabilities were averaged across seeds before taking the first crossing at 0.5. Reversing past observations is a diagnostic. It receives no training credit.

| Predictor | Early / 89 | Exact / 89 | No prediction by the request / 89 | Trigger on non-opening / 4 | Mean trajectory log loss |
|---|---:|---:|---:|---:|---:|
| Original PLACE proposal | 38 | 9 | 42 | 4 | — |
| Current measurement | 1 | 0 | 88 | 0 | 2.598 |
| Recurrent history | 9 | 66 | 14 | 4 | 1.059 |
| Learned temporal margins | 7 | **71** | 11 | 1 | **0.699** |
| Same margins, reversed history | 9 | 2 | 78 | 2 | 9.007 |

The [recorded predictions](temporal-result.json) met the offline representation requirements. Exact counts matched or exceeded the recurrent control in seven of eight groups. Individual seeds obtained 73, 65 and 71 exact requests, with 1, 2 and 1 false triggers respectively. These are out-of-fold training diagnostics. They give a reason to test the signal inside the action decoder. They do not establish that the instructor's chosen instant is optimal for seating, or that the network will behave similarly after it changes a command.

## Translating the prediction into a command

The first [decoder test](jaw-result.json) exposed a problem with that translation. Giving the single opening tick as much influence as a whole preceding phase encouraged premature motion. It produced 59 exact openings but also 26 early commands and four false triggers in four non-opening trajectories. The original comparison failed its screen.

The [final recorded comparison](../../plans/revision-v22-jaw-risk.json) crossed two changes. The first gave each tick up to and including the first request equal weight, then added the average loss during withdrawal. This treatment keeps the time spent waiting informative. Longer waits have more weight than shorter waits within the first term. The second change averaged the three forecasts in probability space before each P1 member independently decoded its command. All three retained separate learned recurrent memories.

| Command decoder | Early / 89 | Exact / 89 | Late or absent / 89 | False trigger / 4 | Partial / 93 | Split / 93 |
|---|---:|---:|---:|---:|---:|---:|
| Parent P1 | 38 | 9 | 42 | 4 | 15 | 39 |
| Equal phase weight, individual evidence | 26 | 59 | 4 | 4 | 26 | 30 |
| Equal phase weight, shared evidence | 25 | 60 | 4 | 4 | 20 | 13 |
| Equal tick weight, individual evidence | 6 | 70 | 13 | 1 | 18 | 17 |
| **Equal tick weight, shared evidence** | **6** | **70** | **13** | **1** | **13** | **4** |
| Equal tick weight, motion removed | 0 | 0 | 89 | 0 | 0 | 0 |

A partial episode includes any opening target between 16 mm inclusive and 45 mm exclusive before the first full request. A split means at least one disagreement across the three members about reaching 45 mm. Neither measure by itself establishes what the object did. The motion-removed control failed to open by the requested tick on every positive example. The instructor still controlled its subsequent observations, so late commands in that replay reveal little about recovery in a live episode.

Only the shared, equally weighted first-event model could progress under the [registered rules](../../plans/revision-v22-jaw-risk.json) in the [recorded results](risk-result.json). The [refit](refit-result.json) used all eight training groups. At the first row of each action chunk, each member combines its original jaw output, the shared motion estimate, measured and previously commanded gap, and a bias. The 192 motion parameters and 15 jaw coefficients give 207 additional learned scalars. P1 still decodes a continuous bounded target. There is no launch threshold, jaw latch, release override, scripted withdrawal or actor access to the instructor.

The refit reproduced 76 exact training requests with five early, eight late or missed, and zero false triggers on the four non-openings. These counts measure fit. The [export check](refit-parity.json) compared online and offline decoding across 20,799 training observations. The maximum per-finger discrepancy was below 0.000001 mm, with no change to the opening decision. All 93 isolated entry packets preserved the arm, event and memory values. Once the fingers move differently, later observations and arm commands may diverge.

## Fresh unassisted development protocol

The [protocol](../../plans/revision-v22-temporal-validation.json) froze one challenger and its immediate parent, the optical P1 actor from the last study. Each received the same seven assigned grasps on both racks in each of three new reset groups. The 42 pairs are clustered within those three groups. The previous independent qualification compared a different pair of policies on different starts.

Both policies use learned GRASP, CARRY and PLACE commands. The test harness assigns the goal and order. The frozen reviewer receives only anonymous RGB on finished trials. A separate reducer requires the measured lift, entry, opening, clear withdrawal and seat evidence. It preserves visual uncertainty and gives no confirmed win to an unknown. This development run has no simulator seating grades. Only a separate motor qualification can test retention against original P1.

[Registered assignments](validation-assignments.json) · [Policy versions](validation-authority.json) · [Signed allocation](../revision-v22-release-20261215/temporal-validation-allocation.json)

## What changed on the robot

[Signed recordings](../revision-v22-release-20261215/temporal-validation-sources.json) · [Blind RGB calls](validation-blind.json) · [Motor audit](validation-result.json)

| Policy and rack | Assigned | Lift | Entered PLACE | Requested / opened | Clear | Known eligible seat labels | Confirmed wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| Parent IO | 21 | 21 | 18 | 18 / 18 | 18 | 18 | 15 |
| Temporal IO | 21 | 21 | 18 | 15 / 15 | 15 | 15 | 15 |
| Parent OI | 21 | 21 | 17 | 17 / 17 | 16 | 16 | 15 |
| Temporal OI | 21 | 21 | 17 | 17 / 17 | 17 | 17 | 15 |

The 30/42 result on each side is a sensor rate of 71.4%. In assignment order the three reset groups moved from 11 to 9, 9 to 11 and 10 to 10 wins out of fourteen. Equal totals conceal different failures. Every upstream stop and all uncredited trials remain in the denominator. The parent had four sensor faults, two failed arrivals and one range stop. The challenger had three sensor faults, three failed arrivals and one unsupported start. All 35 PLACE calls per arm ended in a finish report. On one OI parent run the tip finished at 89.73 mm, short of the 90 mm clearance floor, and the RGB call was unknown. On the challenger, three IO runs finished with the jaws still around 23 mm apart. None of those four finishes earned credit.

Both policies passed the individual development floors on both racks. Among 42 assignment pairs, 34 entered PLACE on both sides, two entered on just one side and six on neither. The [additional criteria](../../plans/revision-v22-temporal-validation.json) apply to the 34 mutual entries.

| Required observation | Parent | Temporal | Criterion met |
|---|---:|---:|---|
| Fewer episodes with a partial target | 6 | 11 | No |
| Fewer episodes with measurable widening after a partial target | 6 | 5 | Yes, improved in two of three groups |
| Preserve measured openings | 34 | 31 | No |
| Preserve clear withdrawals | 33 | 31 | No |
| Measured gap below 16 mm before full request | 0 | 0 | Descriptive |

The widening check requires a target at least 1 mm above the present gap and at least 0.25 mm of widening on the following measurement. One fewer such episode cannot establish a useful improvement. Three distinct requirements failed.

| Assigned grasp in mm, offset and height | Parent wins / 6 | Temporal wins / 6 |
|---|---:|---:|
| −12, 13 | 4 | 5 |
| 0, 13 | 6 | 4 |
| +12, 13 | 6 | 6 |
| +12, 17 | 6 | 6 |
| +22, 13 | 5 | 3 |
| +32, 13 | 0 | 0 |
| +32, 17 | 3 | 6 |

The preselected film covers only +12 mm. Both policies won every one of those filmed assignments. It cannot illustrate the failure rate or prove an advantage over a fixed grasp. The second film includes **all ten changes in credited outcome**, selected retrospectively. It starts with the three withheld openings at 0:00, 0:24.8 and 0:48.9. At 0:20.5 in the first pair, the right-hand view shows the tab still between the fingers. The clear visual miss begins at 1:12.8, the upstream loss at 1:36.5 and the five gains at 2:00.3. The videos use the real recorded model crops, mark repeated exposures, align at PLACE or the earlier exit, and hold the end frame. Neither video contains independent physical grades.

[Preselected frame index](temporal-place.json) · [Retrospective frame index and gap measurements](all-discordant.json)

## Locating the failed command

All 42 pairs met the inherited reset tolerances. The [predeclared comparison](../../plans/revision-v22-temporal-pairs.json) found that only one mutual entry met all five sensor tolerances on hold, tip and gap. None had identical upstream targets. The five gains comprise four parent misses with clear withdrawal and one upstream stop. The five losses comprise three withheld openings, one clear miss and one upstream stop. The natural paired executions cannot attribute a seating difference to the jaw alone.

We therefore ran a [post hoc read-only diagnostic](../../plans/revision-v22-temporal-shadow.json). The two decoders share arm, vision, event and recurrent weights. We evaluated both on the same recorded P1 summaries, wrist-derived reference, motion readings and prior target at each of 15,556 PLACE ticks. The factual readout matched every opening classification. Maximum per-finger numerical error was below 0.000008 mm. There was no retraining, teacher call, action override or simulated retry.

| Executed trajectory source | Both decoders proposed opening somewhere | Parent alone | Temporal alone | Neither |
|---|---:|---:|---:|---:|
| Parent | 35 | 0 | 0 | 0 |
| Temporal | 32 | 3 | 0 | 0 |

| IO trial and goal in mm | First command difference above tolerance | First full parent request on those observations | Maximum applied total opening |
|---|---:|---:|---:|
| `0a6ee1d62` · 0, 13 | 115 | 116 | 4.47 mm |
| `036e6da53` · 0, 13 | 110 | 110 | 15.32 mm |
| `38441493e` · +22, 13 | 101 | 101 | 21.97 mm |

Ticks count from zero at PLACE entry. The comparison tolerance is 0.02 mm per finger. The [recomputed outputs](shadow-result.json) show that the new readout suppressed a full request present in its parent's output on each failed trajectory. Once a command changes, subsequent recorded observations belong solely to the executed policy. A different request could have changed the rest of the motion. No extra success is inferred.

## What the motor was taught

A [separate inventory](../../plans/revision-v22-termination-inventory.json) reconstructed the optical update's event targets directly from signed training records. It used no assessment trials, external grades, synthetic examples or new teacher decisions.

| Source | Starts | PLACE | Measured opening | No opening requested | Arm and event supervision |
|---|---:|---:|---:|---:|---|
| Optical demonstrations | 56 | 48 | 48 | 0 | 48 finish targets, zero abort targets |
| Earlier learner practice with a teaching jaw | 56 | 47 | 44 | 3 | None from this instructor |
| New learner practice with a teaching jaw | 112 | 93 | 89 | 4 | None from this instructor |

On **all seven withheld openings**, across four independent practice parents, the learner raised the tip by at least 20 mm from its low point and reported finish. No run in these three sources contained a full request without measured opening. In the 133 opening cases under assisted practice, the arm reported finish 130 times and expired three times. These records distinguish missing requests from unanswered commands. They offer no evidence about a physically jammed gripper.

The [event conversion](../../training/revision_v22/release_data.py) would turn a closed demonstration's terminal finish into an abort. It encountered no such demonstration. The [extra_demo continuation](../../training/revision_v22/release_refit.py) reused that demonstration distribution. Other weights were inherited from older P1 training. This inventory characterizes the optical update and its continuation only. Seven learner finishes while closed are examples of the learner's own behavior and cannot serve as expert recovery targets. A separate [refusal intervention](../revision-v22-stability-20261215/README.md) previously replicated a closed finish in only one of twelve deliberately refused trials. Different interventions and populations must stay separate.

[Label inventory](termination-inventory.json) · [Reconstruction code](../../training/revision_v22/termination_inventory.py)

## Model integration and verification

- All 45,723 learned calls were replayed. All 48,873 issued targets matched readback, including 3,150 settlement holds. The 84 charged starts occupied 1,077.8 seconds from claim through capture in aggregate. The full study ran at simulator pace. The logged actor calls alone had p50/p95/p99 latencies of 2.01/6.10/6.52 ms for the parent and 2.55/6.54/6.94 ms for the challenger. Two candidate calls exceeded 33.3 ms. These timings exclude the rest of the control loop.
- The [isolated preview replay](bank-replay.json) reproduced all 10,290 GRASP, 4,790 CARRY and 7,747 PLACE calls from the candidate's actual recordings. The analytic command comparison differed by at most 0.000000239 rad on arm targets, with zero finger discrepancy and no event changes. The [cold-entry check](port-replay.json) recovered all 35 first PLACE commands from raw permitted observations, six refusals and one missing arrival. These are compatibility tests. No skill competed against another in a live decision.
- The [private rollout bridge](../../training/revision_v22/temporal_bridge.py) now supports an eight-reading history across imagined gaps. It has synthetic tests only. The longer-range predictions remain untrained. The [verification guide](../../handoff/V2_2_BUILD.md) describes the separation between forecast, selection, verification and deployment.
- Two read-only verification processes ended with exit 143 before completion. The command comparison restarted from the sealed archive. No simulator start was repeated, replaced or dropped. The initial recording and blind assessment completed on their first run.

## Decision and next experiment

**Keep the parent and close this decoder experiment as negative.** The previous independent retention failure stands. There is no case for reusing these trials to tune another opening threshold or certify the parent. The added 112 assisted and 84 independent starts bring the cumulative 2.2 count to 1,931. Training and intervention runs are included in that cost, so it is not a task denominator.

The next motor question is whether the learned arm and its finish decision respond to the observed outcome of release. A timing estimate alone cannot make them agree. Test this on separate fit-only learner motion with sensor-derived examples of both successful and withheld opening. Require the same approach to support distinguishable continuations before a joint arm, jaw and event refit. Protect the original assigned motor screen, full withdrawal and all prior retention conditions. No forced jaw or scripted termination belongs in the learned arm. The +12 mm results also leave no observed gain over a fixed grasp on this familiar panel. RQ2 needs its own decision opportunity after M2. No autonomous routing, revision or M5 result follows from this study.

The [implementation manifest](verification.json) binds the source files, study registrations, reviewer and replay receipts, videos, episode index, training-only label inventory and earlier evidence chain. For reproducibility, regenerate the index in memory with `training.revision_v22.temporal_table.make()` and compare it to `validation-attempts.csv`. Video positions in the table are in seconds. The pair change is the difference in confirmed credit for the challenger relative to the parent, shared by both rows in that pair.
