# ReviseWAM 2.2 development

**The learned GRASP executed the exact intent chosen from RGB on the one reserved attempt. M2 remains open.** A separate first-attempt motor assessment confirmed 17 seats out of 84 starts with each CARRY version. Better alignment improved handoffs without increasing the overall seating rate. Which skill to invoke and when to revise it remain unproved. No candidate was promoted. M3 through M5 are closed to live evaluation under the [official design](../../REVISEWAM_2_2_ARCHITECTURE_DESIGN.md).

[Watch the model choose and execute GRASP](wiring-grasp.mp4) · [Both preselected placement misses](supported-placement.mp4) · [Same offset, two heights](grasp-height.mp4) · [Handoff comparison](carry-comparison.mp4) · [Descent diagnosis](lip-diagnostic.png) · [Verification guide](../../handoff/V2_2.md)

| Evidence | Status |
|---|---|
| M1 single live wiring | Verified on one fresh start. No seating attempt was allowed on this run. |
| M2 optical handoff | Supported family passed. Free family had no natural invalid exits to test. |
| M2 placement with assigned skills | Failed on both racks. The model did not choose the order on this panel. |
| M3, M4, M5 | No qualified old-task world model, live autonomous routing, verified competing physical repairs or opened confirmation panel. |

[First decision and command verification](wiring-verification.json) · [Registered one-shot protocol](../../plans/revision-v22-wiring-live.json) · [Frozen launch record](wiring-authority.json)

## What happened on the only M1 start

One disjoint ordinary IO reset was drawn before launch. The isolated selector scored seven candidate grasps using pickup and wrist images. It chose −12 mm at 13 mm height. Its lift score was 0.994827 and the center scored 0.994192. The margin was only 0.000635. A single success cannot establish that it chose better than center. The goal was computed once from that same exposure. The actor finished at tick 249. The measured gripper gap was 23.069 mm and the FK tip height was 140.55 mm. The two camera views show the tab in the hand.

All 249 commands reproduced exactly in an isolated second pass and a separate original GRASP implementation. All 249 matched the final joint target setter and actuator target readback after four physics steps. The readback is command evidence. It does not imply exact joint tracking. The scene received no teacher motion. The experiment ended at the lift. CARRY and PLACE were explicitly unavailable because their entry and downstream decisions have not qualified. This test establishes grasp intent selection, with no claim about choosing among motor skills.

The recording uses 10 Hz camera frames repeated on a 30 Hz simulated control timeline and holds the final image for two seconds. The main measured tick loop took 105.11 wall seconds for 8.30 simulated seconds, including capture, native PNGs, durable receipts, model and physics. Tick p50/p95/p99 were 317/756/877 ms. All 249 missed the 33.3 ms wall-time budget. No hardware real-time claim is supported.

## What was learned

The 2.1 selector was missing. The [new fit](wiring-fit.json) used the first eight original rack-free A-fit parents, two repeats of every grasp, 112 starts and 108 encoder-qualified lifts. It used only reset RGB features, candidate commands and measured lift outcomes. It excluded later practice, all validation and assessment groups, placement outcomes and inspector descendants. [Lineage](wiring-fit-lock.json) traces GRASP unchanged from BC04 through BC05. All 140 demonstration pickup poses reproduced from RGB and encoder evidence. This is a lift-only logistic consequence model over frozen DINOv2 and action interactions.

Leave-one-training-parent-out Brier was 0.03873 versus 0.04297 for a smoothed command lookup. The only four failures occur in two groups. Fitted choices on the training images were −12 mm on 92 and +22 mm on 20. This is fit-set sensitivity. No independent ranking benefit was tested. The live actor weights were frozen. Disabling TF32 throughout the initial offline comparison changed vision features. Restoring the original vision path and limiting the precision change to recurrence recovered exact agreement before launch. The 15 preflight checks include substitution, stale histories, reordered calls, failed writes and refusal paths.

## Evidence locations

The [selector](../../training/revision_v22/decision.py), [isolated worker](../../training/revision_v22/controller.py), [pre-motion journal](../../training/revision_v22/journal.py), [actuator audit](../../sim/revisewam_v22/readback.py) and [independent replay](../../training/revision_v22/replay.py) define the path. Local native recordings, the sealed journal and checkpoint reside under `outputs/revision-v22-20261215/`. Prior actor and DINOv2 weights are required for full replay. The launch credit has been consumed. A failed or deleted receipt cannot authorize another start. Hashes provide trusted-host consistency and are not remote attestation.

## Phase B optical feasibility

[Source role](../../plans/revision-v22-hand-development.json) · [Frozen comparison rule](hand-reference-lock.json) · [Development results](optical-development.json)

Only the 84 original motor-practice starts supplied the optical development check. No prior assessment was used. At arrival the existing partial solver returned a pose on 66 clear and 18 housing-clipped exposures. The [additional reference](../../training/revision_v22/reference.py) treats censored wrist rays as inequalities, fits the independently calibrated oblique view and requires visible support at the far cap. It also rejects contradictory workspace projections. The actor and deployable estimator receive no oblique pixels.

On the 18 clipped practice arrivals the median and maximum 3D center disagreements were 0.741 and 1.163 mm. Median pitch disagreement was 1.59°. Both instruments use wrist evidence and public calibration. They can share systematic error. These numbers measure optical consistency. They cannot substitute for qualification or certify absolute accuracy. Eighty-one of the 84 starts had both two-view measurements. Median absolute change in the relative pitch from lift to arrival was 0.221°. The frozen solver abstained on three lifts.

The [two-axis perturbation study](../../plans/revision-v22-carry-response.json) then supplied a new versioned decoder goal to the learned CARRY policy. Its zero-change preflight exactly matched the original. No planner, reviewer, placement policy, motor script or terminal label can earn a success on this study. The [feature-order correction](carry-fit-supersession.json) supersedes the unused original fit authorization before any estimator was fitted. The active [fit module](../../training/revision_v22/fit_identified.py) calls the actor's original polynomial rather than a handwritten ordering. Neither the intervention inputs nor the registered directional gates changed.

## CARRY response and fit

[Pre-motion authority](carry-response-authority.json) · [All 120 assignments](carry-response-assignments.json) · [Paired readout](carry-response-result.json) · [Motor replay](carry-response-replay.json) · [Estimated response](carry-fit.json)

All 120 starts were charged across 12 training parents. The learned actors reached the intended CARRY stop in 119. One negative X perturbation violated the 12 mm total adjustment limit before transport. No substitute motion occurred. All 43,271 written targets matched the actuator readback. Ten prespecified-by-intervention replay examples, one per requested perturbation per layout, reproduced 3,610 commands exactly, including 1,138 CARRY commands. Replay checks command ownership. It supplies no new physical outcome.

| Intervened goal | Measured response pairs | Median hand response | Median tab response | Hand sign agreement |
|---|---:|---:|---:|---:|
| X, −2 to +2 mm | 22/24 | 0.942 mm/mm | 0.931 mm/mm | 22/22 |
| Pitch, −4 to +4° | 23/24 | 0.621°/° | 0.615°/° | 23/23 |

With 110 jointly measurable lift/arrival pairs, the fitted local response of horizontal arrival error and pitch to X and pitch requests was

```text
               X request   pitch request
X error           0.935       −0.459
tab pitch        −0.007        0.620
```

This coupling means that a pitch request can move horizontal alignment. The inverse model limits corrections to the region spanned by actual requests. No manual pitch override is used. Leave-one-practice-parent-out error was 0.220 mm and 0.088° versus 1.522 mm and 1.164° for the uncorrected optical prediction. This is a prediction comparison on practice. It does not establish that closed-loop behavior improves or that PLACE will preserve the new orientation.

The [calibration protocol](../../plans/revision-v22-handoff-cal.json) allocates 56 new starts independently of the fit. Only two images and a measured joint history may enter the candidate. Independent optical reference and shadow interventions are separate from normal exits. None of these studies chooses a repair autonomously.

## Fresh M2 calibration and frozen assessment

The [56-start calibration](handoff-cal.json) was separate from response fitting and from every handoff challenge. The [pre-reference prediction lock](handoff-cal-predictions.json) precedes the independent optical read. The clear-view radius was 1.683 mm. Housing-clipped views had a 1.511 mm radius. These empirical margins describe a small calibration sample. Absolute center precision can still be limited by shared camera geometry.

The [next protocol](../../plans/revision-v22-entry-study.json), [allocation](entry-assignments.json) and [authority](entry-authority.json) bind five frozen CARRY variants on 560 natural starts. Thirty-two additional stress starts use separate parents. The last motor step is the CARRY exit. No seat labels or automated planning credit are available from this test.

## Reviewer and learned actor checks

The [RGB-only reconstruction](review-replay.json) reproduced both frozen reviewer files from **48 blind fit examples**. The live reviewer process received four RGB images only. On earlier recordings the sole face call reproduced all 48 staged, 64 precision and 60 available execution calls. Four of 64 execution starts had no withdrawal packet. Of 64 precision cases, 57 were unknown. These are archival agreement counts with the original reviewer. No physical scores were opened. The broad-image control cannot override an unknown. The optical reference shares pixels with the instrument and is not independent physical truth.

The [isolated actor proof](bank-replay.json) tested the first previously registered P1 actor-validation example. An initial [startup](bank-replay-authority.json) attempted to import a dataset via a package initializer. That module was absent. The [amended package](bank-isolation-authority.json) loads only model definitions in that namespace. Preview copies and the independently advancing policy reproduced every one of 245 GRASP, 116 CARRY and 204 PLACE decisions, including the three-member PLACE state and output combination. Applied targets and guards agreed with the old log. The replay supplied the option sequence. It tests command consistency only. The full option model still needs policy-matched fit data and independent evaluation before live autonomous routing.

## Handoff result on 592 fresh starts

[Watch a preselected pair](carry-comparison.mp4) · [All attempts](entry-attempts.csv) · [Paired changes](entry-paired-analysis.json) · [Frozen decisions](entry-predictions.json) · [Post-lock optical reference](entry-optical-reference.json) · [Gate verdict](entry-verdict.json) · [Motor replay](entry-replay.json)

**Only the supported pickup passed the handoff screen.** Different readers evaluated the same recordings. Different motor versions ran separate physical simulation attempts at matched starts. The table counts optically valid admissions per 56 assigned starts in each cell. The four underlying reset groups, two rack arrangements and seven intents do not give 56 independent replications.

| Learned transport | Free pickup, H2 | Free pickup, new reader | Supported, H2 | Supported, new reader |
|---|---:|---:|---:|---:|
| Original arrival correction | 32 | 48 | 39 | 44 |
| Earlier pre-opening correction | 32 | 56 | 33 | 33 |
| Constant adjustment | 32 | 48 | 40 | 46 |
| Learned X | 32 | 54 | 40 | 43 |
| Learned X and pitch | 32 | 54 | 40 | 46 |

![Assigned handoffs across motor and reader changes](handoffs.png)

The supported comparison gained eight validated admissions and lost one versus the original combination. **Five of the seven net gains were already available by changing the reader alone.** With the new reader held fixed, the learned X and pitch change gained three and lost one against the original motor. A constant adjustment also reached 46, with two wins and two losses against the learned correction. This does not establish superior decision value for a learned correction.

- For X and pitch on supported pickups, 52 of 56 reached the station. Three starts were outside support and one lift was unresolved. Of the 52 arrivals, 48 were optically valid and four invalid. The new gate admitted 46 valid, rejected or declined all four invalid, and admitted no unresolved poses. Median center discrepancy was 0.884 mm. The prespecified 48/56 engineering target was missed. The registered admission floor and optical criteria passed.
- On 52 common measurements against the original motor, mean absolute horizontal error fell from 4.291 to 3.195 mm and absolute pitch from 6.593° to 5.192°. The direction held on both racks and against X-only for pitch. These are optical measurements conditional on observed arrivals. Missing responses remain charged. Neither reduction proves successful seating.
- For free pickups the new combination admitted all 54 measured valid arrivals. Two lifts were unresolved. No naturally invalid arrival was observed, so this family cannot qualify. There were no previous free or centered admissions lost against the original H2 combination.
- Independently, both instruments declined all 32 optically invalid displaced arrivals. The new gate on the joint motor arm admitted zero blackouts, truncated frames or occluded packets on both families. These stress cases cannot supply the missing natural negatives. The combined result remains **ineligible**.

Across the whole prescribed experiment, 551 transports reached an endpoint. There were 28 adjustment-limit stops, six outside-support stops and seven unresolved lifts. An [additional replay](entry-replay-authority.json) was registered after launch to verify the entire panel. Independent reconstruction matched all 144,379 GRASP and 63,375 CARRY commands against actual writes. No learned selector chose these assigned grasps. The [prespecified film pair](entry-video-selection.json) uses +12 mm at 13 mm on OI with a supported pickup. It shows the recorded 128-pixel policy crops. Each view ends at its own measured stop.

## Training provenance

The [offline reconstruction](motor-training-audit.json) reproduced all 78,188 teacher commands in 140 demonstrations from RGB and the measured joint stream. This covers 34,800 GRASP, 16,148 CARRY and 27,240 PLACE commands. The post-task settling period was excluded. The historical teacher is an engineered policy used in imitation training. It does not issue the live actor commands.

The reconstruction matched 3,218 BC05 training queries and 4,825 available 2.1 correction commands. The deployed three-member P1 ensemble used only 3,316 of those correction commands. Its correction mask excluded post-opening supervision. Its ordinary demonstrations still included withdrawal. All 24 original CARRY calibration starts were remeasured from camera and encoder data. The fitted change reproduced the frozen arrival-only weights. This verifies the training targets and lineage, without claiming to reproduce every optimization step.

## Supported-only placement assessment

[Plan](../../plans/revision-v22-supported-motor.json) · [Signed allocation](supported-motor-assignments.json) · [Frozen launch authority](supported-motor-authority.json) · [Video selection](placement-film-selection.json)

Under §6.3, passing one family permits testing that family separately. The global two-family gate is unchanged. The supported study independently assigns 168 first attempts across six fresh parent groups, two racks, seven intents and two CARRY arms. Both arms use the new admission instrument, the same learned GRASP and P1 PLACE, and the same frozen blind reviewer. The controller order is prescribed for motor qualification. The RGB decision is written before any scoring-only snapshot. No grade enters a decision or training step.

### Supported-only result

**M2 did not close.** The original and two-axis CARRY combinations each seated 17 of 84 assignments (20.2%). The candidate gained six wins and lost six. The gains on IO were canceled by losses on OI. No updated motor was promoted. Both arms used the same admission sensor, so this compares CARRY versions after the handoff improvement.

[Preselected placement video](supported-placement.mp4) · [Retrospective height comparison](grasp-height.mp4) · [All 168 starts](supported-first-attempts.csv) · [Paired differences](supported-contrasts.json) · [Blind lock](supported-motor-lock.json) · [Sensor decision](supported-motor-sensor.json) · [Independent scores](supported-motor-external.json)

| Rack and arm | Assigned | Entered PLACE | Opened | Open and clear | Confirmed seats |
|---|---:|---:|---:|---:|---:|
| IO, original | 42 | 33 | 20 | 19 | 3 |
| IO, X and pitch | 42 | 36 | 18 | 18 | 6 |
| OI, original | 42 | 36 | 23 | 23 | 14 |
| OI, X and pitch | 42 | 34 | 20 | 20 | 11 |

The two-axis arm failed the seat floor on IO and both clear-withdrawal and precision requirements on both racks. Its 14 pre-placement stops, 32 withheld openings, 21 clear misses and 17 confirmed seats account for all 84 assignments. All 38 requests to open were confirmed, followed by sustained opening and clear withdrawal. For the original arm, 15 stopped before placement, 26 withheld release, one opened without a completed clear withdrawal, 24 were clear misses, one had unknown seating and 17 seated. An actor finishing its motion is insufficient evidence of release or seating.

Of 138 withdrawn attempts with available optical review, the locked reviewer called 34 seats, 103 misses and one unknown. The independent post-lock scorer confirmed the 34 seats and 103 misses. The unknown also failed the independent test. The other 30 initial assignments receive zero credit, with no invented terminal grade. This panel says little about submillimeter perches on other fixtures. There was no use of physical scores for updates, qualification or choosing a repair.

[All command checks](../../training/revision_v22/joint_audit.py) reproduced 85,968 actor calls including one final veto. The 92,177 actuator writes include 85,967 learned actions and 6,210 held-target settlement steps. All three skills changed their bounded command under controlled image masking. This is a response check. It gives no evidence of task benefit from the changed command.

The six independent reset groups each appear with both racks and both policies. The descriptive parent bootstrap interval for the candidate minus original confirmed-seat rate was −5.95 to +7.14 percentage points. With six groups it has limited precision. The low-resolution reset sketch flagged all 15 group pairs. The [separate blind review](reset-similarity-review.json) found 168 unique decoded RGB pairs. Minimum cross-group XY separation was 0.307 mm versus maximum within-group separation of 0.250 mm. The optical positions support distinct inputs. These checks do not increase the independent sample count or change the original conservative gate.

### Two different placement problems

The [preselected clip](supported-placement.mp4) shows two misses. The [height clip](grasp-height.mp4) is a retrospective illustration chosen after inspecting the aggregate results. It keeps the original OI reset group, wrist-dependent CARRY model and +12 mm offset, then compares independently executed 13 and 17 mm height requests. The actors produced the motor commands, with assigned grasp parameters and a prescribed skill order. Both arms in the first clip missed. The 17 mm grasp in the second clip seated.

| Offset, height (mm) | Original CARRY seats / 12 | X and pitch seats / 12 |
|---|---:|---:|
| −12, 13 | 5 | 4 |
| 0, 13 | 6 | 4 |
| +12, 13 | 0 | 0 |
| +12, 17 | 6 | 9 |
| +22, 13 | 0 | 0 |
| +32, 13 | 0 | 0 |
| +32, 17 | 0 | 0 |

At +12 mm, both CARRY arms can produce releases at both heights. The height effect is descriptive and involves just six independent reset parents. A strong fixed grasp must be retained as a rival. No trial here demonstrates that a learned selector can predict a better action.

At +22 and +32 mm, **none of the 44 admitted entries across the two arms requested release**. The [source audit](training-opening-support.json) also found zero opening targets among 40 exact-intent demonstrations, 12 BC05 corrections and eight P1 corrections. The original teacher can deliberately withhold release after an obstructed descent. More training on the same targets cannot demonstrate a successful alternative.

There is a direct tension with the registered competence floor. On each rack the two-axis arm successfully lifted all 42 starts. Holding those lifts fixed, the 75% admission threshold requires at least 32 entries. The 80% clear-withdrawal rule then requires at least 26 open, clear exits. Only four of seven intent cells, or 24 starts, remain if the three outer cells never open. Even perfect performance on all four would leave a deficit. This is a conditional arithmetic bound under the present grading contract. It does not prove physical impossibility. The registered denominator and criteria are unchanged.

## Is there an opening target to imitate?

[Training-only protocol](../../plans/revision-v22-teacher-support.json) · [Frozen setup](teacher-support-authority.json) · [Demonstration records](teacher-support-result.json) · [Measured descent](descent-evidence.json)

The [sensor-only training pilot](../../training/revision_v22/demo_support.py) used 40 fresh assigned starts from four new groups, five intents and two racks. GRASP and the two-axis CARRY produced the upstream motion. The original demonstration procedure handled PLACE from allowed RGB localization, a wrist estimate of the held offset and measured encoders. It cannot be invoked during a learned-policy test. The ordinary gate stopped eight starts before PLACE. All 32 completed demonstration suffixes were reconstructed from recorded sensors and commands. The 5,418 teacher commands do not count as learned motor actions.

| Assigned demonstration | Assigned | Reached teacher PLACE | Opened | Confirmed RGB seats |
|---|---:|---:|---:|---:|
| +12 mm, 13 mm height | 8 | 8 | 3 | 0 |
| +12 mm, 17 mm height | 8 | 8 | 4 | 0 |
| +22 mm, 13 mm height | 8 | 8 | 0 | 0 |
| +32 mm, 13 mm height | 8 | 0 | 0 | 0 |
| +32 mm, 17 mm height | 8 | 8 | 0 | 0 |

The original demonstration strategy furnished no positive seating examples on these starts. No simulator verdict was collected. This pilot did not establish a path to supervised coverage of the outer intents, so there was no PLACE refit or model selection from its outcomes.

The outer demonstration procedure declared a stall in all 16 admitted cases. At the end of the descent its own measured tip heights ranged from 43.82 to 43.86 mm. Its release rule requires ≤24 mm, sufficient finger gap and limited horizontal deflection. Recomputing the minimum over the whole closed movement, including the small motion after the stall decision, gave 43.79–43.81 mm. The learned actor reached a similar minimum on **all 44** corresponding admissions across both CARRY arms (43.78–43.80 mm). Every one included at least 11 requests for a tip position more than 1 mm lower near the minimum, based on forward kinematics of the actuator targets. That is evidence of unachieved descent. A controller setpoint is not a contact sensor.

The [teacher launcher](teacher-support-launch.json) and [diagnostic launcher](lip-check-launch.json) bind a missing host-side pathlib import. Both startup exceptions preceded any lease. Both original registrations remain, with the same slot counts, schedules and weights. The [additional launch tests](../../training/revision_v22/tests/test_diagnostic.py) check the corrected entry points and the replay bounds.

## Mechanical isolation of the stall

[Registered intervention](../../plans/revision-v22-lip-diagnostic.json) · [Diagnostic allocation](lip-check-assignments.json) · [Per-pair measurements](lip-check-result.json) · [Chart](lip-diagnostic.png)

![Minimum gripper height under the same commands with and without the removable lip](lip-diagnostic.png)

The diagnostic replayed 32 existing training prefixes in the original scene and in a separate, visibly modified scene without the brass lip assembly. It preserved the gripper targets, reset group, guides, supports, tab, cameras, actuator bounds and physics settings. Both IO and OI guide arrangements were retained. The two variants were run in opposite order across racks. There were 64 diagnostic executions and 32,350 target writes. The eight teacher starts that never entered PLACE had no descent to replay.

- All **16 outer pairs** matched. The original minimum tip height had median 43.80 mm. The version without the assembly reached 38.96 mm. The paired improvement was 4.49–4.95 mm with median **4.84 mm**. Every pair exceeded the registered 2 mm criterion. The maximum arrival-position difference was 0.0062 mm or less.
- At +12 mm, one of 15 matched pairs exceeded 2 mm. One additional IO control reached 35.31 mm on original-scene replay versus 40.92 mm in the source. This exceeded the 1 mm tolerance. The record stays visible as unmatched.
- This identifies an obstruction effect for the specific outer command sequences. It cannot distinguish which lip element or which contacting surface supplied the force. Closed-loop alternative approaches were not tested by playback. The replay stops before opening or at the end of the closed movement, so it provides **no seating outcome**. No model was given a fixture identity, score, object state or replay trajectory to learn from.

## Decision and cost

**Keep the original model. Do not open M3 or Phase E.** The full skill qualification failed independently of the duplicate-image flags. The outer intents have a reproducible descent obstruction, no successful teacher witness on the tested support, and a required role in the current qualification threshold. The new CARRY did not improve confirmed seating overall. The inability to test natural invalid exits on unobstructed pickups is a separate outstanding issue.

A useful next decision is whether to retain all seven commanded intents as mandatory skill tests. Keeping that requirement needs a genuinely different, sensor-only demonstration of a successful approach around the lip on the **unmodified** fixture within the existing action limits. No available demonstration supplies it. A revised protocol could instead distinguish supported skill execution from correctly predicting and refusing infeasible requests. That would require an explicit architecture amendment, frozen feasibility criteria, an independently identified challenge, and equal refusal rules for every comparator. Neither the failed cohort nor its scores may be recycled to certify that new question.

| Newly charged simulation work | Starts | What it tests |
|---|---:|---|
| Reserved selector through GRASP | 1 | Intent and command ownership |
| Training response perturbations | 120 | CARRY response to assigned controls |
| Optical calibration | 56 | Handoff uncertainty margins |
| Handoff study | 592 | 560 natural and 32 induced starts |
| Supported motor screen | 168 | Assigned first attempts and independent terminal evaluation |
| Training demonstration feasibility | 40 | Available PLACE supervision |
| Matched diagnostic playbacks | 64 | Obstruction under identical commands |
| **Total** | **1,041** | **168 assigned first-attempt placement tests** |

The total includes diagnostic reruns of existing commands. Several starts share each independent environment. The code also reprocessed earlier authorized data and performed non-actuating isolated replays. The external physical results are reporting-only. The original policies, protected assessment archives, decision thresholds and the unopened confirmation populations are unchanged. Later-stage software tests are described in the [verification guide](../../handoff/V2_2.md). They provide no measured gain in autonomous skill selection or repair.
