# ReviseWAM 2.0.1 · Development evidence

14 December 2026 · Simulation only · [Architecture](../../REVISEWAM_2_0_ARCHITECTURE_DESIGN.md) · [Acquisition plan](../../plans/revision-v2-acquisition.json) · [Code](../../training/revision_v2)

## Result

**The learned robot executed the three skills unaided. The original four-coordinate planner seated 5/16 first choices. M5 remains open.** The best fixed offset in this development panel seated 4/16. Only six starts had a successful tested offset. On the single reset draw where IO and OI required opposite successful choices, the planner selected +12 mm twice. It succeeded on IO and failed on OI. Removing either GRASP or CARRY imagination also gave 5/16. The present evidence cannot establish a general planning gain, autonomous model revision or a conference breakthrough.

**Watch the same draw on both racks** in the [IO recording](choice-io.mp4) and [OI recording](choice-oi.mp4). Each column shows a separate actual execution at the indicated offset. The outline marks the pre-contact choice. Both recordings include the alternatives and independent terminal checks. The [native-resolution success](learned-qualification-success.mp4) and [native-resolution miss](learned-qualification-miss.mp4) show earlier qualification attempts with assigned goals.

![Selected offsets, all physical seats and main controls](first-choice.png)

| Question | Evidence | Verdict |
|---|---|---|
| Did the robot learn its skills? | 140 demonstrations, corrective one-step labels, frozen learned execution. All 26,344 issued motor targets in the final comparison reproduced with scripts and grader unavailable. | Yes, within the given task sequence and generic servo. Absolute seating remains weak. |
| RQ1. Did a new downstream requirement teach a new forecast target? | Rereading A with the placement-trained four-coordinate reader works. The new-support judge failed its transfer check before the two development probes. | Open. No new B fit, 4→8 expansion or no-relabel proof. |
| RQ2. Does action-conditioned imagination improve decisions? | Local GRASP effects were detectable. CARRY lacked sufficient matched interventions. The first-choice result tied two transition-removal controls. | Limited action evidence. The necessity of all three imagined prefixes is unproven. |
| RQ3. Can the model choose what to revise? | The coordinator can select KEEP, validate a chosen repair on disjoint data and restore a rejected change in software tests. | Open. No independent blind physical streams. The researcher-designed replay diagnostic is outside the adaptive study. |

**The most promising mechanism is reusable policy memory.** On complete three-command camera intervals, using the learned policy's own recurrent update with predicted joints raised second-command agreement from 0.57% to 57.48% for GRASP, 2.28% to 57.88% for CARRY and 0.73% to 37.52% for PLACE. This exploratory analysis used four validation draws per role. Much of the improvement persisted with a command-blind joint predictor. It never changed the planner, trained a new model or earned a physical success.

The stronger practical limit was execution. Of 48 final candidate attempts, 29 withheld release, eight reclosed, four stopped at withdrawal limits, one failed to open in response and six seated. On a separate, earlier B validation set, 0 mm seated in 6/8 starts. That goal was outside the final menu. The frozen scorer barely responded to a swapped rack image even though its fixture encoder retained the visible difference. Predicting the grip more precisely is unlikely to resolve both problems alone.

| Milestone | Status in this release |
|---|---|
| M1 | Recorder, teacher parity, sensor schemas, role ledger, disjoint image audit and instrument checks implemented. Real interruption recovery preserved partial evidence and issued no duplicate action. |
| M2 | Three learned actors passed the old-task development thresholds and the chained screen. Both wider-scope probe decisions are inconclusive at admission. |
| M3 | K=0 trained, deployed and replayed on the old menu. Intervention support is incomplete for CARRY. K=1 was ineligible. |
| M4 | Monitoring, restricted update paths, candidate comparison, fresh verification and transactional rollback are implemented in software. A qualified physical execution backend and blind C1 and C2 studies are outstanding. |
| M5 | Development reports and protected analysis code are available. No confirmatory role was allocated, opened or graded. |

### Evidence map

* [First choices, uncertainty, failures and runtime](CHOICE.md) includes all 13 methods, changed choices, paired losses and confidence calibration.
* [Model training, intervention records and recurrent-state analysis](MODEL.md) explains the measured support for the dynamics. [Experiment design](EXPERIMENT.md) describes the disjoint pools and controls.
* [Replay, environment, restore and source map](../../handoff/V2_01.md) includes the portable policy and planner packages. [Counts and budgets](evidence.json) and [release hashes](SHA256SUMS) bind the evidence.
* [Verification](verification.json) records the local raw-data audit, 80 v2 tests, 116 combined tests and the frozen-parent checks. The combined count includes the 80 v2 tests. Six warnings concern optional xFormers support.
* The [image audit](image-audit-k0_choice.json) compared the starts for all 979 charged v2 slots plus 216 legacy records. It found zero exact cross-role duplicates, including the two incomplete prefixes. This cannot exclude all visual or physical correlations.

### Limits, incidents and costs

The run charged **979 attempts in 113 reset families**. Of these, 977 have sealed observations covering 518,347 measured transitions including stationary holds. A terminated intervention supervisor left 488 GRASP targets in two partial records. The fault ledger accounts for those targets separately. The four never-started slots ran once. No interrupted attempt was replayed. See [incident hashes](interruption.json) and [recovery](recovery.json). An earlier waiting process exited after the base fits and before the downstream fits. The restart reused all completed units after verifying hashes.

The controller fitting logs record about 506 seconds of optimization and 6,068 teacher queries. The two world-model jobs charged 1,007 seconds wall time including host work. Simulator slots consumed roughly 13,534 seconds in aggregate, with up to two collectors in parallel. This sum includes initialization within slots and the final recorded times of the interrupted prefixes. It is neither elapsed user time nor a dedicated GPU benchmark. All three inference copies preserve their large originals. Each shrank from 2,805,031,366 bytes to 48,019,204 bytes by removing unused tensor backing storage. [First](compact-17.json), [second](compact-29.json) and [third](compact-53.json) logical-content digests are recorded.

The active exit is the previously registered K=0 branch of Section 8.4. **Do not spend the unrun probes or reserved confirmation data to tune this result.** The next separately registered study should first qualify controlled opening and withdrawal and a reliable sensor judge on the intended conditions. Include a centered fixed-action baseline. Test whether the scorer uses the changed rack with the same observed holds. Reassess the recurrent update against an equally informed control using predicted handoffs before considering a new target or autonomous repair study.

## Instrumentation

The frozen v1 reference is commit `42667e193da5b4d6018225012a1715ddb26688ef`. The versioned demonstration wrapper adds pickup height. A fresh run on all three original offsets at height 13 mm yielded **1,835 control ticks**. Replaying the same observed sequences through the original controller reproduced every one of the 16,515 target scalars, including withdrawal and settlement. This checks target parity on common measurements. Contact dynamics need not repeat bit for bit. [Replay receipt](parity.json)

The acquisition registry identified 381 historical jitter combinations. It reserves 373 fresh attempts across separate roles. The 176 later contrast trials are outside this allocation. Each started slot is charged. The acquisition screen makes no estimate of population-level performance.

The recorder captures five consecutive joint rows at each valid handoff, the actual target sent before each step and the following measured state. RGB is sampled every third control tick and at each skill boundary. Storage uses original lossless camera frames at boundaries, plus exact 128-pixel model crops at intermediate exposures. All 42 qualification trials and the 352 A/B archive trials also have full-resolution intermediate images. Other cohorts lack full-resolution intermediate recropping. The comparison view is reserved for post-execution review.

## Independent visual feedback

The fit panel contained 24 anonymous pairs of settled RGB views. A single assistant reviewer identified eight visual seats. The frozen judge matches orange tab silhouettes in both views to those examples with a rejection region. On a disjoint 24-attempt panel across eight new draws, the same reviewer graded the shuffled images without action identity or physical grades. The judge agreed on all eight seats and sixteen misses with no abstention. [Sealed validation](judge.json)

[Independent physical checking](instrument-audit.json) after sealing found the same eight seats. All 24 sensor-based arrival checks passed. Each IO and OI panel had four seats and eight misses. These were scripted demonstrations on two familiar free-pickup configurations. The misses were predominantly empty racks. This comparison cannot establish reliability on partial seats or ambiguous new fixtures. Retain physical grades in a separate evaluator and require a distinct audit before widening the claim.

## Evidence boundary

Raw and intermediate files are under `outputs/revision-v2-20261214/` on the lab machine. The repository excludes that directory. The training process uses sensor-derived supervision. The actor process receives only typed sensor packets, goals and a sealed checkpoint. The final grade is never a fitting label. Neither a demonstration nor a recorded-input shadow pass is autonomous success.

## What changed in the robot

The learned programs output seven arm increments, a per-finger jaw target and a continue, finish or abort decision on every control tick. They train on eight-row chunks and execute one row before looking again. A generic kinematic projection maps learned Cartesian and redundant-joint outputs to arm increments. The motor models use a GRU with a 64-coordinate state, frozen DINOv2 context, a trainable spatial path, current and past measured joints, previous targets and calibrated camera features. CARRY includes a wrist-to-endpoint regression fitted on demonstration sensors. The requested pickup point is derived from RGB and an assigned continuous intent. The intent still comes from a balanced schedule during acquisition.

The physical servo, actuator bounds, camera calibration, task order, handoff checks and final hold are fixed. The live learned actor owns motion, opening and withdrawal. The original breakaway and rack routines generate training demonstrations in a separate process. A checkpoint learns by imitation and supervised corrections. None of these acquisition runs test a world-model decision or autonomous diagnosis.

### Old-task learning

Twenty independent reset draws supplied 140 diverse demonstrations. The first learner used a prefix of 84. The full chunk baseline `bc04` and single-row comparator `one00` use all 140. The first correction fit `bc05` inherits `bc04`'s GRASP and CARRY weights. Its PLACE update adds one-row teacher queries on the first learner's states and increases loss on the first opening. The second fit `bc06` adds another round of queries. The teacher simulates its descent decision on recorded sensor prefixes and stops at the first opening or loss of a valid continuation. Its targets are kept separate from issued commands. The correction fit never receives a teacher-generated future state.

| Training-only cohort | Lifts | Arrivals | Withdrawals | Openings | Visual seats | Independent physical passes |
|---|---:|---:|---:|---:|---:|---:|
| [First learner](actor_rollin_fit-0-4.json) | 28 | 28 | 20 | 0 | 0 | [0/28](audit_only/actor_rollin_fit-0-4.json) |
| [First correction](actor_rollin_fit-4-8.json) | 28 | 28 | 28 | 10 | 10 | [8/28](audit_only/actor_rollin_fit-4-8.json) |
| [Second correction](actor_rollin_fit-8-12.json) | 28 | 28 | 25 | 10 | 7 | [5/28](audit_only/actor_rollin_fit-8-12.json) |

All attempts count. The first cohort had eight PLACE timeouts. Before the third cohort a persistent actuator saturation stop was added. Five consecutive proposed commands clamped by more than 0.010 rad or 5 mm per finger now stop an attempt. Three such withdrawals stopped. Each cohort contains four new draws and seven intents. Different draws, fit exposure and the new stop rule preclude a causal claim from these counts. Both candidate weights, validation allocation and selector were pinned before consulting the three physical result files. The selection and qualification gates use sensor evidence only.

The frozen visual judge correctly recognized two flush placements in the first correction round that **failed the task** because jaw clearance was lost. The physical checker requires an open gripper at the end as well as a seated, stationary tab. Preserve both counts. Report the post-release gap trajectory in future stages.

[Physical pass](first-learned-seat.mp4) · [Pass receipt](first-learned-seat.json) · [Physical failure after apparent seating](jaw-failure.mp4) · [Failure receipt](jaw-failure.json). Both show actual recorded camera crops and encoders, followed by the full-resolution settled review. A [standalone replay](replay-bc05-d4ca7150aaac614d483e.json) reproduced all 1,247 motor commands across both runs without the original task scripts, simulator or grader in the temporary package. An injected scripted PLACE import failed.

The first pair of simulator workers raced to publish an identical code hash. One stopped before creating a slot or issuing any action. The other completed its own allocation. A second launch filled the untouched allocation. The launcher now publishes the shared source seal before forking. The recovery test refuses to repeat an interrupted or spent slot.


### Selection and one-time qualification

The [selection receipt](actor-selection.json) chose `bc05` by the [frozen sensor rule](../../plans/revision-v2-policy-controls.json). On disjoint validation panels `bc05` recorded 9 visual wins, one unknown and 28 withdrawals. `bc06` recorded 7 visual wins and 24 withdrawals. The physical results opened afterward were [6/28](audit_only/actor_valid-0-4.json) and [7/28](audit_only/actor_valid-4-8.json), respectively. The two panels used different draws. The selector did not change.

**The learned chain completed the registered sensor screen. It passed the full physical criterion in 10/42 attempts.** Assigned actions exposed the strengths and limitations of the three policies. There was no pre-contact model choosing the best goal in these trials.

| Qualification measure | Evidence |
|---|---|
| Lift and carry | All 42 lifted and arrived across six independent draws. Median sensor-estimated centre error was 1.02 mm, with median hover height 91.74 mm. |
| Control | Within-draw rank correlation between commanded offset and measured first jaw crossing was 0.982 on all six draws. No early CARRY opening. |
| PLACE | Of 42 entries, 16 had corroborated openings. 39 reached withdrawal. Three sustained clamp stops during withdrawal count as failures. |
| Visual endpoint | 13/42, including three releases with an invalid final gripper state. The sensor screen measured a visual seat and a completed withdrawal. It did not require final jaw clearance after the earlier opening. |
| Physical endpoint | 10/42, all unaided. All three visual −12 mm seats on OI failed the gripper check. The 0 mm intent at 13 mm height passed on six of six draws. These goal-wise numbers are descriptive, with one execution per intent per draw. |
| Timing and limits | 22,527 learned target ticks. The median of within-attempt median policy latencies was 1.85 ms and the median within-attempt 95th percentile was 12.84 ms. Timings include the broker. They exclude physics, camera capture and planning. The servo clipped 9 arm and 1,605 jaw requests. No out-of-bound target was dispatched. The simulator waits for each inference. |

[Main sensor results](actor_qualify-0-6.json) · [Command audit and gates](actor-screen.json) · [Independent physical outcomes](audit_only/actor_qualify-0-6.json) · [Full-camera success](learned-qualification-success.mp4) · [Full-camera miss](learned-qualification-miss.mp4) · [Success receipt](learned-qualification-success.json) · [Miss receipt](learned-qualification-miss.json)

The last jaws measured 14.34, 0.32 and 23.06 mm in the three disputed trials. This is directly observable. The [development protocol](../../plans/revision-v2-development.json) requires terminal measured tip and gap for sensor completion in the subsequent study. The original selection and qualification results remain unchanged. The IO/OI visual reversal motivated a K=0 composition test, but these qualification results **do not establish a repeatable physical reversal**. A fixed zero-offset baseline is important whenever that goal belongs to the menu.

The video exports replay original lossless 1280 × 960 cameras, sampled every third tick plus exact boundaries. The native camera decoder checks the hash of every exposure before rendering. During the 45-tick final hold the previous boundary image remains on screen until the settled observation is available. The final evaluation view remains visible for four seconds.


### Paired behavior controls

The [registered comparison](../../plans/revision-v2-policy-controls.json) crossed two fresh draws with two fixture layouts and four goals. It used 16 starts per arm. Each run began from a new reset, with actual independent camera measurements. This design tests control and feedback over a small set of matched conditions. The effective number of independent draw groups is two.

| Controller | Lift | Arrive | Open | Withdraw | Visual seats | Physical passes |
|---|---:|---:|---:|---:|---:|---:|
| Selected learned chain | 16 | 16 | 8 | 11 | 4 | 4 |
| Demonstrator | 16 | 16 | 8 | 16 | 8 | 8 |
| Command-conditioned time replay | 16 | 16 | 8 | 16 | 6 | 5 |
| Single-step imitation | 0 | 0 | 0 | 0 | 0 | 0 |
| Full chunk baseline before correction | 16 | 16 | 0 | 10 | 0 | 0 |
| GRASP camera inputs fixed | 8 | 8 | 6 | 8 | 6 | 4 |
| CARRY camera inputs fixed | 16 | 4 | 2 | 4 | 1 | 1 |
| PLACE camera inputs fixed | 16 | 16 | 15 | 0 | 0 | 0 |

The correction package gained four physical passes over full chunk imitation without losing any. This comparison includes the additional correction labels and objective change. It does not isolate either factor. The selected controller lost four passes to the demonstrator. Relative to replay it gained two and lost three. GRASP vision improved lift coverage but tied on final passes. CARRY vision improved arrival. PLACE vision was needed to finish withdrawal on this panel. Changing one camera path also changes subsequent trajectories. No result here establishes a population benefit.

[Sensor ledger](skill-controls.json) · [Paired physical counts](audit_only/skill-comparison.json) · [Per-attempt terminal grades](audit_only/skill-controls.json) · [Individual qualification](actor-qualified.json) · [Isolated replay](qualifying-replay.json) · [Common first command](first-command.json)

In the per-attempt file, `success` is the physical verdict, while `unaided` additionally requires actor provenance. The generic `differences` array compares the visual label against `unaided`. It includes successful scripts and replay controls. Use `success` for comparing controllers, as in the table.

The three policies responded to masked input in the recorded-input test. The median per-attempt average absolute arm-target change was 9.37, 21.76 and 30.30 mrad for GRASP, CARRY and PLACE. The planner encoder recreated the recorded initial actor state on all 42 qualification trials. The largest absolute first-command differences were 0.000000239 rad and 0.000000012 m. These checks establish interface compatibility. Later experiments must test predictive value.


## Support transfer and branch closure

The [development plan](../../plans/revision-v2-development.json) required separate feedback qualification before the level and raised support panels. The policy and judge were unchanged. Of 24 starts, one failed to lift, 14 lacked a usable arrival measurement, four stopped during withdrawal and five reached settled review. All 14 missing arrival measurements arose from the wrist estimator's horizontal-hold approximation yielding a depth outside its calibrated domain. These estimates do not establish the true physical depth.

I reviewed the five anonymous paired images before seeing the frozen classifier or terminal grades. I called three seats and two misses. The classifier agreed on the two misses and abstained on all three apparent seats. Its 2/5 coverage failed the registered criterion. After closure, **all three apparent seats failed the footprint and flush checks**. Total physical success was **0/24**. My visual reading was wrong. The analysis preserves those calls and the model's abstentions. [Blind feedback](judge-transfer.json) · [Independent checks](audit_only/support-diagnosis.json)

[Both support probes closed as inconclusive at admission](probe-exit.json). All 112 action-probe and 64 hand-probe slots remain unspent. No decision to widen the grip reader, expand the action menu, or claim representation discovery is supported.

### Why the old-menu experiment remained eligible

[Section 8.4](../../REVISEWAM_2_0_ARCHITECTURE_DESIGN.md#pilot) permits a previously registered identifiable original-code comparison. The [four-coordinate plan](../../plans/revision-v2-archive.json) specified a visual validation crossover before the support check. It met its stated visual criterion on two independent IO and two OI validation draws. The later gripper audit limits what can be concluded from that observation. The practical question is whether the learned forecast predicts the executed command effects and improves choice under the **stricter final gap check**. Retain all failures even if a layout has no working command.

The original extension launcher applied the support-judge prerequisite to every archive. The [scoped admission check](../../training/revision_v2/domains.py) regenerates the registered schedule exactly. It permits the original validated free-pickup setup for placement and a separate rack-free archive that never executes PLACE. It rejects supported placement feedback and all representation-expansion claims. [Known-domain runner](../../training/revision_v2/known_tasks.py)

The first-command replay uses a sealed real sensor packet. A separate planning-process smoke test uses random synthetic network weights to test serialization, isolation and repeatability. Neither contributes task credit.


### Additional isolation checks

* The [full qualification replay](replay-bc05-e34563c9660e722cbc5b.json) reproduced **all 22,527 dispatched motor targets** from 42 attempts. The isolated loader received the frozen actor package and camera calibration. It could not import the teacher. The replay checked each input signature, all chunk outputs, the event logits, actor state and nine position targets. The counts were 10,332 GRASP, 4,846 CARRY and 7,349 PLACE commands. Final stationary holds are accounted for separately.
* The [decoded-image audit](image-audit-judge_transfer.json) compared 216 legacy start pairs, 373 acquisition attempts, 128 matched controls and 24 support-review attempts. It found no exact cross-role matches in the raw RGB images, pickup and wrist crops, paired crops or nest images. Correlated repeats remain grouped regardless of pixel differences. The test addresses exact reuse. Similar views and correlations between conditions remain possible.
* A software-only repair test found that AdamW can decay outputs without valid target rows. The correction routine now restores every unsupervised output row from the exact parent after optimization. In a test where only the first jaw target was labeled, only that linear output changed.

