# ReviseWAM 2.2.5 · An integrated simulation under learned control

**The WAM linked perception to all three motor policies on all eight primary starts. It seated the tab on four.** It chose the same −12 mm offset, 13 mm height on every start. This worked on all four OI setups and none of the four IO setups. It tied the fixed policy in total seats. The decision mechanism is operational. This comparison did not establish a benefit from planning.

[Watch the first setup, including the failed seating](live-wam.mp4) · [All 64 starts](all-executions.csv) · [Implementation guide](../../REVISEWAM_2_2_5_PROTOCOL.md) · [Verification](../../handoff/V2_2_5.md) · [Separate follow-up](matched/README.md)

![Independent seating outcomes and every selected grasp](outcomes.png)

## What controlled the robot

The WAM received RGB, the latest five encoder readings, its previous applied target and a public station goal. It scored all seven grasp arguments, CARRY and PLACE under eligibility checks. It recorded the decision before the selected actor produced a proposal. No task stage, fixture identity, scene parameters, other trial outcomes or simulator verdict entered the decision. BC05 GRASP and CARRY and the three P1 PLACE members remained frozen. The model owned the target and the actor generated the motor commands. Generic bounds and handoff checks could veto a command. The simulation held the final accepted target for 45 ticks after a normal withdrawal.

There were **34 fresh observations with more than one admitted motor skill** across the eight world-model starts. The original controller chose to leave an active skill on one such observation. All eight invoked GRASP, CARRY and PLACE. Seven reached the end of withdrawal, one aborted during PLACE. In the separate memory-reset arm, all eight runs invoked all three skills with 15 actual cold restarts at completed nonterminal handoffs. Four seated. The entered skills and gestures are learned. Many decisions had only one supported skill. The tests do not isolate a routing advantage over a gate, fixed sequence or a direct stage recognizer.

## Registered comparison

| Method | Confirmed open and clear | Independently seated | Reached a scorable terminal state |
|---|---:|---:|---:|
| Three-seed WAM | 4/8 | 4/8 | 7/8 |
| Direct RGB | 3/8 | 3/8 | 8/8 |
| Same-action retrieval | 2/8 | 2/8 | 6/8 |
| Training-best fixed | 4/8 | 4/8 | 7/8 |
| Exchanged predicted holds | 2/8 | 0/8 | 6/8 |
| Direct endpoint substituted | 4/8 | 4/8 | 8/8 |
| Center | 2/8 | 0/8 | 4/8 |
| WAM with memory resets | 4/8 | 4/8 | 8/8 |

The actual release target missed its prespecified six-of-eight threshold. The WAM gained two seats and lost one relative to direct RGB. Against the original endpoint control it made identical choices. The fixed control had seven valid pairs and no decision differences in those pairs. Exchanging the predicted hold distributions changed all eight choices to the center and lost four seats, so the predicted consequences did affect the decision. This intervention did not make the world model better than simpler alternatives. Four independent parent setups limit inference.

**Opening is an imperfect proxy.** There were four open-and-clear misses. Across the 64 assignments, 54 terminal states could be scored, 21 seated and 33 failed. Seven ended in a withdrawal abort, two were refusals and one was a technical interruption. The raw reviewer produced one false seat. The full sensor event chain awarded no false seats in this panel. The [two earlier raw errors](../revision-v221b-20261215/README.md) still stand. No reviewer training, scoring-based optimization or deployment qualification occurred.

## Where the decision lost information

The [practice roster](practice.json) has 154 fresh assignments on 15 distinct setups, with 78,051 actor calls and 83,492 checked writes including holds. All were replayed. Only the fit roles could supply learning examples. The [archive](../revision-v223-20261215/PREPARATION.md) supplied 42 previously recorded hand observations on three other parents to define support. Read the [inventory](INVENTORY.md) before interpreting transfer to the original nominal environment.

All 56 old B fit attempts reached placement. There were 18 observed openings and 16 confirmed clear withdrawals. Every seed predicted all fit openings correctly. On 16 separately held starts, opening accuracy fell to 11, 10 and 11. The opening Brier scores were 0.227, 0.328 and 0.255. The corresponding fixture-only scores were 0.304, 0.366 and 0.300. Hand-only scores were 0.307, 0.414 and 0.362. These are checks of individual held placements. Successor estimates over a proposed distribution of hands are a different prediction.

On six of the eight world-model starts, the highest initial release estimate was below 0.004. The action ordering then depended on very small differences. In a separate **training-only diagnostic**, assigning the 56 measured hand codes to the frozen four-cell dictionary placed all 16 clear withdrawals into one cell for seed 22502. On the other two seeds they occupied two cells. The small codebook and a high-capacity response head were plausible sources of the failure. The next experiment keeps the original snapshot intact and tests a different representation of the forecast distribution and a joint hand–fixture readout together. It cannot attribute an improvement to just one of those changes.

## Reproducibility and limits

- [Model fit](models.json) · [Held placements](held-placement.json) · [Locked deployment bundle](release-bundle.json) · [Module sizes](profile.json)
- [Registered live plan](../../plans/revision-v225-live.json) · [Signed roster](v225-release-sources.json) · [Native replay report](live-replay.json) · [Sensor verdict](sensor-results.json) · [Independent scoring](independent.json)
- The first fixed-policy assignment stopped after one applied command because my logger called an array method on a list. Its proposed, issued and read-back target matched. The missing joint window prevents full replay of that start. I retained it as a failure and removed only its unavailable matched pair. The [correction](readback-recovery.json) preserves all model, control and scoring rules. The other 63 attempts reproduced every decision and actor output. The totals include 36,272 actor calls, 36,265 accepted active targets and 2,430 settlement holds.
- Original camera and command files were staged on a faster local volume after the initial slow disk writes. The project copy was restored under the original paths with all source hashes checked. Wall-clock measurement includes simulator rendering, I/O, process communication and readback. Whole-cycle medians were 55.7 ms on fresh exposures and 45.4 ms on cached ticks. This was a 30 Hz simulated control clock. It was slower than real time.
- The 64.3-second video shows the first scheduled setup on both fixtures, with continuous and reset memory. The first IO attempt visibly misses and its miss remains in the results. The overlay shows a release estimate, followed by a separate physical verdict. Camera footage plays at twice simulated speed.

## What the robot chose to revise during ordinary work

The [separate development rehearsal](../../plans/revision-v225-stream.json) began with the unchanged WAM after the first 64 starts were closed. No assignment specified a grasp. The controller again chose −12 mm at 13 mm height on every one of the eight fresh work attempts. It had eight measured arrivals and no observed consequence for any other grasp. All hand measurements came from the frozen reader. The update saw only the chosen argument, the original probability vector and the subsequently observed hand cell. There was no batch of new fixture placement labels.

**The registered update kept the existing forecast for every argument.** For the only tried action, a small conditional-count update reduced average leave-one-parent-out Brier loss across all three seeds. Two of those gains were effectively zero. Only three of eight individual parents improved. The rule required improvement on a strict majority. Untried actions had no support for a change. The [memory](stream-bank.json) therefore has zero added counts. This is the decision of a conservative update rule for one possible repair. It does not establish autonomous diagnosis among competing causes.

On [eight later matched pairs](stream-result.json), the frozen parent and candidate made identical choices. The difference in grip forecast error for the same candidate observations was exactly zero. The parent achieved four clear withdrawals and the candidate three. In the sixth pair the candidate execution aborted during withdrawal. These were distinct sensor captures and executions. No revised probability caused that loss. No seating verdicts were collected in this rehearsal. The original model is still the default.

[Practice observations and leave-one-out tests](stream-learning.json) · [Independent practice replay](v225-encounters-replay.json) · [Frozen candidate identity](stream-bundle.json) · [Evaluation replay](v225-later-replay.json)

## Research status

The model-to-motor connection now covers an entire simulated task. The original system failed the release and incremental planning checks. The [new grasp comparison](matched/README.md) is a separate prospective development result. RQ1 still needs discovery of a new hand distinction and controlled rereading of older pickups. RQ2 still needs a reproducible advantage over equally informed direct methods and competing skill routes. RQ3 still needs an admitted repair that wins on a later independent comparison and protects earlier successes. The existing evidence cannot support an unrestricted autonomous revision claim, real-world operation or a conference confirmation. M5 remains sealed.
