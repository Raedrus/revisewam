# The three-second warning held on 24 fresh resets

**13 December 2026 · Isaac Sim development study · [Master §21.23](../../REVISEWAM_ARCHITECTURE_MASTER.md#s21-23)**

Three seconds into PLACE, the gripper was farther from its horizontal target in every +32 mm attempt that later missed than in any attempt that seated. The fixed 0.35 mm warning caught **13 of 13 misses** with **zero false alarms in 11 seats**. Every miss was flagged at least 26 commands (0.87 s) before the decision to open the gripper. The controller proceeded unchanged.

![At three seconds all 13 misses are above the fixed warning line and all 11 seats are below. Four of the misses have an alternative that seated.](step90.png)

## What was fixed in advance?

The [earlier screen](../revision-io-timing-20261213/README.md) searched 2,084 combinations. It suggested a time and a signal, with no result passing its multiple-comparison check. The [fresh protocol](../../plans/revision-io-step90.md) fixed **one** comparison before capture. We chose 0.35 mm inside the earlier gap of 0.199–0.515 mm and kept the direction, signal, time, threshold, population and decision rule fixed. The [precommit](../../outputs/revision-io-step90-20261213-v1/precommit.json) includes the schedule, endpoint code, prior sources and master version.

The robot completed 90 control commands after arrival at 30 Hz. Before the next command, a passive observer measured the horizontal distance between the gripper tip reconstructed from joint feedback and the controller’s estimated target. Reset RGB supplied the rack estimate. The lift wrist view and joints supplied the grip correction. The measurement concerns gripper tracking. The true tab position, possible contacts and cause of the miss remain unknown to this observer.

| Eventual +32 result | Resets | Error at 3.00 s | Warning | No warning |
|---|---:|---:|---:|---:|
| Fully seated | 11 | 0.132–0.324 mm | 0 | 11 |
| Failed after release | 13 | 0.392–1.005 mm | 13 | 0 |

All 24 arrived, had an eligible reading and released. There were no partial seats, withheld releases, missing measurements or replacements. The minimum lead across all 24 was 22 commands (0.73 s). On the 13 misses the lead was 26 commands once, 28 once and 90 eleven times. These intervals end at the controller’s decision to open. The actual instant of losing contact was unmeasured.

**Primary test passed.** The plan required at least 20 eligible resets, six per class, AUC ≥ 0.80 and one-sided exact p ≤ 0.05. All 143 seat–miss comparisons ordered correctly, giving AUC 1.00. Only one of 2,496,144 assignments was as extreme under exchangeable labels, p = 4.006 × 10⁻⁷. The [independent enumeration](independent.json) agreed with the [rank calculation](summary.json). Sensitivity, specificity and precision were each 100% on this sample. The closest seat was only 0.026 mm below the cutoff. This small gap and the single simulated rack condition limit any inference about tolerance to noise or transfer.

## What could a better first choice change?

| Commands that seated | Fresh resets |
|---|---:|
| +12 only | 4 |
| +32 only | 7 |
| +12 and +32 | 4 |
| None | 9 |

All 72 scheduled branches arrived. The −12 command never seated. Both the incumbent and the revised forecast with the sliding scorer preferred +32 on all 24 resets in all three seeds. Each therefore scored **11/24** on the executed alternatives. These are sealed rankings evaluated on a forced command bank. The seeds share the same executions.

On resets **2, 10, 12 and 17**, +12 seated while +32 released and failed. The other nine warnings occurred on starts where every available command failed. Even a perfect first choice from this menu could account for only 15/24 seats on these executions. Switching after a warning or restarting the task was never tested.

**Decision** · Keep v3, all models and motor routines frozen. The warning is a human-selected observation during placement. It cannot enter the first-choice input. The next question under [§16.1](../../REVISEWAM_ARCHITECTURE_MASTER.md#s16-1) is whether information available before pickup distinguishes +12-only from +32-only starts. Treat the warning as a later diagnostic label. Require a comparison against the incumbent and fixed choices on independent starts before claiming a gain. No training, policy intervention or reserved evaluation occurred here.

## Evidence

The anonymous sensor replay reproduced every frozen ranking. The online observations were saved before the terminal grades and independently reconstructed from recorded sensors. The batch readings were sealed before the grade join. All 18,813 PLACE commands replayed exactly. The simulator used scene data to set up and verify the rack, then object state to grade settlement after withdrawal. No such state entered the warning or the sensor-only ranking path.

[All 24 primary readings](primary.csv) · [All 72 attempts](attempts.csv) · [Frozen choices](choices.csv) · [Input audit and reproduction](replay.md) · [Pre-grading hashes](before-grading.sha256) · [Sensor seal](sensor-seal.sha256) · [Evaluation receipt](../../outputs/revision-io-step90-20261213-v1/closed.json) · [Checksums](SHA256SUMS)

The 223 regression and endpoint tests passed. Displayed reset numbers start at one. The raw manifest indexes from zero.
