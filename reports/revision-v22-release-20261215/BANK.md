# WAM motor compatibility

**All 22,805 commands from the selected actor's 42 development starts reproduced exactly.** A copy of the WAM actor bank previewed each proposal. A separate call then used the active bank. The proposal, historical recorded policy output, dispatch checks and recorded actuator write all had to agree. The preview had no command-writing capability.

[Offline protocol](../../plans/revision-v22-release-bank.json) · [Runtime receipt](candidate-bank-replay.json) · [Adapter](../../training/revision_v22/release_bank.py) · [Process boundary](../../training/revision_v22/release_bank_worker.py) · [Independent comparison](../../training/revision_v22/release_bank_check.py)

The placement training worker conditions P1's pose-error features on a learned optical reference. Loading those same weights into the old P1 preview would silently lose the reference. The versioned adapter binds it to the selected actor at the measured PLACE entry. A private preview gets its own binding. A running invocation refuses a replacement measurement. The public station and other goal fields remain fixed. The decoder explicitly returns no categorical jaw output because the continuous P1 logit is a training signal and the rollout code interprets a third tensor as a discrete control mode.

The first isolated launch stopped before the first call when a package initializer attempted to import an unavailable dataset. The [isolated launch record](candidate-bank-isolation.json) binds that failure and the corrected model-only namespace. The actor process received model files, a locked optical transform, sensor observations, allowed goal parameters and invocation signals. It could not read the dataset, reviewer or simulator.

| Replayed skill | Commands |
|---|---:|
| GRASP | 10,317 |
| CARRY | 4,677 |
| PLACE | 7,811 |

The parallel numerical check used the rollout proposal function and analytical PandaFK. Maximum arm-target difference was 0.2385 µrad against the 100 µrad threshold. Maximum finger-target difference was zero against 20 µm. No discrete event changed. The comparison uses actual measured prefixes and says nothing about accumulated prediction error on imagined future states. Task order and candidate selection were supplied by the development protocol. No model chose a switch or an action alternative in this replay.

## Runtime measurements

The [profile](motor-profile.json) reports a stored motor bank of 430,148 neural parameters across GRASP, CARRY and three P1 members. The three members updated 61,824 parameters each. Counts include each member's stored vision layers even though their frozen outputs can be shared. The optical reference adds 168 fitted coefficients and 12 normalization constants. One frozen DINOv2 checkpoint contains 22,056,576 parameters and separate processes can hold distinct copies. These counts exclude the independent instruments, task-level model, other calibrations and planner.

| Candidate skill | Calls | Median | p95 | p99 | Calls over 33.3 ms |
|---|---:|---:|---:|---:|---:|
| GRASP | 20,328 | 1.33 ms | 5.24 ms | 5.49 ms | 2 |
| CARRY | 9,652 | 1.39 ms | 5.35 ms | 5.61 ms | 0 |
| PLACE | 15,652 | 2.44 ms | 6.39 ms | 6.68 ms | 0 |

The maximum was 167.02 ms. The qualification timers cover the motor process call, including its communication. They exclude simulator rendering, acquisition, planning and final write verification. No end-to-end real-time or physical-robot claim follows.
