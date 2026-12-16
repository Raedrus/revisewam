# ReviseWAM 2.2 · Verifying the release and withdrawal experiment

[Result](../reports/revision-v22-continuation-20261215/README.md) · [Official specification](../REVISEWAM_2_2_ARCHITECTURE_DESIGN.md) · [Previous study](V2_2_COORDINATION.md)

## What the video shows

The approach uses assigned goals, the learned GRASP and CARRY policies, the optical admission test and the optical PLACE policy. The learner's first full opening proposal is recorded separately. An instructor supplies any subsequent actions, beginning **on that tick**. A delay arm withholds the instructor's opening for 36 commands. The delay is an external training intervention. The actor has no delay flag. The starts in the two columns are independently executed siblings and can reach different poses before the intervention. An earlier failure has no replacement start.

The [movie](../reports/revision-v22-continuation-20261215/continuation-pairs.mp4) shows the first assigned reset parent, every target and both racks. Within a chapter, zero is the learned proposal. The applied target is the command for the coming interval. The gap is the encoder reading at the beginning of that interval. The 30 Hz display repeats the latest 10 Hz RGB observation and marks repetitions. Final images come from the settled camera packet. After an early exit with no proposal the column shows the outcome. The [chapter list](../reports/revision-v22-continuation-20261215/continuation-pairs.json) uses zero-based frame numbers.

## Read-only verification

From the project root in the lab environment, use the following commands.

```bash
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py="$HOME/miniconda3/envs/lab/bin/python"
"$py" -B handoff/check_v22_coordination.py
"$py" -B handoff/check_v22_continuation.py
"$py" -B handoff/check_v22_continuation.py --full
"$py" -B -m training.revision_v22.continuation_finish verify
"$py" -B -m training.revision_v22.run tests
ffmpeg -nostdin -v error -xerror -i reports/revision-v22-continuation-20261215/continuation-pairs.mp4 -f null -
```

The default check uses public receipts and the prior signed history. It checks the allocation, every parent and sibling, blind lock, summary, table and film selection, and any authorized model roster. The counts are rebuilt from all recorded starts. A separate `--status` mode reads the signed source journal while the worker runs. A count confers no authority to train.

The full check also verifies all original archives and the issue and readback streams. It reconstructs the first eligible proposal, compares the instructor's sensor-driven actions and aborts to the raw targets, recomputes the sensor reduction, and binds the camera bytes to the locked prediction. The collection-time shuffled audit separately replays the isolated learned commands and frozen RGB reader. When the learning study is eligible, the full check requires CUDA. It re-encodes the actual sensor sequences, checks the learner's recurrent features, loads all 24 saved members, and reproduces their held-parent outputs and vertical errors without fitting. A changed command on a recorded history gives no evidence about what the next observation would have been.

## Restore requirements

Keep the prior artifacts in the [coordination guide](V2_2_COORDINATION.md). Also retain the following.

| Location | Content |
|---|---|
| `reports/revision-v22-release-20261215/release-continuation-*.json` | Public signed allocation and closed source manifest |
| `reports/revision-v22-continuation-20261215/` | Authorizations, assignments, anonymous RGB lock, audit, results, tables, movie and verification pins |
| `outputs/revision-v22-20261215/release-continuation/<slot>/` | Original images, motion, issued targets, actuator readback, learner trigger, instructor labels, leases and seals |
| `outputs/revision-v22-20261215/signed-sources/release-continuation/` | Ordered source journal for the status command |
| `outputs/revision-v22-20261215/continuation-fit/` | If admitted, the 112 cache entries, held-parent weights and per-seed start and completion receipts |

The public verification path needs no signing key. Keep private keys and raw training archives out of distribution. Do not rerun enrollment, collection, fitting, lock or publication commands to reconstruct a missing artifact. A missing consumed trial stays charged.

## Separate timing tests for future revision work

[Staged monitoring](../training/revision_v22/staged_monitor.py) is a software-only implementation of §8.2. The trusted recorder must pin each digest outside the journal **before motion**. A signed arrival follows a pickup prediction. An admitted placement prediction binds to that same arrival packet before any placement consequence. Each pickup incurs exactly one charge. A refusal closes the attempt and suspends affected channels. The independent scorer must attest the actual observation window. Hashes alone cannot establish what that service saw. An alarm carries the frozen model identity, observed charges and excluded opportunities into the competition contract. It makes no repair decision.

[Tests](../training/revision_v22/tests/test_staged_monitor.py) use synthetic packets and temporary keys. There was no physical monitor, repair, SELECT, VERIFY or confirmation enrollment in this study. The signed journal cannot replace a qualified reviewer, deployment isolation, an independent clock and pinned history, or empirical evidence of useful revision.
