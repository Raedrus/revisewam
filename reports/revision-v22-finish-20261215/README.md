# ReviseWAM 2.2 · A time limit became a finish label

**We found an error in the supervision for PLACE.** The original teaching routine could exit when its withdrawal budget ran out. The label builder treated the final movement as a successful finish either way. The policy learned to finish much lower for some grasps than for others. The [earlier memory analysis](../revision-v22-continuation-20261215/README.md) showed where that association was represented. The data audit now explains why the model had an incentive to learn it.

**Decision.** Keep the recurrent motor policy and distinguish a demonstrated finish from a truncated recording in the next independent training study. Keep the original execution limits and success criteria. This diagnostic has no deployment authority. M2 remains open.

## What the instructor actually taught

The [instructor](../../training/revision_v22/clearance_teacher.py) holds the open command for 22 ticks and then attempts to withdraw until its measured tip height reaches 110 mm, for at most 95 commands. The [collector](../../training/revision_v22/clearance_demo.py) recorded a normal withdrawal on return. The [label builder](../../training/revision_v2/control_data.py) marked the last command as a finish. [Optical PLACE training](../../training/revision_v22/release_data.py) already handled a gripper that never opened, but did not distinguish a withdrawal cutoff.

We replayed the instructor from recorded joints and the signed optical handoff. All 56 original demonstration assignments were retained. Eight had no PLACE trace. Among the remaining 48, **32 exhausted the withdrawal budget before reaching the instructor's target**. Across the eight predicted positions in each action chunk, these trajectories supplied 256 unsupported finish targets. We retained all 10,549 executed PLACE commands. Only the unsupported completion event was masked in the diagnostic.

| Assigned offset and height | Demonstrations | Timed out below 110 mm | Median tip height after last command |
|---|---:|---:|---:|
| −12, 13 mm | 8 | 8 | 90.31 mm |
| 0, 13 mm | 8 | 8 | 97.79 mm |
| +12, 13 mm | 8 | 8 | 107.13 mm |
| +12, 17 mm | 8 | 8 | 109.06 mm |
| +22, 13 mm | 8 | 0 | 110.35 mm |
| +32, 17 mm | 8 | 0 | 110.40 mm |
| +32, 13 mm | 0 of 8 | — | — |

**Timing matters.** Five demonstrations were below the 90 mm evaluation floor at the decision tick, three immediately after that command, and zero after 45 settlement ticks. A timeout at the instructor's 110 mm target does not establish a failed task. The sensor floor for the first finish in the prior offline protocol, the task clearance check after settlement and the teacher's target answer different questions. We left the prior verdict and all thresholds intact.

## An isolated test of the label effect

The [registered diagnostic](../../plans/revision-v22-finish-evidence.json) used the original 48 demonstration histories to fit small logistic finish predictors. All three original P1 members stayed frozen. Each pair of readouts used identical inputs and fitting settings. One retained the old endpoint labels, the other excluded the unsupported final event. The smaller input consisted of current vertical position and velocity, both finger positions and both previous finger targets. No grasp identity, timer, release flag or height threshold was passed to the predictors.

We scored the fixed readouts on the [earlier 112 practice assignments](../revision-v22-continuation-20261215/practice.csv). Eighteen had no instructor handover and six ended in a veto. The table measures the 88 completed assisted withdrawals and records any proposal before measured opening separately. The last column requires both correct timing and height.

| Input and label | Proposed finish while closed | First post-opening finish below 90 mm | No post-opening finish | Post-opening finish ≥90 mm | Valid without earlier false finish |
|---|---:|---:|---:|---:|---:|
| Unchanged P1 reference | 27 | 13 | 1 | 74 | 52 |
| Frozen P1 features · original | 4 | 13 | 1 | 74 | 70 |
| Frozen P1 features · censored | 0 | 0 | 1 | 87 | 87 |
| Six sensor values · original | 0 | 0 | 0 | 88 | 88 |
| Six sensor values · censored | 0 | 0 | 0 | 88 | 88 |

On the same full features, censoring removed all 13 low post-opening finishes. All 13 involved the −12 mm grasp. With the six sensor values both label variants met the 90 mm criterion, but the median predicted finish moved from 98.28 to 106.39 mm when the cutoff labels were masked. The median lead over the instructor fell from 19 commands to five. The smaller readout and the full readout have different capacities. The experiment isolates the label effect within each input family.

**No 88/88 placement claim.** These previously inspected training observations came from an instructor-controlled withdrawal, so the recorded inputs remain available even after a hypothetical earlier finish. The new probes distinguish finish from continue. They have no abort authority, never controlled a finger or joint, and never determined seating. No reviewer grade, simulator state or evaluated trial was used. The original failed refit stays closed.

## Reproducibility and next test

[Complete demonstration inventory](demonstrations.json) · [Readout coefficients](readouts.json) · [All exercise records](predictions.json) · [Verification receipt](verification.json)

From the project root use the lab environment and single-threaded BLAS. The full check needs the [prior raw archives](../../handoff/V2_2_CONTINUATION.md), PyTorch, SciPy and CUDA. It reproduces each CPU regression and the original feature extractions. It neither changes an actor nor starts a simulation.

```bash
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py="$HOME/miniconda3/envs/lab/bin/python"
"$py" -B handoff/check_v22_finish.py
"$py" -B handoff/check_v22_finish.py --full
"$py" -B -m training.revision_v22.run tests
```

The next policy comparison must preserve the observed movement and the ability to abort, remove the unsupported finish supervision, and test the learned finish decision on new evidence. It must verify the first decision and the accepted actuator stream, delayed response, ordinary placement and retention separately. A fresh challenge is required before any claim of improved live behavior.
