# ReviseWAM 2.2 M2 practice and response checks

[Experiment report](../reports/revision-v22-stability-20261215/README.md) · [Release study](V2_2_RELEASE.md) · [Full design](../REVISEWAM_2_2_ARCHITECTURE_DESIGN.md)

Use the lab Python environment from the project root. Verification is read-only. No instruction below leases a start or exposes any held-out family.

```bash
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py="$HOME/miniconda3/envs/lab/bin/python"
"$py" -B handoff/check_v22.py --complete
"$py" -B handoff/check_v22_release.py
"$py" -B handoff/check_v22_stability.py
"$py" -B handoff/check_v22_stability.py --full
"$py" -B -m training.revision_v22.run tests
```

The default stability check reads the repository, validates the previous release manifest, reconstructs signed motor allocations in order and recomputes the practice summaries and decisions. It needs the Python dependencies of the training code. The full check additionally needs the ignored local data and CUDA. It revalidates each raw seal and actuator history, reconstructs the quadratic projection and exported parameters, then recomputes the timing comparison from the stored optimizer results. The full fit used CUDA for the seed average. Use the same arithmetic to compare checkpoint bytes. CPU averaging can change the last bit. The command replay receipts document the original isolated policy reruns. The default checker does not relaunch the simulator or those live experiments.

## Local artifacts

The signed public allocation chain is in `reports/revision-v22-release-20261215/`. The evidence and independent extension manifest are in `reports/revision-v22-stability-20261215/`. Keep every prior role and chain head. A signed assessment can appear as a predecessor in the allocation chain without authorizing its images or outcomes for training. The private allocation key is unnecessary for verification and must stay outside the working model and the shared archive.

In addition to the parent release artifacts, restore these directories under `outputs/revision-v22-20261215/stability/` for a full check.

| Directory | Contents and use |
|---|---|
| `opening-practice/` | 56 unassisted motor practice records including all stops. No placement score. |
| `jaws/` | Original demonstration and unassisted prefix tensors, three-seed readout optimization records and two rejected exports. |
| `projection/` | Weight-only quadratic calibration. Rejected offline. |
| `settling-practice/` | 56 assisted practice records. Each original learner proposal is stored separately from the combined training action. |
| `timing/` | Independently supervised first-opening tensors, fold results and rejected exports. |
| `refusal-probe/` | 24 independently assigned response checks in the screening lane. No future training use. |
| `logs/` | Diagnostic launch and numerical verification logs. Keep failed attempts alongside completed ones. |

The motor worker used in assistance is a dedicated [training worker](../training/revision_v22/settling_worker.py). The [deployment worker](../training/revision_v22/release_worker.py) has a separate runtime identity and command acknowledgement contract. No instructor rule or instructor-selected command is a valid live WAM output.

Any further collection needs a new signed allocation chained after the [refusal intervention head](../reports/revision-v22-release-20261215/refusal-probe-sources.json) verified by `refusal_probe.signed_screen()`. The active qualification remains negative. Keep the learned motor versions frozen for any new diagnosis. Earlier protected cohorts, the spent M1 reservation and Phase E remain unavailable.
