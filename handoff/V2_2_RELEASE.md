# ReviseWAM 2.2 · M2 release study

[Current result](../reports/revision-v22-release-20261215/QUALIFICATION.md) · [Training](../reports/revision-v22-release-20261215/LEARNING.md) · [Shared-prefix diagnosis](../reports/revision-v22-release-20261215/ISOLATION.md) · [Command verification](../reports/revision-v22-release-20261215/BANK.md) · [Parent 2.2 handoff](V2_2.md)

The previous M1 live reservation is spent. The signed M2 assessment failed retention. Keep the selected extra-demonstration P1 in its own directory. Never promote it by reinterpreting unknowns, scoring the qualification again or substituting the later intervention. The independent physical scorer is reporting-only. The free pickup family still lacks natural invalid handoffs. Task-level learning and blind confirmation remain closed.

## Local checks

Run at the repository root with the lab Python environment. These are non-actuating commands.

```bash
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m training.revision_v22.release_run status
python -B handoff/check_v22.py --complete
python -B handoff/check_v22_release.py
python -B handoff/check_v22_release.py --full
python -B -m training.revision_v22.run tests
```

The portable check reconstructs signed authorizations and report calculations from tracked-format records. Full verification also checks the local raw sources, command histories, model files and preserved launch evidence. Test and check logs were captured before writing the final file inventory. Counts of file checks include dependencies shared by different authorities.

## Locked records

The [study directory](../reports/revision-v22-release-20261215/) holds the signed allocations, protocol receipts, measurements, report-only comparisons, video indexes and verification results. Raw data live under `outputs/revision-v22-20261215/`. The local allocator key is excluded from source control. No private key is required for verification. Checkpoint hashes and data lineage are in the corresponding authority files.

| Source store | Authorized purpose |
|---|---|
| `clearance-demo/` | Feasibility and readback audit only. Initial summaries preceded digital signatures. The initial exploratory `release_pose` CLI was superseded by the fresh signed allocation. |
| `signed-teacher/`, `release-fit/` | Dedicated teacher data and six initial P1 fits. No seat grading. |
| `release-rollin/`, `release-refit/` | Disjoint learner-state collection and two matched refits. No seating oracle. |
| `release-validation/` | Sensor-only development selection. Isolated offline comparison of the selected actor bank. No fitting. |
| `place-qualification/`, `place-qualification-rgb/` | Locked assignment, actor writes and blind decisions. No refitting or model selection. |
| `scoring-only/place-qualification/` | Independent post-lock physical scoring only. Never mount in the model or fitting process. |
| `matched-place/` | Sensor-only intervention with one replayed prefix in each pair. No ordinary task credit or new qualification. |

The planning interface must use `OpticalBank` for this candidate. Passing the same P1 tensors to the original decoder omits the learned optical reference. The [isolated parity entry](../training/revision_v22/release_bank_isolated.py) excludes an initializer that imports a training dataset. Identity checks bind the full resolved runtime. No live actor selection or dynamics claim is authorized by that proof.

## Remaining research decision

The current candidate has substantially stronger execution and one genuine physical loss on the primary comparison. The pre-registered diagnostic did not reproduce a systematic loss on matched holds. The single observed center-grip miss cannot supply a target for a new repair. The next meaningful intervention needs a repeatable failure mechanism on independent permitted practice or a distinct source of training evidence. No further fixed-panel repeats are justified for this checkpoint. Any future candidate must face a new registered test including protected draws. The learned policy also made one fixed grip perfect on this small panel. Future planning evidence must establish a real opportunity to choose between actions before claiming decision benefit.
