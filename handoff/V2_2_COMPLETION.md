# ReviseWAM 2.2 · Learned completion study

[Official design](../REVISEWAM_2_2_ARCHITECTURE_DESIGN.md) · [Previous experiment](V2_2_CONTINUATION.md) · [Label audit](../reports/revision-v22-finish-20261215/README.md) · [Readout contract](../reports/revision-v22-finish-interface-20261215/README.md)

## What actually drives the arm

The M2 validation host assigns an initial grasp intent, the usual GRASP, CARRY and PLACE order and one immutable policy version. Each skill produces its own motor commands. The host supplies calibrated observations and a common motor guard. An instructor, a placement label, a timing schedule and a simulator measurement have no input port on the deployed policy. This assessment cannot test which skill the WAM would choose or whether a different prediction improves selection.

| Version | Motor and abort source | Finish versus continue |
|---|---|---|
| Original | Frozen optical P1 development parent | Original three-member event logits |
| Finish only | Same frozen members | Eight learned event positions from six current sensor values per member |
| Feedback | Rehearsal with censored teacher labels and sensor-response corrections on the last trunk layer, motor and event heads | Same new finish readout |

The original 2.1 P1 in the older protected qualification is a different model from the optical parent here. A development gain cannot replace that comparison. The original failed fold study remains closed.

The [fit](../training/revision_v22/completion_fit.py) rebuilds the supervised controls from the signed optical demonstrations and the permitted practice cache. It cannot import a rejected fold into the deployment bundle. It retains the teacher's movement when the endpoint observation was censored. The local readout has no hand-authored height threshold and sees no hidden task condition or tactile flag. It recomputes the three independent linear margins at all chunk positions, averages them and preserves the abort margin of the applicable recurrent policy. The finish probabilities are uncalibrated. No task-level probability estimate can be inferred from them.

The [worker](../training/revision_v22/completion_worker.py) applies row one. It sends a fresh proposal only after receiving the actual previous command and the next observed history. The [WAM bank](../training/revision_v22/completion_bank.py) binds the optical frame once on entering PLACE. A preview has a private copy of the clocks, actor memories and sensors. The corrected event computation must run after averaging the members, including during imagination. Unbound calls to the earlier per-member decoder fail. Use the new module's `proposal` and `advance` when previewing this model. A numerical replay tests software compatibility and one-step action calculations. It cannot validate future state prediction, a learned router or causal planning gains.

## Read-only verification

Run the commands below from the repository root. Use the lab environment with the earlier signed archive and the original pinned DINOv2 cache for the full GPU checks.

```bash
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py="$HOME/miniconda3/envs/lab/bin/python"
"$py" -B handoff/check_v22_finish.py
"$py" -B handoff/check_v22_completion.py
"$py" -B handoff/check_v22_completion.py --full
"$py" -B -u -m training.revision_v22.completion_bank_check verify
"$py" -B -m training.revision_v22.run tests
ffmpeg -nostdin -v error -xerror -i reports/revision-v22-completion-20261215/learned-place.mp4 -f null -
```

The default verifier checks public receipts and assignments including the historical signature chain. It requires the full published comparison and movie. The `--status` option reads only enrollment, the signed local journal and whether locks exist. The raw verifier also checks all incoming measurements, recorded proposals and issued and read-back targets, reproduces the training-source assessment without optimizing, replays the isolated entry packets, and reconstructs per-attempt verdicts. The separate bank verifier re-executes both full candidate streams from their original recorded observations with no actuator service. It uses the signed actor-validation histories, including early stops. The original validation audit additionally reproduced the blind review and each learned call from the three deployed policy workers.

A first offline comparison failed before live enrollment. Conversion of a transposed inverse Jacobian to row-major cached tensors had changed floating-point accumulation order. The [reference adapter](../training/revision_v22/completion_layout.py) restores the original layout with exactly the same values. The unchanged worker, weights and exact comparator then agreed on all 94 available entries for each new version. Keep the [original failure](../reports/revision-v22-completion-20261215/first-parity-failure.log). Reproducing this test uses the adapter.

## Data and authorization

Retain all [prior dependencies](V2_2_CONTINUATION.md) and the following local artifacts.

| Location | Use |
|---|---|
| `reports/revision-v22-completion-20261215/` | Published authorities, training checks, anonymous RGB decisions, full assignment list, verdicts, preview checks and video |
| `reports/revision-v22-release-20261215/completion-validation-*.json` | Public signed allocation and source closure |
| `outputs/revision-v22-20261215/completion-fit/` | Learned finish buffers, feedback P1 weights, start and completion receipts, manifests |
| `outputs/revision-v22-20261215/completion-validation/<slot>/` | Native images, crops, optical measurements, motion, command and actuator logs and immutable seals |
| `outputs/revision-v22-20261215/signed-sources/completion-validation/` | Enrollment sequence used by the status command |
| `outputs/revision-v22-20261215/completion/logs/` | Worker logs, tests and comparison checks |

Preserve the preassigned roster even when a slot exits before PLACE. The completion study uses no external grades, no selection or verification streams for revision and no confirmation cohort. Avoid rerunning training, enrollment, collection or publication to replace missing artifacts. Private allocation keys stay outside the actors and any public package.
