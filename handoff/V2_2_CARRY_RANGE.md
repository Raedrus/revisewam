# ReviseWAM 2.2 · Joint CARRY response

[Report](../reports/revision-v22-carry-range-20261215/README.md) · [Assignments](../reports/revision-v22-carry-range-20261215/assignments.json) · [Practice](../plans/revision-v22-carry-range.json) · [Fit](../plans/revision-v22-carry-range-fit.json) · [Offline choices](../plans/revision-v22-carry-choice.json)

## Verify without motion

Run from the repository root with the lab Python environment and single-threaded numerical libraries. The portable command checks the source manifests, signed motor history, all 96 assignments and record identities, guard bounds, response and fit decisions, locked prediction scores, CSV, movie and final artifact hashes. It skips ignored local outputs. The full command needs the original local sensor archives and weights. It also checks every issued and applied target, repeats the guard, reproduces the fit and decodes the movie. The optional replay requires the CUDA policy environment. It regenerates all lift forecasts and all decoder calls from the original observations. These commands cannot enroll a start, move an actuator or open confirmation.

```bash
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B handoff/check_v22_carry_range.py
python -B handoff/check_v22_carry_range.py --full
python -B handoff/check_v22_carry_range.py --replay
python -B -m training.revision_v22.carry_choice verify
python -B -m training.revision_v22.run tests
```

The choice checker separately reproduces six grouped fits, proposals and first actions on the exact same recorded beliefs. That analysis was registered after the assigned practice results. It carries no new execution credit.

## Evidence and restoration

The signed allocation and source chain live in `reports/revision-v22-release-20261215/carry-range-practice-{allocation,sources}.json`. The 16 motor cohorts contain 1,224 signed starts in total. The final head authenticates the roster and sensor archive hashes. The allocator's private key is unnecessary for verification and must stay outside the learner.

The new ignored archives under `outputs/revision-v22-20261215/` are `carry-range-practice/` for all camera, encoder, call and actuator data, `signed-sources/carry-range-practice/` for incremental receipts and `carry-range/response.json` for the candidate. The original arrival actor, calibration, prior intervention records and local DINOv2 runtime must also be restored for full verification. Use the hashes in the authority manifests and the predecessor [completion guide](V2_2_COMPLETION.md). The roster is spent. Restoring it means recovering original bytes, never collecting replacements.

## Information boundary

The motor worker receives sensor history, previous target, RGB crops, the public task and the registered motor goal. The practice host selects the intervention before looking at outcomes. The pitch and horizontal command affect the learned CARRY decoder. The stored operator assignment, setup metadata, grading camera, actor acknowledgments and held-out evaluations are excluded as learned features. The independent optical handoff worker receives only wrist and workspace RGB and five measured joint vectors. No simulator poses, contacts, state labels, inspector results or seat grades were requested.

The chronological locks are distinct. The experimental design, draw, motor source code, weights and selection of movie clips precede all starts. Readout code, the supplementary old-model forecast comparison and the conditional fit specification were frozen during collection before the population was opened. The complete sensor roster closed before the lift forecasts were locked and the arrival readout ran. The supplemental choice analysis is retrospective. No file here gives permission to change the deployed CARRY support, to qualify a model or to open later phases.
