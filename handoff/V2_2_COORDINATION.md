# ReviseWAM 2.2 · Verifying release feedback practice

[Experiment and decision](../reports/revision-v22-coordination-20261215/README.md) · [Prior evidence guide](V2_2_BUILD.md) · [Official architecture](../REVISEWAM_2_2_ARCHITECTURE_DESIGN.md)

## Current release state

The optical development parent remains unchanged. The paired correction did not meet the decision-time or prompt-stop requirements. All eight ensembles are held-parent research outputs. No single checkpoint is authorized for a live action, qualification, archive relabeling or downstream planning. This study contributes no new physical success rate. Keep M3–M5 and the original qualification closed.

## Read-only checks

From the repository root with the lab environment, run these commands.

```bash
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py="$HOME/miniconda3/envs/lab/bin/python"
"$py" -B handoff/check_v22_build.py
"$py" -B handoff/check_v22_coordination.py
"$py" -B handoff/check_v22_coordination.py --full
"$py" -B -m training.revision_v22.run tests
```

The default checker verifies published files, signed allocations, source closure, group membership, timing, derived counts, correction coverage, checkpoint roster, film chapters and decision. The full check additionally requires CUDA and the raw archive. It recomputes the training targets, verifies every recorded readback, rebuilds the optical training features, loads all 24 locked models without optimization, and reproduces the predictions, measured trajectories and channel substitutions. The separate shuffled worker replay ran at collection close. It verified each learned command on the isolated input stream. No checker invokes Isaac Sim or allocates a new trial. The earlier guide covers rechecking the historical studies in full.

The `--status` option only checks signed collection progress. On an archived installation it additionally needs the per-start signed source journal. A status count alone does not authorize a fit.

## Files for restoration

Retain all previous signed histories and weights in [the earlier guide](V2_2_BUILD.md), plus the following.

| Location | Required content |
|---|---|
| [Coordination report](../reports/revision-v22-coordination-20261215/README.md) | Original assignment and study locks, measured results, episode index, movement plot, video and published hashes |
| [Release ledger](../reports/revision-v22-release-20261215/) | The `coordination-practice` allocation and source chain, original public key and signed previous cycles |
| `outputs/revision-v22-20261215/coordination-practice/` | All 64 start directories with claims, camera crops, optics, unmodified learner proposals, applied targets, measured trajectories, readbacks and seals |
| `outputs/revision-v22-20261215/coordination-fit/` | Four group folders × two arms × three members, including every `started.json`, `place.pt` and `done.json` |
| `outputs/revision-v22-20261215/signed-sources/coordination-practice/` | Per-source journal for the optional progress check |
| `outputs/revision-v22-20261215/coordination/logs/` | Original launcher logs and the first normalization error for diagnosis. These logs are unnecessary for the read-only score reproduction. |

Keep all signing keys outside the release. Preserve the pinned optical parent, DINOv2 backbone and CUDA inference environment. The hash of the original CPU arithmetic failure survives in the [arithmetic receipt](../reports/revision-v22-coordination-20261215/native-parity.json). Use the [actor-device reader](../training/revision_v22/coord_native.py) for numerical verification. It checks that the only source change is normalization of the two finger channels. The failed preflight and original fitter remain archived.

## Evidence boundaries

- [Bounded allocation](../training/revision_v22/parent_space.py) uses setup metadata for the host schedule only. Any future series must supply the entire new-series history to both the group sampler and the signed registry. Refuse incomplete or ambiguous enrollment. The old unbounded sampler cannot supply another full treatment panel inside its former exclusion rule.
- [Training collection](../training/revision_v22/coord_practice.py) deliberately changes finger targets for practice. Each response packet carries the actual prior command. The policy has no exercise identifier. No applied delay or post-event outcome becomes a teaching signal.
- [Corrective supervision](../training/revision_v22/coord_queries.py) depends on measured prefixes. [Optimization](../training/revision_v22/coord_learn.py) uses only eligible demonstrations and learner states. [Fold scoring](../training/revision_v22/coord_metrics.py) preserves the first-stop rule, with all siblings held together.
- [Finger interventions](../training/revision_v22/coord_sensitivity.py) are retrospective sensitivity checks. They do not create training examples. They preserve each factual recipient history through its opportunity and advance each frozen GRU again under a specified substitution.
- [Evidence table](../reports/revision-v22-coordination-20261215/practice-attempts.csv) uses zero-based PLACE ticks. Empty cells indicate absent or inapplicable observations. Offline choices come from held-out heads applied to recorded prefixes. The actor that generated the trajectories had different weights.
