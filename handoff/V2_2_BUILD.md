# ReviseWAM 2.2 build and evidence boundaries

[Design](../REVISEWAM_2_2_ARCHITECTURE_DESIGN.md) · [Original wiring](V2_2.md) · [Motor qualification](V2_2_RELEASE.md) · [Stability archive](V2_2_STABILITY.md) · [Observer checks](../reports/revision-v22-observer-20261215/README.md) · [Latest cohort](../reports/revision-v22-coverage-20261215/README.md)

## What can be verified now

Use the lab environment from the repository root. All checks below are read-only with respect to models and experiments. Unit tests create isolated synthetic files in temporary directories.

```bash
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py="$HOME/miniconda3/envs/lab/bin/python"
"$py" -B handoff/check_v22_build.py --status
"$py" -B handoff/check_v22_build.py
"$py" -B handoff/check_v22_build.py --full
"$py" -B -m training.revision_v22.termination_inventory verify
"$py" -B -m training.revision_v22.run tests
```

The status command reports signed collection counts. It reads the support summary only after the full cohort is closed and replayed. The aggregate command requires all relevant receipts. It checks the assessed scope of the one-shot wiring test, the M2 sensor verdict and the intervening practice evidence. It displays the independent physical counts for reporting. No command in this guide launches a simulator, reserves a new start, changes active weights, treats a model recommendation as proof or opens confirmation.

The full command requires CUDA, the lab environment, local model weights and all artifacts in the linked guides. Restore these directories under `outputs/revision-v22-20261215/`.

| Directory | What the checker uses |
|---|---|
| `learner-coverage/` | All 112 signed training records, instructor requests, observed states, learner proposals and exact readbacks |
| `temporal-margin/`, `temporal-jaw/`, `jaw-risk/` | Held-group motion predictors, the failed initial decoder and the final comparison, including controls |
| `temporal-refit/` | Three motion estimators, the 15 decoder weights, calibrated command reference and bundled hashes |
| `temporal-validation/` | All 84 fresh development starts, unsigned sensor arrays bound to signed seals, native images, motor logs and readbacks |

Keep each `started.json`, sensor file, proposal binary and seal intact. Preserve the signed allocation and source files in the release report, including those for the new cohorts. Public keys suffice for verification. Never ship signing keys. A claimed, interrupted start remains charged. The full check recomputes training predictions from saved weights, issued targets versus readbacks, event reduction and pair diagnostics. It verifies the original isolated network replays by their receipts. It does not refit weights or invoke the live worker.

## The temporal PLACE candidate

[Temporal policy](../training/revision_v22/temporal_policy.py) · [Private action previews](../training/revision_v22/temporal_bank.py) · [Comparison and dispatch](../training/revision_v22/temporal_control.py) · [Rollout](../training/revision_v22/temporal_bridge.py) · [Synthetic tests](../training/revision_v22/tests/test_temporal_bridge.py)

The original five-sample packet is sufficient at a new PLACE entry, where the motion estimator repeats the first available reading. During the invocation, each model branch maintains eight transformed observations. A local prediction advances its own buffer. Reusing a stale buffer after a transition is rejected. Across an imagined gap, the candidate bridge predicts up to four earlier sets of joint readings in addition to the standard five. Nine successive positions yield eight displacements. A short gap preserves its measured prefix. Each recurrent member advances through the original six input knots. The extra [training term](../training/revision_v22/temporal_bridge_fit.py) is isolated from the inference worker and covers only additional readings from old-B fit sources.

The command replay covers the actual recorded policy calls. A separate cold-entry check exercises a single offered PLACE through the optical preview and dispatch interface. Its endpoint model is untrained and receives no performance or choice credit. The longer-range bridge has synthetic tests only. It needs a qualified matching motor, an authorized fit, a measured multi-step comparison and a separate routing assessment before use in a task claim. A change of motor invalidates dependent forecasts and support.

The reviewed [event inventory](../reports/revision-v22-coverage-20261215/termination-inventory.json) has a separate read-only reconstruction command above. It requires the original signed teacher, settling and learner practice stores. The film and decoder comparison were produced after the blind lock. The four-pair film selection was fixed before review. The second film covers every discordant pair in the development panel.

## The future RQ3 interface

The following code is software infrastructure for the later experiment. It runs only in tests at this point. The physical revision backend, real censoring assumptions, qualified policy bundle, services with separate signing authorities, shift trials and scientific audit remain outstanding. Existing historical comparisons and frozen outputs keep their original semantics.

| Boundary | Implemented behavior |
|---|---|
| [Prediction issue and receipt](../training/revision_v22/monitor_lock.py) | Bind one forecast to the active model, signed monitor schedule, input packet and fresh random challenge. Commit to disk before accepting later independently signed evidence. Reject replay, earlier timestamps, altered channels, incomplete parents and unpinned journal heads. An interrupted issue remains charged. |
| [Alarm and competing repairs](../training/revision_v22/alarm_round.py) | Replay the locked monitor, record the ranked discrepancies before comparison and accept a crossing once. Include consumed monitor interactions in the budget. Exclude monitoring parents and slots from repair selection and verification. The detector cannot pick a repair. |
| [Sensor scoring for SELECT and VERIFY](../training/revision_v22/sensor_panel.py) | Refuse a caller-supplied success bit. Validate the signed allocation, independent unassisted-command witness, applied target bytes, measured trajectory and actual camera packet. Reduce whole-task sensor events using the frozen reviewer. Unknowns remain unknown, even when external grades later become available. |
| [Comparison](../training/revision_v22/forks.py) | Use the original simultaneous admission rules and one independent verification panel. A valid signed SELECT result alone cannot activate a challenger. Missing or corrupted verification evidence restores the parent and preserves all charges. |

For future autonomous use, the designated class is `AlarmRound`. The earlier `Competition` and synthetic test fixtures accept constructed scores for testing statistics. They cannot supply a physical evidence claim. A trusted host must own the allocation, monitoring, independent command-replay and adjudication boundaries. Keep the keys inaccessible to model and optimizer workers. Pin the causal journal head externally after each durable change. No forecast may incorporate a consequence it is supposed to predict. Forecasts with different observation times need separate prediction records. The present single-origin adapter cannot fuse such records into one earlier forecast.

A signature authenticates who attested to a payload. It cannot establish that an untrusted producer actually checked every actuator write. A physical implementation must independently reproduce decisions and commands from ordered allowed sensors and sign only after that verification. The scoring adapter checks those signed records and readbacks. Its command witness cannot be replaced by an API that trusts a caller's claim of skill ownership. The actual training instructor and the refusal intervention have distinct identities and cannot issue a valid unassisted witness.

## Scope of the software tests

The [forecast tests](../training/revision_v22/tests/test_monitor_lock.py) exercise restart, delayed and edited replies, source reuse, missingness, incomplete blocks and alarms. The [panel tests](../training/revision_v22/tests/test_sensor_panel.py) use synthetic data and ephemeral identities to exercise raw-score denial, wrong models, mismatched images, withdrawal failure, command readback substitution, independent verification, budget exhaustion, repeat alarms and sticky rollback after corruption. A separate blank RGB call to the real frozen reviewer returned unknown. Passing these checks is software progress only. The robot has not autonomously detected and repaired a physical failure.
