# Reproducing ReviseWAM 2.3 C0

[Design](../../REVISEWAM_2_3_CARRIER_DESIGN.md) · [Immutable protocol](../../plans/revision-v23-carrier.json) · [Interactive trial viewer](inspect.html)

This was one development intervention with frozen learned skills. The host assigned the grasp. Neither the unqualified RGB reviewer nor the offline forecast decided what to do.

## Chain of evidence

1. The [allocation](v23-carrier-allocation.json) continues the [I-10 ledger](../revision-v226-contrast-20261216/lineage.json). The [schedule](assignments.json) binds the scene, policy stack, all seven offset-height pairs, two repeats, three feeds and two station positions on each of two fresh setups. The [readout](readout.json) binds the analysis sources and previous model files. The allocation came before any trial. The analysis code was sealed during acquisition before examining outcomes.
2. [Acquisition](../../training/revision_v23/capture.py) journals actual policy calls, command targets and independent actuator readbacks. The unchanged RGB reviewer receives the initial and settled camera views on withdrawal. Its [blind receipt](blind/) precedes the external snapshot. A [completion receipt](receipts/) identifies the attempt, payload, reviewer and snapshot digests. A stopped attempt earns no seating credit.
3. [Source receipts](v23-carrier-sources.json) and the [closed ledger](lineage.json) retain all assignments. [Starts](starts.json), [forecasts](forecasts.json) and [rankings](rankings.json) are offline locks in that order. Only the reset cameras, allowed proprioception, hypothetical argument and frozen transformations are available for prediction. The placement path sees the permitted fixture observation. Acquisition and inference have separate interfaces.
4. The [grip packet](grips.f64) contains little-endian float64 in the order usable start × 2 training sets × 7 arguments × 4 reader spaces × 3 seeds × 18 arms × 4 coordinates. Match by the position in the forecast record. Average the seeds before squaring residuals. Compare predictions only in their own reader spaces. Average by setup. Each paired difference uses the same setup, station, goal and take.
5. [Observations](observations.json) bind the executed goal and hand evidence to the ranking lock. [Actor verification](motors.json) checks goal bytes, measured transitions, proposed actions, bounds, applied writes, settlement holds and reviewer calls. The [sensor result](sensor-results.json) precedes [independent scoring](external-scores.json). Simulator snapshots are segregated and never read by the policies, predictors or learner. Only the scoring process can supply the independent seat assessment. Nothing in C0 is reusable as a fit or selection example.
6. The [movie](paired-replay.mp4) contains 28 [chapters](replay-index.json). Each shows open, 16 mm and 4 mm across columns, repeats down the rows. The command and start are held fixed within a chapter. Camera data are the recorded policy crops, with the final available frame held when a trial ends. Playback is 3× simulation speed. Trial numbers in the viewer count from 1. JSON indices count from 0.

## Verification

From the repository root, verify the [manifest](manifest.json), signatures, allocation, historical chain, forecast packets, chronology, paired decisions and video index with Python 3.11 and the project cryptography dependency.

```bash
python -B handoff/check_v23.py
```

Full replay additionally requires the earlier isolated actor and reviewer artifacts, frozen model files and the lab's raw archive under `~/.local/share/revisewam/v23-carrier-20261216/`. Its `slots/` and `scoring-only/` trees remain separate. Start-feature caches are local to `outputs/revision-v23-20261216/prefix/`. The portable verifier cannot infer raw camera content or physical state from hashes. The full verifier reconstructs numerical evidence on the original host. Neither mode starts the simulator, issues a new assignment or trains anything.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD"
"$HOME/miniconda3/envs/lab/bin/python" -B handoff/check_v23.py --full
```

Carry forward both retired setups and the current ledger head before any future assignment. Keep the old and new tasks in separate evidence families. The [power calculation](planning.json) is prospective and has zero allocation authority.

The viewer also includes [unaltered full-resolution reference photographs](camera-index.json) at the first center-grasp take in all 12 menus, regardless of success. The verifier checks each original PNG against its source seal. An unreached stage has no replacement frame.

## Post hoc diagnosis

[Wrist audit](../../training/revision_v23/handoff_audit.py), [projected alignment](../../training/revision_v23/optics.py) and [tilt sensitivity](../../training/revision_v23/pitch_check.py) are separate analysis-only tools. The last two reuse the existing optical audit fit, which uses an extra camera unavailable to deployed models. They cannot modify an arrival decision. The numeric replay checks these signed descriptions separately. The projection calculation uses a nominal, unbeveled 90 × 24 × 12 mm box and fixed yaw and center. It changes pitch only and applies the same image-span equation to the projected bounding rectangle.

The [focused tests](../../training/revision_v23/tests/) cover counterexamples, eligibility exclusions, endpoint preservation, geometric checks and the planning arithmetic. The [test receipt](checks.json) records the larger regression suite and viewer exercise.
