# Reproducing I-10

This is a separately registered development diagnostic with frozen policies. The physical interventions were assigned in advance. The model did not choose them. The reviewer and handoff lack the independent [family certificates](../revision-v226-20261216/readiness.json) required by [§3 of the plan](../../REVISEWAM_2_2_6_IMPLEMENTATION_PLAN.md#experiments). The numerical analysis has no path to award qualification, select a repair, open D1 or D2, or admit a confirmation run.

## How the comparison was made

1. The [allocation](v226-contrast-allocation.json) extends the [I-09 ledger](../revision-v226-redesign-20261216/lineage.json). The two new reset parents are disjoint from 29 preceding rosters. The [schedule](assignments.json) crosses each setup with IO and OI, free and supported pickup, seven actions, and two repetitions. Each block of 28 was randomized. The second parent reverses rack order. Every attempt starts with new camera observations. Neither pickup uses a stop. The original racks have no Candidate B obstruction.
2. The acquisition host supplies the public grasp argument to the original isolated BC05 GRASP and CARRY and P1 PLACE stack. The learner receives no parent, rack or preparation identity. The host journals actual actuator writes, maintains the ordinary handoff and guards, and holds the last command for 45 ticks after withdrawal. [Acquisition](../../training/revision_v226_contrast/capture.py) and [motor verification](../../training/revision_v226_contrast/motors.py) operate separately.
3. On withdrawal, the unchanged clean reviewer receives the registered start and settled RGB views. Its raw call is signed before an external snapshot can be recorded. Snapshots reside outside the sensor store. A snapshot contains simulator state for scoring only. The sensor and forecast workers never receive it. The host holds the signing key and clock. The records establish local integrity. No third party attests to them.
4. Analysis is offline. The [readout contract](readout.json) fixes the code, weights, controls, and thresholds. [Predictions](forecasts.json) for all seven commands and [rankings](rankings.json) on each fresh start are sealed before reading arrival grips or reducing sensor outcomes. The test reuses I-09 coefficients with no updates. The frozen release scorer was developed on another rack geometry and has no qualified seating output. A changed ranking alone gives no performance credit.
5. [The sensor analysis](sensor-results.json) uses measured opening and clear withdrawal. The reviewer answer is excluded from the primary sensor outcome. Stopping before completing the task earns no success credit. Missing or unresolved observations never support a reversal. [Independent scoring](external-scores.json) requires the complete signed sensor record, including the fixed KEEP decision. The separate evaluator applies the historical terminal geometry and stability checks to settled runs. Other completed attempts receive no seat credit. Audit data can contradict an interpretation and cannot direct learning, sampling or selection.

## What the numbers mean

- Pre-motion matching uses every pair of the 28 starts within each setup and rack. The maximum allowed differences are 2 mm of measured XY, 2 degrees for the undirected tab axis and 0.0001 for any initial joint. Measured height is intentionally free to vary. The pre-motion comparison uses no success label. A failed match withholds directional credit while preserving assignment counts.
- Within each of eight menus, a repeated win requires two reliable wins, and a repeated loss requires two reliable failures. The other possibilities are split repeats or unresolved evidence. The full analysis checks the 21 unordered pairs in both directions on both racks. Both parents must share the same direction on the same rack. There is also a dependent four-offset view of the same experiment.
- A hand witness requires a gap of at least 1 mm between the two repeat ranges of measured tab height for the same command, in the same direction on both setups. The reference uses camera evidence reserved for analysis. The sensitivity check expands each reading by its local optical uncertainty. Unresolved measurements stay missing.
- The hindsight count is the number of menus with any repeated win. For each fixed rule, maximize observed wins within each bucket and separately maximize possible wins. A possible winning action has no reliable failure. Missing evidence can only increase the rival upper bound. These tables describe the panel. They receive no role in control.
- The binary [grip file](grips.f64) is little-endian float64 with dimensions start × 2 training sets × 7 goals × 4 frozen reader coordinate systems × 3 seeds × 18 arms × 4 coordinates. Use the position and goal order in [the forecast record](forecasts.json). Average seeds first, square errors before averaging reader spaces, then weight test parents equally. A change comparison uses the same setup, rack, goal and repeat index. The two trained conditions were frozen during I-09. The current primary forecast comparison uses the balanced model.
- All trial numbers in the viewer are one-based. Raw record indices are zero-based. Each [video segment](replay-index.json) uses four synchronized recordings from the two pickup conditions and two takes at one exact command. The surrounding scene and wrist views come directly from the stored crops. There is no frame synthesis. Playback is three times simulation speed, with the last image held at completion.

## Verification

Run the portable command at the repository root with Python 3.11 and the project cryptography dependency. It verifies signatures, historical lineage, exact role membership, intervention coverage, timing barriers, ranking calculations, binary forecast errors, sensor comparisons, external paired counts, motor receipts and the complete video index.

```bash
python -B handoff/check_v226_contrast.py
```

For full numerical re-execution on the original lab host, restore the local sensor archives, isolated actor weights, frozen DINOv2 and earlier model files. The current raw archive is under `outputs/revision-v226-contrast-20261216/`. Neither verification mode starts another simulation or fits any weights.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD"
"$HOME/miniconda3/envs/lab/bin/python" -B handoff/check_v226_contrast.py --full
```

The [implementation](../../training/revision_v226_contrast/) is isolated from sealed predecessors. Keep all I-10 parents retired in any future allocation, including interrupted or aborted attempts.
