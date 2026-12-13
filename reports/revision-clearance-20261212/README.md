# Can a different grasp rescue a short slide?

[Watch both reserved repeats](clearance-repeats.mp4) · [Master §21.9](../../REVISEWAM_ARCHITECTURE_MASTER.md#s21-9) · [Earlier evidence](../revision-qualification-20261212/README.md)

**Decision on 12 December 2026** — Keep the clearance hypothesis, pause the fit. The longer bases reduced travel and changed the grip. No tested grasp seated on those six starts. The existing forecaster already chose the only winning command on the three solvable starts. This leaves no first-choice gain available to demonstrate on these development samples.

## Two separate tests

Each pair used one reset on a left B far-lip fixture with two different base lengths. Both the visible base and its collider changed. The center, seat, lip, guides, fasteners and motor routines stayed fixed. All three commands (−12, +12, +32 mm) ran in randomized order for each start. Only a pair in which all six arrived and **only +32 won tight and only +12 won open** could qualify. Each study required two of three such pairs including the third. Empty winning sets counted as failures.

| Study | Longer base | Open comparator | Qualifying pairs | Seated branches |
|---|---|---|---|---|
| [Initial design](../../plans/revision-clearance-design.md) | 154 mm · no winner on 3/3 | 104 mm · sole winner +12 on 3/3 | 0/3 | 3/18 |
| [Restricted replication](../../plans/revision-clearance-replication.md) | 142 mm · no winner on 3/3 | 104 mm · no winner on 3/3 | 0/3 | 0/18 |

The second protocol was written after the first closed. It sampled fresh resets close to two **earlier** +32 wins from the coverage study. Its restricted range makes this a conditional replication. Its open side also failed, despite a full slide. Neither set went into training or confirmation. These six pairs cannot establish a population success rate.

## What the measurements tell us

- **Pickup.** Tab travel along the stroke was 5.33–5.82 mm on the 154 mm base, 8.43–8.74 mm on the 142 mm base and 27.12–27.14 mm on the 104 mm base. The paired change in the estimated nest center was at most 0.185 mm. All 36 branches lifted and arrived.
- **Vision.** A [fixed color and projection rule](../../training/revision_clearance/vision.py) measures the edge gap in the 128 × 128 start crop. Clipping the gap to a 28 mm stroke gave a descriptive mean absolute slide error of 0.74 mm and 0.22 mm in the two studies. Each start contributes the same estimate for three commands. This checks visibility under the recorded palette. It does not validate a learned grip code or submillimeter calibration. For example, the historical 0.8 mm stop appears several millimeters away in this crop.
- **Grip forecast.** For v3, the Euclidean error between forecast and observed four-value grip codes for +12 ranged from 2.32 to 2.61 on longer bases and 0.06 to 0.26 on short bases. Each of three seeds chose +12 on all starts. The structured and auxiliary direct students did the same. The direct student chose −12 throughout. Branches are shared across seeds and policies.
- **Later observations.** Substituting the observed grip changed all longer-base choices to +32. Its seat-only score was 0.988–0.989, yet all six +32 releases failed footprint and flushness. The substitution used post-pickup readings for diagnosis only. The three open +12 releases in the replication failed the same checks. Neither substitution nor a perfect ranking over these commands could improve on v3 here.
- **Descent.** In the [two reserved repeats](repeat-timing.csv), the longer-base +32 tabs reached PLACE at −1.26° and −0.81° pitch. At the last tick before opening they had tilted to −3.82° and −3.79°. They finished at −3.84° and −3.85°. Both had about 6 mm of bottom height spread against a 1.5 mm limit. The successful open +12 comparison was nearly level. These intermediate poses come from verified replays. The original terminal grades came from PhysX 45 ticks after withdrawal.

### Next decision

Keep the current reader R, base, placement scorer V/Q and GRASP, CARRY and PLACE routines fixed. The [full long-base comparison](terminal-pos32.csv) records the signed tool error along workspace x at the opening decision. It was +1.40 and +1.49 mm for the earlier successes and +1.60 to +2.24 mm for the six new +32 releases. This small, post-hoc difference does not establish a cutoff or a contact cause. In a [comparison aligned to the start of PLACE](descent-comparison.csv), both earlier successes arrived with less tilt than the two longer-base repeats. The largest divergence appeared between descent ticks 70 and 80. At tick 80 the two successes had leveled to within 0.04° of horizontal while the failures were pitched down by about 3.8°. This is a post-hoc four-trial comparison. The two historical replays match the stored joints and final poses. Those earlier trials lacked a per-tick pickup pose log.

The next diagnostic is to test whether the recorded arrival wrist image and joints distinguish these pre-descent alignment differences, and whether the fixed reader preserves them. Keep simulated poses on the audit side. This check can use existing recordings. No seed or length sweep. Only a separately qualified, independently evaluated contrast can test whether archive-only forecasting improves selection.

## Video and provenance

The [53-second replay](clearance-repeats.mp4) begins with the initial design. The restricted replication starts at 00:26.63. Both show the reserved third pair, with +32 on the longer base and +12 on the open side. **Both command and base differ on screen.** Use the trial tables for same-command comparisons. The upper row shows a forced alternative. The lower row shows v3’s choice. Each sequence plays at one frame per 30 Hz control tick. The shorter branch holds its last frame. The end cards use original settled outcome camera crops.

[Replay code](source/replay.py) reused the original reset and lift images at the controller’s observation points, ran the same simulator and motor code in isolated folders and recorded extra views. [Verification](replay-verification.json) matched the original pickup samples, stored encoders, observation ticks, PLACE sequences and terminal verdicts. The [composer](source/compose.py) checks these matches before encoding. Replays add no experimental trials. Simulator poses were reserved for grading and diagnosis.

| Study | Evidence |
|---|---|
| Initial | [18 trials](revision-clearance-design-20261212-v1-trials.csv) · [Forecasts](revision-clearance-design-20261212-v1-forecasts.csv) · [Closure](../../outputs/revision-clearance-design-20261212-v1/closed.json) |
| Replication | [18 trials](revision-clearance-replication-20261212-v1-trials.csv) · [Forecasts](revision-clearance-replication-20261212-v1-forecasts.csv) · [Closure](../../outputs/revision-clearance-replication-20261212-v1/closed.json) |

Both pre-action decisions were sealed and reproduced in fresh interpreters before motion. Reconstructing 3,033 and 3,022 PLACE commands from measured joints gave zero maximum absolute error. All 109 targeted tests passed. The two closures and the synchronized 97-page master passed their checks. The [relocated v1.3 checksum list](parent-v1.3.sha256) preserves the older report’s links to the archived editions. Full checks require the local output folders, including the replay arrays under `outputs/clearance-repeat-film-20261212/` and `outputs/clearance-film-20261212/alternative/`.

~~~bash
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py="$HOME/miniconda3/envs/lab/bin/python"
r=reports/revision-clearance-20261212
sha256sum --quiet -c "$r/parent-v1.3.sha256"
sha256sum --quiet -c "$r/SHA256SUMS"
"$py" -m pytest -q -p no:cacheprovider training/revision_clearance/tests training/revision_qualification/tests \
  training/revision_stage2/tests training/revision_study/tests training/fixture_seat_evaluation/test_terminal.py
"$py" -m training.revision_clearance.panel audit
"$py" -m training.revision_clearance.replicate audit
"$py" -m tools.clearance_design_audit
"$py" -m tools.clearance_terminal_audit
"$py" -m tools.clearance_repeat_audit
"$py" -m tools.clearance_descent_audit
node docs/build_revisewam_master.cjs --check
~~~
