# Why a stalled sliding grasp looks promising to the scorer

[Master §21.18](../../REVISEWAM_ARCHITECTURE_MASTER.md#s21-18) · [Preparation plan](../../plans/revision-placement.md) · [Fit and decision rules](../../plans/revision-placement-fit.md) · [Paired follow-up](../../plans/revision-placement-transfer.md)

**12 December 2026 · Development only.** We reproduced the grip scoring error on two solvable starts. On each one, seeds 0 and 2 preferred a stalled +12 mm sliding pickup over the only successful pickup when given the measured arrival grips. Those same models ranked every straight preparation correctly. Training separate scoring heads on the straight preparations did not reliably fix the sliding error. Keep v3 and all motor routines unchanged.

## The decisive comparison

We first used the original straight GRASP for placement practice. After finding that the estimated grip depths differed from the earlier sliding study, we ran the original sliding pickup on the same three B development resets. That follow-up was planned after seeing the straight results, before the nine sliding executions. The camera configuration, fixture, reset perturbations, carry goal and starting joints matched. Re-rendering changed mean absolute RGB intensity by less than 0.25 on a 0–255 scale for each starting view and crop. The two pickup procedures and their commands differ. The comparison cannot isolate depth as a cause.

| B reset | Straight −21 / +2 mm | Sliding −12 / +12 / +32 mm | Seeds preferring +12 to −12 from measured hands, raw and weighted |
|---|---|---|---|
| 1 | Seated / stalled | Seated / stalled / stalled | 0, 2 |
| 2 | Seated / stalled | Stalled / stalled / stalled | 0, 1, 2 |
| 3 | Seated / stalled | Seated / stalled / stalled | 0, 2 |

The second start has no winning command. It counts as a miss for every method. The other two meet the [earlier recurrence rule](../../plans/revision-grip.md), including the final reset. Each command ran once per start in Isaac Sim. All models share the outcomes. The three seeds are separate fitted readers, not independent physical repetitions.

### What changed inside the grip reader?

On these resets the straight −21 and +2 preparations had wrist-estimated depth between −7.25 and −6.75 mm. The sliding −12 and +12 arrivals ranged from −10.85 to −9.85 mm. Their longitudinal positions also shifted. On the two solvable starts, sliding +12 delivered approximately +1.20 mm, close to the straight +2 preparations at +2.36 mm. Both stalled, yet the original scorer gave sliding +12 a seat score of 0.984–0.997 across seeds. These outputs are uncalibrated.

An exploratory distance check helps explain how this can happen. Within each seed, a sliding grip’s nearest −12 or +12 sliding example from another reset matched its command in all six cases. Yet for **all three stalled +12 sliding grasps, in every seed**, the nearest of the four straight grips on that same reset was a *successful* −21 or −12 example. On reset 1 in seed 0 the distance was 0.081 to straight −21 and 2.214 to straight +2. The reader distinguishes the sliding grasps, while similarity across pickup procedures can be misleading. This check uses Euclidean distance in four dimensions. The learned scorer also uses the nest. The distances alone cannot show that the code lacks the needed information.

[Paired execution records](matched-executions.csv) · [Scores and decisions](matched-scores.csv) · [Reader distances](matched-neighbors.csv) · [Sealed decisions](../../outputs/revision-placement-slide-20261212-v1/decisions.json) · [DINOv2 decisions](../../outputs/revision-placement-slide-20261212-v1/extra.json) · [Physical audit](../../outputs/revision-placement-slide-20261212-v1/closed.json)

### Inspect reset 3

| Pickup | Arrival wrist RGB | After withdrawal |
|---|---|---|
| Straight −21 | [Wrist](../../outputs/revision-placement-20261212-v1/development/trials/7950c5a250d34a7b5e23/arrival-wrist.png) | [Seated](../../outputs/revision-placement-20261212-v1/development/scoring/7950c5a250d34a7b5e23/settled-outcome.png) |
| Straight +2 | [Wrist](../../outputs/revision-placement-20261212-v1/development/trials/89cc58940c57a8917fbf/arrival-wrist.png) | [Stalled](../../outputs/revision-placement-20261212-v1/development/scoring/89cc58940c57a8917fbf/settled-outcome.png) |
| Sliding −12 | [Wrist](../../outputs/revision-placement-slide-20261212-v1/trials/20b3d9baf61d7068a9c7/arrival-wrist.png) | [Seated](../../outputs/revision-placement-slide-20261212-v1/scoring/20b3d9baf61d7068a9c7/settled-outcome.png) |
| Sliding +12 | [Wrist](../../outputs/revision-placement-slide-20261212-v1/trials/49c2c6986c020b3da607/arrival-wrist.png) | [Stalled](../../outputs/revision-placement-slide-20261212-v1/scoring/49c2c6986c020b3da607/settled-outcome.png) |

## Which predictions actually helped?

| Information available | Model | Seats out of three starts by seed 0 / 1 / 2 |
|---|---|---|
| Before pickup | Deployed v3 | 2 / 2 / 2 |
| Before pickup | Frozen DINOv2 patch predictor | 1 / 2 / 2 |
| Measured arrival hands, hindsight | Frozen v3 scorer | 0 / 2 / 0 |
| Measured arrival hands, hindsight | Separate correction on old code | 0 / 2 / 0 |
| Measured arrival hands, hindsight | Larger correction on old code | 0 / 2 / 0 |
| Measured arrival hands, hindsight | One extra wrist and finger value | 0 / 2 / 1 |
| Measured arrival hands, hindsight | Generic value without spatial weighting | 0 / 2 / 1 |
| Measured arrival hands, hindsight | Constant or removed value | 0 / 2 / 0 |

The pre-pickup rankings were sealed and replayed before motion. We then executed every option. An arrival substitution gives the scorer each option’s measured grip and keeps the original transport weighting. It requires seeing the outcomes of multiple pickups. Better forecasting of the reader alone can therefore expose a scoring error. The incumbent chose −12 throughout and found both available wins. This panel offers no demonstrated improvement in first choice. DINOv2 also missed one available win in seed 0.

On the [earlier 12 sliding starts](sliding.csv), the measured-hand substitution gave 6 / 7 / 6 seats, the small and large corrections 7 / 7 / 6, and both learned hand values 7 / 7 / 7. All retained six right-guide wins. That earlier panel had just one solvable near start. The apparent gain did not repeat consistently on the paired follow-up.

## How the straight-placement comparison worked

Fixture A had a 132 mm body, ±35 mm guides and a +8 mm lip. Fixture B had a 142 mm body, ±38 mm guides and a +12 mm lip. Each block crossed both fixtures with four straight pickup offsets in random order. Each of the 96 attempts arrived. Both negative commands seated every time. Both positive commands stalled without release every time. The new commands are solely for practice. The three-command policy is unchanged.

- **Qualification** used 24 attempts. On B, −21 and +2 landed in the specified offset intervals with −21 the sole winner of the pair in all three blocks. These trials were excluded from fitting and evaluation.
- **Training** used 48 attempts across six disjoint blocks. I reviewed shuffled terminal RGB panels with the command, identity and physical verdict hidden. This was a single assistant review without independent human replication. All 24 seated and 24 missed calls agreed with the later physical audit. No unknowns or exclusions. Only the visual labels supervised the new models.
- **Development** used 24 attempts across three further blocks. Models were frozen before acquisition. All 156 arrival predictions per seed across development, history and the earlier slide were locked and replayed before joining the new physical grades. The grader used the unchanged seating test 45 ticks after withdrawal.

Each seed used 224 original TRAIN examples plus the 48 new examples with equal weight by source pool. The first correction used the four frozen grip values and the 32 fixture features. After freezing it, we compared additional old-code capacity, one learned hand value, a generic hand value, a constant and removal. Each fitted stage ran 160 updates. The two-session holdouts used only 32 new training examples per fold. No estimated geometry, simulator pose or preparation command entered the learned score.

| Method | Held-out blocks, visual Brier | Fresh straight, physical Brier | Historical 96, visual Brier |
|---|---:|---:|---:|
| v3 | 0.0004011 | 0.0003551 | 0.02305 |
| Separate correction | 0.00000084 | 0.00000058 | 0.02300 |
| Larger correction | <0.00000001 | <0.00000001 | 0.02487 |
| Extra hand value | 0.000000011 | 0.000000027 | 0.02587 |
| Generic value | 0.000000012 | 0.000000030 | 0.02576 |
| Constant value | 0.00000317 | 0.00000144 | 0.02481 |
| Removed value | 0.00000084 | 0.00000058 | 0.02300 |

Brier is mean squared probability error, lower is better. Historical results weight each of ten sessions equally. Values average the three seeds. The frozen v3 scorer already chose a seated preparation on all six fresh fixture starts per seed and ordered both pairs correctly. There was no ordering error to repair on straight preparations. The extra feature did not clear the 0.005 improvement rule or beat its generic control consistently. No model qualifies for promotion.

[All 96 attempts](executions.csv) · [Anonymous review](../../outputs/revision-placement-20261212-v1/train/scoring/blind-review/panel-01.png) · [Review receipt](../../outputs/revision-placement-20261212-v1/train/scoring/review-receipt.json) · [Aggregate results](results.json) · [Per-seed metrics](metrics.csv) · [All pair rankings](prepared.csv) · [Earlier sliding coverage](coverage.csv)

## Decision and replay

Keep the current reader, scorer, forecaster, DINOv2 references and routines frozen. The next comparison should use **actual sliding arrivals** from separate training resets on this same rack. First qualify repeatable solvable pairs, then give the old-code correction and extra hand value the same evidence. Hold out complete sliding resets. Require an advantage over the generic control and a benefit to pre-pickup choice before changing the architecture. Depth is a diagnostic here. The model still has to demonstrate which information helps.

The 96 straight and nine sliding executions produced 16,698 PLACE commands. Trace replay had zero maximum absolute command error. The study used development data only. The combined suite passed 179 tests. The PDF remains at v1.8.

[Implementation](../../training/revision_placement/) · [Acquisition lock](../../outputs/revision-placement-20261212-v1/lock.json) · [Fit sources](fit-sources.sha256) · [Frozen models](../../outputs/revision-placement-20261212-v1/fit.json) · [Scores](../../outputs/revision-placement-20261212-v1/score-lock.json) · [Prior edition](parent-v1.11.sha256) · [Checksums](SHA256SUMS)

Run from the project root with the lab Python environment and the restored local evidence.

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 XFORMERS_DISABLED=1
for phase in qualify train development
do
    python -m training.revision_placement.grade "$phase"
done
python -m training.revision_placement.score
python -m training.revision_placement.report
python -m training.revision_placement.transfer audit
python -m training.revision_placement.matched report
python -m training.revision_placement.neighbors
python -m pytest -q -p no:cacheprovider training/revision_{placement,grip,encoders,internals,routing,discovery,alignment,arrival,clearance,qualification,stage2,study}/tests training/fixture_seat_evaluation/test_terminal.py
sha256sum --quiet -c reports/revision-placement-20261212/SHA256SUMS
~~~
