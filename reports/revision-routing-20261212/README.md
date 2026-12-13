# Can the robot choose what to revise?

[Six recorded releases](inspect.html) · [Master §21.14](../../REVISEWAM_ARCHITECTURE_MASTER.md#s21-14) · [Goal](../../plans/revision-routing.md) · [Separate clearance protocol](../../plans/revision-routing-transfer.md)

**Decision on 12 December 2026 — keep v3.** A decision rule recognized two injected problems and kept the working system. It abstained on the historical model. For the actual clearance problem it needed a useful alternative supplied by a person. The physical qualification failed. No replacement passed the discovery or deployment criteria.

## Where first-choice improvement runs out

All three grasps were executed in Isaac Sim at each start. Models chose before motion and share those outcomes. Only two of the six new left starts had any successful command. The original chose one of the two winners. A fixed correction using the existing workspace view chose both. Each of the other four starts had two withheld releases and one unsuccessful release. Even a perfect ranking could get only two of six.

| Reset pair | 142 mm base, correction chose +32 | 104 mm base, correction chose +12 | Required reversal |
|---|---|---|---|
| 1 | Released, failed | Released, failed | No |
| 2 | Released, failed | Released, failed | No |
| 3 | Sole winner | Sole winner | Yes |

[All 18 branches and terminal checks](terminal.csv) · [First choices](transfer-choices.csv) · [Gate and scores](transfer.json)

The four failed releases ended with the part stationary, correctly oriented and clear of the gripper. Its footprint exceeded the positive x edge of the seat by 0.82–2.51 mm. The highest bottom corner was 6.05–6.44 mm above the floor. Both footprint and flush checks failed. These are measurements after settling, unavailable to the predictor. They do not identify what caused the offset. The six corrected choices were the only six releases. Release alone would have misclassified four.

We sampled three deliberately local reset pairs around the one earlier [opposite-winner example](../revision-alignment-20261212/README.md). The protocol required at least two qualifying pairs including the final pair. Only one qualified. The earlier failed panels stand. No winner search, reset substitution, wider sweep, policy update or confirmation run followed.

### Which repair helped?

On [33 archived left starts](edge-archive.csv), 21 had no winning command. In each seed, the incumbent, scorer-only correction, nearest-neighbor grip forecast, structured student and auxiliary direct student scored 8/33. The hand replacement scored 8, 8 and 4. Substituting the measured arrival recovered all 12 available wins in hindsight. The initial [recommendation](../../outputs/revision-routing-20261212-v1/left.json) was unresolved because none of the available pre-contact alternatives improved consistently.

The [separate fixed comparison](../../training/revision_routing/fresh.py) estimates the visible gap from the calibrated workspace crop, capped at 28 mm. It subtracts the missing travel from each offered command and looks up the incumbent seating logit at the closest offered command for that scene. It retains the transport probability of the original action. This uses an authored assumption about contact, depends on the camera and color palette, and does not retrain the grip predictor. A direct rule instead chooses the nearest command to +12 mm plus missing travel.

| Panel | Original | Corrected ranking | Direct gap rule | Available |
|---|---:|---:|---:|---:|
| Archived left | 8/33 | 12/33 | 12/33 | 12/33 |
| Archived right | 24/24 | 24/24 | 12/24 | 24/24 |
| Fresh local left | 1/6 | 2/6 | 2/6 | 2/6 |
| Fresh right | 12/12 | 12/12 | 6/12 | 12/12 |

The counts agreed across seeds. On the fresh left, the original learned alternatives each achieved at most one. Substituting measured grips gave two. In a [post hoc sensitivity check](sensitivity.json), substituting the authored correction for the forecast alternative on archived starts changed the recommendation to forecast repair on the left and retained the incumbent on the right. This check used no fresh results as input. Only the correction and its fresh choices were locked prospectively. The selector did not generate it.

## Test of revision choice

[Locked archive recommendations](../../outputs/revision-routing-20261212-v1/recommendations.json) · [Fresh scores](fresh.json) · [Per-start decisions](fresh-choices.csv) · [Comparisons](comparison.json)

The [rule](../../training/revision_routing/route.py) saw arm scores grouped by reset and seed, without the condition name. It required gains on two or more blocks and two or more seeds, without aggregate harm for any seed. A forecast repair required improvement when the measured grip replaced the forecast. A hand replacement had to beat both simpler repairs and its own measurement removal. A tie favors the simpler qualifying intervention. Abstention keeps the starting model. This is a development recommendation, separate from the [deployment gate](../revision-discovery-20261212/README.md).

Six archived right reset blocks with 24 starts supplied decisions. Three fresh blocks each combined two guide arrangements with two finishes. The winning grasp changed with the guides and stayed the same across finishes in every pair. All conditions reuse the same 12 fresh starts, 36 executions and three training seeds.

| Condition | Locked choice | Keep, out of 12 | Selected, out of 12 by seed | Interpretation |
|---|---|---:|---|---|
| A · Intact v3 | Keep | 12 | 12 / 12 / 12 | Correct retention |
| B · Historical model | Unresolved | 6 | 6 / 6 / 6 | Scorer repair reached 6 / 6 / 12. Only one seed improved. |
| C · Swap two forecast codes | Forecast repair | 0 | 12 / 12 / 12 | Injected forecast failure recovered |
| D · Erase grip code | Hand replacement | 6 | 6 / 12 / 10 | Artificial information loss. Removing the scalar gave 6 / 6 / 6. |

In B the replacement lost to the scorer-only model in archive seed 2. B cannot be treated as a verified scorer-only problem across seeds. In D one fresh seed tied the damaged model. The [six previous candidates](../revision-discovery-20261212/screen.json) still supply no qualifying evidence for a new measurement in intact v3.

| Strategy across all four cases | Hits out of 48 case-start comparisons, seeds 0 / 1 / 2 |
|---|---|
| Use selected intervention | 36 / 42 / 40 |
| Keep the starting model | 24 / 24 / 24 |
| Repair scorer only | 24 / 24 / 30 |
| Replace forecast only | 36 / 36 / 36 |
| Refit hand pathway | 24 / 48 / 40 |
| Direct student | 24 / 24 / 24 |
| Direct with auxiliary supervision | 24 / 48 / 48 |
| Intact structured student or restore v3 | 48 / 48 / 48 |

These totals describe four reuses of the same outcomes. The intact controls bypass the injected faults. The choice rule has no demonstrated advantage over the strongest controls. Always refitting here is a limited proxy with frozen perception features and routines. It is not end-to-end retraining.

## Evidence and next step

The [isolated hand model](../../training/revision_routing/fit.py) learned one scalar from wrist images and fingers using 224 TRAIN placements, 300 updates per seed and a frozen fixture encoding. Its forecast averaged labels of the three closest TRAIN pickups by start workspace and wrist thumbnails within the same command and goal, from 144 records. The [old-code alternative](../../training/revision_routing/predict.py) used the same neighbors. Historical scorer repair preserves the original grip reader and forecaster. All fits exclude development outcomes. The baseline reader, placement scorer, forecaster and GRASP, CARRY and PLACE routines were frozen. No reserved cohort was opened.

[Right closure](../../outputs/revision-routing-fresh-20261212-v1/closed.json) · [Left closure](../../outputs/revision-routing-transfer-20261212-v1/closed.json) · [54 executions](executions.csv) · [Parent edition](parent-v1.7.sha256)

All 54 unique attempts arrived. Every choice replayed before execution. Controller replay reproduced 9,883 PLACE commands with zero maximum absolute error. Terminal grades were reconstructed from each recorded settled state. One right simulator stalled before scene initialization completed. Its [startup record](../../outputs/revision-routing-fresh-20261212-v1/logs/startup-05.txt) and logs were preserved. That scene restarted with the same precommitted inputs before any command attempt. No branch was rerun. The combined regression suite passed 143 tests.

### Can the model warn when every offered grasp fails?

A [post hoc feasibility check](feasibility.csv) used the maximum frozen transport-weighted seat score from [Innovation 3, §9.1](../../REVISEWAM_ARCHITECTURE_MASTER.md#s9-1). For the four all-failed left starts it ranged from 0.86945 to 0.88024 across seeds. For the two starts with a winner it ranged from 0.86951 to 0.88018. Within each seed there were eight comparisons of a solvable start against an all-failed one. The maximum was higher on the solvable start in only 2, 3 and 4 comparisons respectively. These comparisons reuse starts. There is no reliable separation here, and we did not choose a threshold.

**Next decision.** Keep the same actions, routines and seating criterion. Prioritize the §9.1 check of whether the pattern across all three pre-pickup predictions can flag an all-failed start better than the maximum score. Use separate grouped data for fitting and calibration, preserve every forced choice, and keep the right rack as a retention control. Count the potential benefit of forecast repair only on starts with a successful alternative. Resume clearance training only after repeated solvable differences qualify.

### Recheck without motion

Run from the workspace root with the lab environment and archived outputs. The reporting scripts compare existing tables to regenerated bytes. The sums include the master editions at the time of this study.

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
ROUTING_COHORT=fresh python -m training.revision_routing.fresh audit
ROUTING_COHORT=transfer python -m training.revision_routing.fresh audit
python -m tools.routing_audit archive
python -m tools.routing_audit
python -m tools.routing_review
python -m tools.routing_sensitivity
python -m tools.routing_feasibility
python -m pytest -q -p no:cacheprovider training/revision_{routing,discovery,alignment,arrival,clearance,qualification,stage2,study}/tests training/fixture_seat_evaluation/test_terminal.py
sha256sum --quiet -c reports/revision-routing-20261212/SHA256SUMS
~~~
