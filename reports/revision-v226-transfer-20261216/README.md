# ReviseWAM 2.2.6 · From a predicted grip to the GRASP decoder

16 December 2026 · [Inspect the wrist images and all 42 starts](inspect.html) · [Prior scorer study](../revision-v226-release-20261216/README.md) · [Registration](../../plans/revision-v226-transfer.json) · [Code](../../training/revision_v226_transfer/) · [Master gates](../../REVISEWAM_2_2_6_IMPLEMENTATION_PLAN.md)

**The learned grip–rack interaction transferred to three other practice groups. The four-group grip representation discarded the distinction in every contrasting repeat.** On the matched command and rack, all four model folds assigned each clear and failed pair to the same grip group. The continuous hand-only control ordered all four correctly. The bilinear model ordered one correctly under a shared rack image. The four pairs reuse six runs. This is a development diagnosis with very little independent evidence.

The working reset path now runs from native sensor inputs through predicted candidate consequences, the seven scores, the selected physical goal and the isolated learned GRASP decoder. All 42 decisions reproduced. Seven matched the original assigned argument, permitting exact verification of **1,762 historical GRASP targets**. The original experiment assigned commands. The new selector ran offline with a mock actuator and had no control over those executions.

## Study boundary

This is I-06, a release-only diagnostic on existing signed practice roles. The labels are opening and clear withdrawal conditional on opening. The 42 factual branches had 30 withheld openings and 12 clear withdrawals. No withdrawal failure occurred after opening in this group. There is no seating label, new task rollout, policy change, repair selection, or promotion. M2 qualification, M3 behavioral evidence, RQ1, RQ3 and Phase E remain open.

| Evidence | Assigned records | Purpose |
|---|---:|---|
| Earlier rack-free A dictionary | 42 on 3 parents | Four real measured hand representatives, each supported by all three parents in every fold |
| Different rack-free A pickup fit | 28 on 4 parents | Predict grip from command, available vision and predicted motion. All 28 reached handoff. |
| Old B placement fit | 56 on 4 parents | Reproduce all I-05 models exactly. Each trained on 42 and excluded a different 14. |
| Route practice | 42 on 3 further parents | Frozen read-only replay of recorded branches. No fitting, calibration or repair decision on these records. |

The first three sets are disjoint from one another and from route practice. The route data were used in other historical work. They supply transfer evidence for the frozen scorers, with no fresh-test or new-task claim. B and route practice used the historical Candidate B center stop and free pickups. The I-03 stationary observations on the original racks were excluded.

The [signed roster](registration.json) precedes the [reset projections](reset.json). Reconstructed B fits matched optimizer traces, fitted fingerprints and held forecasts before exporting only the four-dimensional hand projection to A. The [pickup registration](pickup-scope.json) and [forecasts](predicted-holds.json) bind the dictionary and new A fits. All seven [reset forecasts](before.json) were signed before processing the [route handoffs](arrival.json). The [crossed predictions](before-crossings.json) were sealed before [sensor event scoring](observed-events.json). The host alone joined actual command and layout for grouping after these locks. The model had access to the seven public candidate arguments. Only the executed branch supplied a label. Simulator truth, inspector feedback, hidden poses, sibling actions and step-90 traces were excluded.

## 1 · Can the scorer distinguish repeated grasps?

Different-command pairs compare a clear withdrawal with a miss on the same parent and rack. Repeated-command pairs compare different parents at exactly the same offset, height and rack. For the shared-image comparison, score both holds under each of the two observed rack images. Average the two signed differences. The two directions preserve the same hand comparison. A tie earns half a point.

| Measured-handoff model | Brier ↓ | Different commands, out of 58 | Repeats, shared image, out of 4 | Secondary shared image, out of 12 |
|---|---:|---:|---:|---:|
| Constant | 0.20408 | 29 | 2 | 6 |
| Hand only | 0.16364 | 47 | 4 | 9 |
| Station only | 0.18619 | 42 | 2 | 6 |
| Additive | 0.12158 | 52 | 3 | 8 |
| Bilinear | **0.09620** | **57** | 1 | 7 |
| Neural | 0.09810 | 53 | 1 | 6 |

Of 42 exact repeat pairs, 38 had identical outcomes. The other four all used **0 mm offset at 13 mm height**. The bilinear model got 3/4 on each run's own image, falling to 1/4 on a common image. The hand-only baseline got 4/4 in both directions. The secondary comparison uses 14 held B records per fold crossed with the three route parents at the same command and rack. Of 168 comparisons, 12 had different joint outcomes. Each pair used exactly the same trained model on both sides. The two comparisons share records and cannot be pooled as independent replications. [All arms, events, and folds](measurements.json)

## 2 · Which grip information survived?

The four-dimensional reader and the four representative grips serve different functions. The reader gives a continuous vector. The dictionary compresses it by assigning it to a group represented by an actual stored hold. All four contrasting pairs had **different continuous vectors but identical nearest representatives in every fold**. If the station image and the representative are identical, a response model with those two inputs cannot distinguish the holds. A predicted distribution can still express different mixtures. This result concerns the compression of the measured target.

| Input to the same bilinear response | Joint Brier ↓ |
|---|---:|
| Measured continuous grip at handoff | 0.09620 |
| Same measured grip reduced to its nearest representative | 0.13242 |
| Before pickup, expected response under predicted four-group probabilities | 0.12688 |
| Before pickup, response at the mean of the predicted representatives | 0.12278 |
| Before pickup, directly predicted continuous grip | 0.09856 |
| Before pickup, continuous grip predicted from the command alone | **0.08668** |

The [compression audit](representation.json) holds the station and response fixed. It uses later measurements only to diagnose the error. The gap between measured and compressed holds shows that precision was lost before the response calculation. Hand-only versus bilinear also points to a second issue in how station evidence changes the score. There is insufficient evidence to infer a need for more latent dimensions.

## 3 · Did dynamics change the choice?

The isolated pickup learner used the inherited action-conditioned predictions, a command prior with whole-parent cross-fitting and a scene correction. No placement labels or fixture embeddings reached this learner. Primary inference integrates opening times conditional withdrawal over the four support probabilities and counts survival once. The common transport estimate is 28.5/29, with no evidence of an action-specific transport advantage. The following losses condition on handoff. [Full results](corrected-reset-metrics.json) include marginal scores, individual fold errors, all six response heads and per-start choices. The continuous control forecasts an unrestricted four-coordinate grip. Every comparison still uses the same seven discrete commands.

| Forecast input | Four groups, Brier ↓ | Continuous grip, Brier ↓ | Four-group choices changed from vision alone, out of 42 |
|---|---:|---:|---:|
| Command | 0.12470 | 0.08668 | 7 |
| Pickup vision and command | 0.12917 | 0.08957 | 0 |
| Fast effects | 0.12828 | 0.09178 | 3 |
| Slow effects | 0.12727 | 0.09376 | 2 |
| Direct endpoint | 0.12938 | 0.09263 | 2 |
| Inherited blind effect control | 0.12652 | 0.09078 | 4 |
| Combined effects | 0.12688 | 0.09856 | **0** |

The blind effect control still receives the grasp argument through the prior. This is a focused diagnostic of those effects. Full action-removal refits and separate routing controls remain required. The combined model improved the four-group Brier over vision alone by 0.00229 and changed zero choices. The command-only grip forecast did better on Brier. It still uses the station image to score placement. The continuous combined model chose the same grasp for each layout on all 42 starts.

A hindsight fixed argument covered 3/6 winnable parent–rack menus. One argument per layout covered 6/6. These coverage numbers are an explanatory bound on assigned trials. No gain over a rack rule is established. This closes Candidate B as evidence for an instance-specific planning advantage under this inventory. It remains a regression control.

## 4 · Execution integrity and a numerical correction

The first implementation summed normalized weights times payoffs directly. With a constant response, floating-point rounding could favor an action by one last bit. The [follow-up registration](../../plans/revision-v226-transfer-replay.json) retains [the original numbers](measurements.json) and uses [a centered expectation](../../training/revision_v226_transfer/stable.py) around one supported hold. A constant payoff now produces that value exactly. The chooser still uses the physical argument order for exact ties.

Recomputing 3,528 menus changed 85 nominal winners, six for the constant scorer and 79 for the station-only scorer. The largest numerical score change was 3.33 × 10⁻¹⁶. No grip-dependent winner changed. Use [the corrected results](corrected-reset-metrics.json) for all reset comparisons. The [change list](arithmetic.json) preserves each affected comparison.

For the registered primary path, the single-observation process reconstructed the trained maps and received only native RGB, five joint samples and the previous target. The inherited predictor retains its fitted timing components. No archived route lookup, original choice or direct preference term entered the new selector. The controller journal locked the menu and exact physical intent before invoking the isolated frozen GRASP policy. The isolated and batch implementations agreed on 42/42 choices with maximum absolute score discrepancy 6.06 × 10⁻⁹ or less. All first steps were checked against a mock register. Preferences were −12 mm at 13 mm height on 25 starts and +12 mm at 17 mm on 17 starts.

Only after [locking those decisions](invocations.json) did the [actuator audit](commands.json) check matching trajectories. The seven exact matches reproduced **1,762 of 1,762** GRASP command chunks, bounded nine-joint targets and readbacks, using the newly selected goal and the logged sensor stream. The other 35 runs have zero attributed sequence commands. This is a factual replay. There was no new simulation, no live control, no end-to-end task success rate, and no learned choice of when to invoke CARRY or PLACE in this probe.

## 5 · Decision and reproduction

**Keep the deployed bundle unchanged.** In the next eligible comparison, test the four-coordinate continuous forecast and a within-group refinement against the existing four-group forecast. Preserve the command-only control, shared station images, same-command repeats, and simple layout policies. A four-to-eight-coordinate discovery claim requires beating recovery of detail already present in the original four coordinates. This diagnosis gives no admission credit to any repair.

The next behavioral comparison still needs [independent sensor qualification and the original-rack opportunity screen](../../REVISEWAM_2_2_6_IMPLEMENTATION_PLAN.md#experiments). Both free and flat2 without a stop remain in scope. No repeated tuning on Candidate B, new reviewer attempt, autonomous revision, M4 or Phase E was opened.

Run the first command for the signed package check. The full replay uses the lab Python environment, the frozen DINOv2 and skill weights, the historical archives and the local ignored cache under outputs/revision-v226-transfer-20261216. It replays the recorded sensor computations and all committed training recipes, without launching Isaac Sim. The worker restrictions and signed records verify internal consistency. The host controls its own signing key and clock.

```sh
python -B handoff/check_v226_transfer.py
python -B handoff/check_v226_transfer.py --full
```

The combined regression suite passed **253 tests**. [Implementation](../../training/revision_v226_transfer/) · [Transfer tests](../../training/revision_v226_transfer/tests/test_transfer.py) · [Verification entry point](../../handoff/check_v226_transfer.py)
