# Can ReviseWAM choose its own pickup?

**Five of 16 first choices seated the tab.** The best constant on these same starts, +12 mm, seated four. Only six starts had any successful tested goal. Removing either GRASP or CARRY imagination also yielded five. The run establishes that a trained, pre-contact predictor can select a goal and that the trained policies can execute it. It leaves the benefit of modeling all three steps unresolved.

[See the IO pass](choice-io.mp4) · [See the OI miss](choice-oi.mp4) · [All sealed decisions](choice.json) · [Independent grades](audit_only/choice.json) · [Paired differences](audit_only/choice-analysis.json)

![Every tested offset and the selected action](first-choice.png)

## Reading the comparison

Eight fresh draws each appeared on two familiar racks. Each rack has a different guide arrangement. Every method received the same robot measurements, start workspace and wrist RGB, public goal, candidate set and frozen policy bundle. All methods had to commit to one of three pickup offsets at 13 mm height before motion. The comparison executed all alternatives separately, in shuffled order, with a shared sensor start for a given menu. A method receives the independent physical outcome of the alternative it actually chose. There were no retries. **48 executed alternatives provide 16 first-choice outcomes per method, based on eight independent draws.** The controls share executions. This is a matched development experiment.

The first complete draw determined which videos to render. It also happened to be the sole draw requiring opposite successful choices. Both recordings include all three goal-conditioned executions. A physical pass requires a flush, stable, correctly oriented tab inside the seat envelope, with the gripper open and clear after withdrawal. The colored border marks the choice made before contact. Indexing and duration information come from the sealed [IO](choice-io.json) and [OI](choice-oi.json) traces.

| Method | Seats / 16 | Core gains | Core losses | Different choices | Paired change, percentage points |
|---|---:|---:|---:|---:|---:|
| Core | **5** | — | — | — | — |
| Remove CARRY prefix | 5 | 0 | 0 | 0 | 0 |
| Remove GRASP prefix | 5 | 0 | 0 | 1 | 0 |
| Direct placement scorer | 4 | 1 | 0 | 2 | +6.25 |
| Per-command mean | 4 | 1 | 0 | 6 | +6.25 |
| Fixed +12 mm | 4 | 1 | 0 | 6 | +6.25 |
| Remove PLACE prefix | 3 | 2 | 0 | 5 | +12.50 |
| All endpoints without local prefixes | 3 | 2 | 0 | 3 | +12.50 |
| Direct grip forecast | 3 | 3 | 1 | 9 | +12.50 |
| Direct retrieval | 2 | 4 | 1 | 10 | +18.75 |
| Empty memory | 2 | 4 | 1 | 10 | +18.75 |
| Fixed −12 mm | 2 | 4 | 1 | 10 | +18.75 |
| Fixed +32 mm | 0 | 5 | 0 | 16 | +31.25 |

Gains and losses refer to the full Core relative to that row. Net gain can conceal a lost success. The full model lost one of two retrieval wins. The descriptive 95% interval for its advantage over fixed +12 mm was **0 to 18.75 percentage points**, resampling whole draws 10,000 times. The interval against endpoint-only was 0 to 31.25 points. This is an exploratory comparison across many controls. It lacks a powered confirmation, a simultaneous primary claim and an independent protection suite. The best fixed action was identified retrospectively. [Per-method choices, seed counts and calibration](audit_only/selection-scores.json)

**Calibration is poor.** The trained ensemble chose −12 six times, +12 ten times and +32 zero times. The three seeds individually seated 3, 4 and 4 out of 16 and disagreed on nine choices. Mean predicted success for the ensemble's selected actions was 8.25%, versus an observed 31.25%. Thirteen selected actions averaged 0.016% predicted success yet five of them seated. The three remaining selections all missed. The selected-action Brier score was 0.3534. A useful rank on a few starts does not establish reliable probabilities.

## What prevents more seats?

**Execution.** The 48 candidate trials produced 6 seats, 29 attempts without an opening command, one without an opening response, eight that opened then closed again and four stops at the withdrawal limit. Every +32 attempt withheld release. Six of the eight OI −12 attempts opened and then closed again. A correct forecast of a failed option cannot repair it. The single unknown sensor verdict is retained, with an independent physical failure. There were no false sensor positives on this particular panel. [All branches and check failures](audit_only/placement-failures.json)

**Action coverage.** The earlier, separate old-B archive also recorded 0 mm. It seated in 20/24 fit starts and 6/8 validation starts. In three of the eight validation draw–layout cells it seated while all three old offsets missed. Those runs used independently reset preparations and one sample per goal. They are outside the selection cohort and lack the repeated, matched support protocol required by Probe A. They justify including a centered fixed-action control in a new study. They confer no extra seats on the planner or on the unrun wider-action test.

**Grip forecasting.** As an after-the-fact check, substituting each executed alternative's measured arrival grip into the frozen scorer changed five selections. It gained zero physical seats and lost one. The resulting 4/16 uses future sensor evidence that the live planner cannot access. This weakens an explanation based entirely on forecast error. It does not prove that G is adequate or that a different reader would fail. [Diagnostic](audit_only/late-hand.json) · [Measurements and predictions](audit_only/late-hand-predictions.json)

**Fixture information.** On the 32 held-out old-B placements, swapping the nest image between layouts at fixed draw and pickup goal changed the model’s joint placement probability by a mean absolute 0.000135, 0.000030 and 0.000048 across the three seeds. No decision at a probability threshold of 0.5 flipped. Cycling the measured hand inputs across the four goals at fixed draw and layout changed the output by 0.562, 0.543 and 0.491. These interventions differ in size. They are sensitivity checks, not physical counterfactuals. [Score response](audit_only/fixture-response.json)

![Recorded fixture and arrival hand inputs](camera-inputs.png)

For each of four goals, compare every pair of different reset draws. Cross-layout image distances exceeded same-layout distances in all 24 comparisons. The frozen fixture encoder preserved that ordering in all 24 comparisons for each seed. This is a descriptive distance check on four draws, without a fitted probe. The same pattern was much weaker for the hand inputs. Gross fixture visibility is therefore an unlikely sole explanation. The scorer made little use of a visible difference. The small number of layout-dependent successes still limits what can be inferred about why. [Camera and embedding distances](audit_only/view-response.json)

## What was independently reproduced?

* The [read-isolated planner](planner-replay.json) reproduced all 16 complete decision records, including per-seed scores, support references and imagined prefixes. The serialized [traces](pre-contact.json.gz) retain those records. Only pre-contact images, measured joint history and the preceding target pass through the observation pipe. Public calibration, goals, model parameters and prior support are fixed.
* A [separate bare actor package](execution-replay.json) recomputed the localization from the recorded start sensors and reproduced all **26,344** dispatched learned commands on the 48 executions. It checked each input signature, chunk, event logits, recurrent state and applied nine-target vector. The 1,980 stationary hold ticks and four non-dispatched stop decisions are accounted for separately. Exact replay of recorded observations establishes command provenance. Physics reproducibility requires fresh simulation.
* The 16 live comparison requests took 318.0 ms median and 646.5 ms at the 95th percentile, including interprocess transfer and every alternative planner. The [Core-only profile](profile.json) replayed the same scores with GPU synchronization, one excluded warm-up and no simulator. Its median was 70.9 ms and p95 was 95.7 ms. Three seeds × three candidates × three skills × three ticks give 81 candidate-step evaluations per full plan. The backbone has 22,056,576 frozen parameters. With all alternatives loaded, peak PyTorch-allocated device memory was 251.2 MiB in this profile. It excludes the simulator and driver overhead.
* Motor dispatch inference took 1.73 ms median and 13.64 ms p95, with zero of 26,344 measured calls exceeding 33.33 ms. Camera capture, rendering, physics and pre-contact search are outside those calls. Simulation pauses during inference. These figures do not demonstrate continuous real-time hardware operation.

