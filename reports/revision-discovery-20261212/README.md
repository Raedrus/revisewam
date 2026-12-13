# Can the system select what to predict?

[Inspect the recorded RGB views](views.html) · [Selection result](decision.json) · [Screening results](screen.json) · [Protocol](../../plans/revision-discovery.md) · [Master §21.12](../../REVISEWAM_ARCHITECTURE_MASTER.md#s21-12)

**Development decision — retain the incumbent.** The offline selector tried six learned targets. Five could be forecast from old pickup records better than the three simple baselines. None passed the placement criteria. The experiment does not establish successful discovery or rule out a missing distinction.

The camera audit identifies a specific transfer problem. On the old pickup archive the frozen forecaster relies heavily on the workspace image. In matched rack scenes a visible change in travel clearance barely moves its forecast. The arrival wrist crop loses tab detail, but expanding that crop did not improve held-out placement loss in this pilot.

## 1. What was implemented

The [new package](../../training/revision_discovery/) uses separate models and versioned outputs. The original v3 reader, fixture encoder, scorer, forecaster, base and motor routines stayed frozen. No alignment pose, layout identifier, physical dimension or hand-engineered offset was a target for discovery.

1. **Attribute the failure.** [Diagnosis](../../training/revision_discovery/diagnose.py) checks complete command sets and compares the stored forecast with the observed grip at fixed transport. It distinguishes no successful action, an avoidable miss, an unresolved miss, a retained success and harm from substitution.
2. **Try the existing information first.** Fit an auxiliary decoder on the existing grip and fixture encodings, then freeze it. A larger second decoder checks whether additional capacity on the old state suffices. All auxiliary fits are isolated from deployed weights.
3. **Learn the extra detail.** Train one or two values using arrival wrist RGB, four measured finger ticks or both. Each value contributes to a fixture-dependent correction to the seating logit. A generic hand feature without the learned spatial weighting serves as a control. Optimizers see only the new modules. The hand extractor never sees the nest. Controls have similar nominal sizes, but masking unused inputs changes effective capacity.
4. **Test old-record transfer.** Freeze each final training reader before relabeling Pool A. Fit a pre-contact predictor on public images, encoders, command, goal and frozen base features. Check 36 development pickups from two sessions against training-mean, command/goal and ridge sensor controls. This runs for rejected arms as a diagnostic. No forecast score can override a failed placement screen.
5. **Keep or propose a change.** The [selector](../../training/revision_discovery/select_revision.py) prefers the smallest passing model. Its additional evidence checks include retention, cost, direct comparison and candidate removal. The [scheduler](../../training/revision_discovery/schedule.py) compares disagreement with repeat variation and cost using out-of-fold predictions on previous training preparations. The [56 supported contrasts](menu.csv) yield [two equal-cost proposals](proposals.json) of 16 preparations each including repeats. No job was dispatched. These are candidate proposals, with no measured advantage over random collection.

## 2. What was learned

The [reviewed placements](placement.csv) include 224 training examples in 28 sessions and 96 development examples in 10 sessions. Labels came from the original blind visual reviews. The training folds each held out 56 trials and kept complete preparation sessions together. Each auxiliary fit used 120 full-batch updates with a pair term on observed opposite-label holds at the same fixture in the same session. The final refit had 87 eligible pairs. Early folds never supplied targets to other folds.

| Model or target | Four-fold Brier | Development Brier | Pickup forecast MSE | Strongest simple MSE |
|---|---:|---:|---:|---:|
| Frozen incumbent | 0.00886 | 0.02305 | — | — |
| Existing information, auxiliary decoder | 0.00954 | 0.02284 | — | — |
| Additional capacity on old state | 0.01928 | 0.02474 | — | — |
| Generic hand, one value | 0.01634 | 0.02765 | — | — |
| Generic hand, two values | 0.01714 | 0.02786 | — | — |
| Wrist, one | 0.01675 | 0.02610 | 0.327 | 0.815 |
| Wrist, two | 0.01809 | 0.02832 | 0.505 | 0.877 |
| Fingers, one | 0.01103 | 0.02118 | 0.781 | 0.624 |
| Fingers, two | 0.01275 | **0.01980** | 0.415 | 0.650 |
| Combined, one | 0.01678 | 0.02771 | 0.573 | 0.914 |
| Combined, two | 0.01706 | 0.02787 | 0.365 | 0.773 |

Lower is better. Brier loss weights sessions equally. The [forecast errors](transfer.csv) are normalized within each learned target using training statistics. Compare predictors within rows. A 0.005 Brier improvement over each rival in both placement checks and improvement in at least two seeds were required. The two-finger-coordinate arm improved development loss by 0.00325 over the incumbent but worsened the grouped training result. The 5% transfer criterion also required improvement in at least two seeds. The projected logit effect was checked on 27 supported development pickups crossed with eligible training nests. These are model outputs on synthetic pairings and should not be counted as executions.

**Limits.** The incumbent already trained on the 224 records. Only the new models are held out by the four-fold procedure. The 96 development placements have previous model-selection history. The frozen and learned placement losses are therefore development screens with different exposure to these data. This is a deliberately small search over a fixed set of available hand observations. A no-change decision here cannot demonstrate that the selector would discover a genuinely missing physical property elsewhere.

## 3. What the recorded motions permit

[Incidents](incidents.csv) · [Pre-pickup replay](offline-choices.csv) · [Original 72 executions](../revision-alignment-20261212/README.md)

On 24 previously recorded starts the incumbent seated five per seed. Seventeen starts had no successful command. Substituting observed arrivals recovered the two other available wins in hindsight. The matched structured forecast, direct student with auxiliary grip supervision, and old-state correction each seated five per seed. Direct utility alone seated zero. No new target exceeded five. Visual and combined candidates fell to zero on seed 2. The selector could only count these as retrospective diagnostics. The two registered physical qualification studies both failed and only one of the 12 later matched blocks had opposite winners. No new physical runs or confirmation data entered this selection.

## 4. RGB audit

[Actual crops for 24 starts](views.html) · [Visibility summary](view-summary.csv) · [Per-image measurements](view-measurements.csv) · [View comparisons](view-comparison.csv)

**At pickup.** The current workspace and wrist crops retained the full detected orange component on 180 archive pickups and all 24 matched starts. The typical 128-pixel workspace input showed a tab about 35 × 57 pixels and the start wrist about 28 × 20 pixels. The calibrated nest view is stored at 384 × 256 and resampled to 128 × 128. It is a separate fixture input. Orange detections in that view can be a sliver of the pickup object or a similar-colored fixture surface. They are excluded from the tab visibility calculation for hand and pickup images.

A [small camera probe](pickup-views.csv) pooled each view to 16 × 16. Its no-image control did better on development than its two-view arm (MSE 0.398 versus 0.581). Tightening both crops gave 0.600. The shuffled two-view arm gave 0.747. This simple model does not reproduce incumbent performance. It cannot establish that RGB is unnecessary.

The [actual frozen forecaster](frozen-camera-swaps.csv) gave MSE 0.00388 on original inputs, 0.63462 when swapping workspace images, 0.00388 when swapping start wrist images, and 0.63463 when swapping both. Each of 36 development pickups used all three other-session donors with identical commands and goals. Mixed-camera inputs can be inconsistent. Swapping both cameras together checks that possibility. Reused donors and seeds do not multiply the number of independent examples.

In [12 matched rack resets](clearance-response.csv), the prior RGB edge rule read average gaps of 9.43 and 28.28 mm. The frozen forecast moved by 0.0155 in grip-code distance when both images changed. Replacing only the workspace yielded 0.0155 and only the wrist yielded 0.000043. The measured arrival code moved by 2.287, averaged over the same three commands, resets and seeds. This shows a gap between visibility and forecast response. The edge rule depends on the recorded palette and calibration.

**At arrival.** The reader's 512 × 231 crop intentionally excludes the lower rack. It cuts through the bottom of the detected tab on all 72 recent arrivals and retains a median 45.3% of its visible orange pixels, versus 52.1% on 224 training placements. This measures image area, not the fraction of missing task information. Extending the crop included visible fixture color on all 72. The tab still intersected the extended lower edge on 24. The view-only neighbor check used alignment for grading after extracting the features. An object-shaped hole remains in the pixel-complement control, so that control can retain silhouette information.

| One-value visual probe | Separate placement Brier |
|---|---:|
| Current wrist crop | 0.02610 |
| Tighter width, same height | 0.02778 |
| Extended crop including fixture | 0.02737 |
| Detected tab only in extended crop | 0.03736 |
| Extended edges with a fixed central band blanked | 0.02776 |

These are separate auxiliary models on top of the frozen production pathway. Their common baseline still receives the original grip code. The last row excludes a fixed central band and can carry other cues. No view was substituted into the deployed reader. This checks the incremental value of alternate crops at the recorded camera pose. It cannot exclude occlusion, lighting, resolution or camera angle as bottlenecks.

**Next research decision.** Keep the original RGB contract. The repeatable gap is the response to a rack edge during pickup. Before adding a new hand target, qualify fresh, solvable paired starts and test whether a same-code forecaster can transfer from the archived context to that edge. Keep the geometric measurement as an independent reference. Do not turn the diagnostic pose into a training label.

## 5. Reproduction

[Costs](costs.csv) · [Checkpoint readback](verification.json) · [Original training plan](../../outputs/revision-discovery-20261212-v1/protocol.json) · [Sealed model outputs](../../outputs/revision-discovery-20261212-v1/fit.json)

All 132 targeted tests passed. The 252 auxiliary fits used 30,240 full-batch steps on CPU. Recorded optimizer time was 29.8 seconds, excluding archive reads, feature extraction and verification. A fresh process reconstructed 14,400 placement logits, 18 transfer endpoints and 24 camera probes. All teacher parameter and buffer hashes matched. The self-contained RGB viewer was checked across 24 resets and 312 image displays. The master Markdown and 101-page PDF are synchronized. The v1.6 editions were preserved before updating the root documents.

From the checkout with restored local outputs, verify the existing run as follows.

~~~bash
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py="$HOME/miniconda3/envs/lab/bin/python"
w=reports/revision-discovery-20261212
sha256sum --quiet -c "$w/parent-v1.6.sha256"
sha256sum --quiet -c "$w/SHA256SUMS"
"$py" -m training.revision_discovery.verify
"$py" -m training.revision_discovery.diagnose
"$py" -m training.revision_discovery.schedule
"$py" -m training.revision_discovery.views
"$py" -m training.revision_discovery.swap_views
"$py" -m training.revision_discovery.clearance
"$py" -m pytest -q -p no:cacheprovider training/revision_discovery/tests training/revision_alignment/tests \
 training/revision_arrival/tests training/revision_clearance/tests training/revision_qualification/tests \
 training/revision_stage2/tests training/revision_study/tests training/fixture_seat_evaluation/test_terminal.py
node docs/build_revisewam_master.cjs --check
~~~

For a clean fit in a separate checkout without this run's output and report tables, create the report directory and run the modules `fit`, `forecast`, and `pickup_views` under `training.revision_discovery` before the verification modules above. They publish exclusively. Preserve the original output and previous checksum lists. The parent protocol records the root master at fit time. Results and optimizer timings belong to the individual run.
