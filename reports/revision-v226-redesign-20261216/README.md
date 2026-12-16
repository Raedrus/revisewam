# ReviseWAM 2.2.6 · What improves the grip forecast?

16 December 2026 · I-09 · [Interactive comparison](inspect.html) · [Registered design](../../plans/revision-v226-redesign.json) · [Results](results.json) · [Reproduction guide](REPLAY.md)

**Keep the current model unchanged.** The new four-dimensional visual projection made arrival forecasts worse. Practising both pickup conditions helped the existing projection, but its forecast still lost to command alone. One prespecified secondary method learned part of the grip change from RGB height. It left every top-ranked grasp unchanged. There is no evidence of better seating or autonomous revision from this study.

## What changed independently

We collected **84 fresh rack-free pickups**. For each of four starting setups and seven offset/height commands, the frozen skills attempted two free pickups and one from two low supports. The free-only learner received the two free pickups. The balanced learner received the first free pickup and the supported pickup. Each trained on **56 examples**, with exactly 28 in common. Every triplet yielded an accepted hand observation. No learner received the third example.

Each training set supplied two four-coordinate projections of the same frozen, pickup-masked DINOv2 observations. **G** uses the largest directions of overall variation. **P** uses the largest directions of variation between matched practice images. Its projection is invariant to pair order. It needs only one image pair from the workspace and wrist at inference. For each set, the command prior, correction width, goal, predicted motion features, four reader spaces, three seeds, 120 training steps and sample weights were matched. The projection and scaling were refitted on each training set, so the effect of balance includes changes to the fitted projection as well as the predictor.

Evaluation used **112 fresh pickups** on four different setups, two original rack layouts, two pickup conditions and seven commands. Every assigned pickup reached the wrist-and-finger measurement gate. All 56 pairs passed the registered pre-motion tolerances. The largest measured XY difference was 0.535 mm, axis difference 0.331° and joint difference zero. The first two setups saw IO then OI. The last two saw the reverse.

**Read the errors as mean squared differences in the frozen reader’s four coordinates.** Lower is better. The arrival column scores the observed hand after CARRY. The change column scores the difference between supported and free grips at the same command, rack and setup. Every command-only predictor necessarily predicts zero change. We average seeds inside each reader, score each reader in its own coordinates and give each test setup equal weight. There are four independent test setups.

| Method | Arrival, free training | Arrival, balanced | Change, free training | Change, balanced |
|---|---:|---:|---:|---:|
| Command-only network, C | 0.06050 | 0.05774 | 0.06124 | 0.06124 |
| Empirical mean for each command | **0.04018** | **0.03951** | 0.06124 | 0.06124 |
| Overall features, G | 0.06415 | 0.06012 | 0.08855 | 0.08920 |
| Paired features, P | 0.07053 | 0.07078 | 0.08273 | 0.09730 |
| G plus RGB height | 0.06586 | 0.06065 | 0.10810 | 0.08873 |
| P plus RGB height | 0.07473 | 0.07166 | 0.11427 | 0.09905 |
| Neural correction from command and RGB height | 0.49454 | 0.05412 | 1.16361 | 0.06453 |
| Secondary height difference model | 0.06226 | 0.05604 | 0.09754 | **0.05437** |
| Frozen I-08 command | 0.04416 | 0.04416 | 0.06124 | 0.06124 |
| Frozen I-08 scene and command | 0.06956 | 0.06956 | 0.09352 | 0.09352 |

The [full comparison](inspect.html) includes all 18 methods, the two training-time evidence swaps, every difference predictor, and the unchanged grouped and refined forecasts. The [signed results](results.json) include reader and seed errors, categorical occupancies, Brier scores, and all denominators.

### Main result

- **Changing the image features** from G to P raised arrival error by **10.0%** on free-only training and **17.7%** on balanced training. P lost to G on each of the four test setups under both training conditions.
- **Balancing pickup practice** reduced G’s arrival error by **6.3%**. It increased P’s error by **0.35%**. Expressed as error reduction, the G-to-P effect went from −0.006389 to −0.010657. The interaction was **−0.004268**.
- **The benefit to G came from predicting a better average.** On matched pairs, arrival error equals error in the pair midpoint plus one quarter of the error in the change. G’s midpoint error fell from 0.04201 to 0.03783, while change error rose from 0.08855 to 0.08920. [Exact decomposition](attribution.json)
- **The old projection retained the cue after balanced practice.** Across racks, the supported-minus-free feature change had a positive dot product in 13/28 groups for free-only G and 28/28 for balanced G. For P the counts were 14/28 and 28/28. Balanced G had higher median agreement than balanced P, 0.804 versus 0.626. The uncompressed DINOv2 feature change was positive in 28/28 groups, while the measured grip change was positive in 20/28. This separates recognition of the setup from prediction of its effect on the hand. [Cross-rack test](repeatability.json)

## A narrower result worth testing again

The [secondary model](../../plans/revision-v226-redesign-readout.json), named `diff_Z`, starts from C and learns a correction from **differences** between paired training grips. Its inputs are the public grasp command and pickup height estimated from pre-motion RGB. The command modulates the height effect through a small fixed polynomial basis. The parameters are fitted by regularized least squares. At test time it receives no partner image, condition tag, simulator height or observed arrival grip.

On balanced practice, this model reduced grip-change error from 0.06124 to **0.05437**, an **11.2%** reduction. Its midpoint error was nearly unchanged at 0.04245 versus 0.04242 for C. That explains its smaller **2.9%** reduction in overall arrival error. The reduction in change error held for both rack layouts and all four frozen reader spaces. Predicting on one rack and scoring the change on the other gave 0.05436. The correction is shared across seeds, so the seeds are not independent replications.

| Test setup | Pairs | Zero-change error | Height difference error | Reduction |
|---|---:|---:|---:|---:|
| 1 | 14 | 0.07613 | 0.07187 | 5.6% |
| 2 | 14 | 0.05832 | 0.04938 | 15.3% |
| 3 | 14 | 0.08095 | 0.07428 | 8.2% |
| 4 | 14 | 0.02958 | 0.02195 | 25.8% |

Two cautions materially limit the result.

1. The height difference model had **41.8% more arrival error** than the balanced empirical mean per command. The unchanged historical command predictor also beat its absolute error. The 2.9% improvement uses the refitted neural C as its reference.
2. A [post-scoring breakdown](interpretation.json) locates the gain in the two commands with **17 mm commanded grasp height**, where change error fell from 0.10966 to 0.08401. Across the five 13 mm commands, error rose from 0.04188 to 0.04252. Commanded grasp height and camera-estimated tab height are different quantities. This breakdown is exploratory and all commands remain in the result.

The camera measured a median 1.916 mm increase in tab height. Every supported test height was above the entire free-only training range. The median distance from the training mean was 7.68 training standard deviations for free-only and 1.05 for balanced practice. This is consistent with the severe extrapolation error of the free-only neural height model. No clipping, post-test normalization or revised weights were applied.

## Does this buy a better decision?

**No decision benefit was demonstrated.** Before revealing test grips, we scored all seven forecasts using the unchanged historical release model. Its training fixture differs from these original racks. Its score cannot certify seating. The balanced height difference model, command network and empirical mean ranked **+12 / 17 mm** first on all 56 IO exposures and **−12 / 13 mm** on all 56 OI exposures.

With each rack image fixed, substituting the partner’s height-based grip forecasts changed the winner **0/112** times. These are 56 pairs tested in both directions. A post-scoring check found that the original winner’s margin exceeded twice the largest absolute change to any score on 97/112 exposures. In the other 15, direct recomputation also retained the winner. The smallest margin after substitution was 0.08264 for IO and 0.20720 for OI. The balanced G and P forecasts switched 6 and 4 rankings, respectively. Both had worse change errors than C, and no seating outcomes exist to establish whether any switch helped. [Sealed rankings](shadow.json) · [Margin arithmetic](../../training/revision_v226_redesign/interpret.py)

**RQ3 decision — KEEP.** This is a researcher-designed development comparison. No alarm was tested, no repair competition ran, and no weights were promoted. Before funding another predictor, use a separate development experiment to establish whether the observed grip change creates a repeatable need to change the winning grasp on the same rack. Require evidence across all seven commands, an equal-budget command-mean control and independent scoring. If such an opportunity exists, test the height difference correction against KEEP on fresh parents, with a strong command baseline held in common. Preserve the separate repair-fit, selection and verification roles from [the master plan](../../REVISEWAM_2_2_6_IMPLEMENTATION_PLAN.md). No I-09 test parent may enter those roles.

## Run integrity

- The host assigned the seven commands. Learned BC05 GRASP and CARRY drove the recorded runs. All 196 actor goals matched the reconstructed command bytes. [Replay](motors.json) reproduced 48,524 GRASP and 22,802 CARRY commands and the guarded drive writes with zero vetoes. PLACE, routing and the reviewer were unchanged and inactive. No seating, grasp-selection or live revision trial took place.
- The [acquisition schedule](assignments.json) was fixed before the first trial. The [readout](fit-scope.json), [ranking](shadow-scope.json), [repeatability](diagnostic-scope.json) and [error decomposition](attribution-scope.json) contracts were sealed during collection, before training or evaluation readout. All 196 recordings existed before training. Transfer forecasts and shadow scores were locked before extracting the evaluation grip targets. The host controls the signing key and clock.
- The optimizer received rack-free sensor examples only. The four target codes come from frozen readers of the arrival wrist camera and finger history. Setup metadata stays on the host apart from anonymous group and pair boundaries needed for training. No simulator truth, terminal inspector, contact stream, placement labels or release-score gradients reached the learner. This measures prediction of a learned sensor code, with no independent physical pose ground truth.
- Shared memory pressure paused the collector between attempts. There were no interrupted or repeated starts. Isaac Sim logged a discarded render frame during attempt 193. The [post-scoring camera audit](render-health.json) found all 117 scheduled packets for that attempt, all 24,164 across the study, no repeated complete packet within an attempt and no identical consecutive crop in any of the four views. The exact camera exposure time cannot be reconstructed. The row was retained. On this shared host 18,074 of 71,130 between-command intervals exceeded 33.3 ms. This run does not qualify real-time operation.
- All 313 regression tests passed. Repeating training and inference from the stored inputs reproduced both sets of coefficients, all forecasts, the offline rankings and the primary and paired metrics. The signed verification includes the original assignments, [source lineage](lineage.json), numeric outputs, implementation and this report. [Verification instructions](REPLAY.md) · [Implementation](../../training/revision_v226_redesign/) · [Predecessor](../revision-v226-support-20261216/README.md) · [Manifest](manifest.json)

