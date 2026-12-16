# ReviseWAM 2.2.6 · Can a more precise grip forecast improve the grasp?

16 December 2026 · I-07 · [Inspect all 42 choices](inspect.html) · [Registered comparison](../../plans/revision-v226-refinement.json) · [Previous experiment](../revision-v226-transfer-20261216/README.md) · [Implementation](../../training/revision_v226_refinement/) · [Master gates](../../REVISEWAM_2_2_6_IMPLEMENTATION_PLAN.md#experiments)

**Keep the current system unchanged.** Refinement recovered some detail that the four grip groups had lost. It reduced release prediction error on all three practice setups. The continuous command-only grip forecast still had lower error on each setup, and the two selectors chose identical grasps on all 42 images. The extra scene evidence added no choice changes over the restricted refinement.

This is an offline development study of a candidate repair. All 42 outcomes were already available from I-06. The learned skills, grip reader, transport estimate, placement scorer and reviewer stayed frozen. No simulator state, privileged grade or seating verdict entered the study. **Release means opening followed by clear withdrawal.** Twelve of 42 assigned branches cleared, 30 withheld opening, and none failed withdrawal after opening. This set cannot test the withdrawal failure head independently. No new motion, seating success, autonomous repair selection or deployment is claimed.

## What changed

A coarse grip group used to stand for one recorded hold. In [support.py](../../training/revision_v226_refinement/support.py) a group can instead use two representative holds in the **same four learned coordinates**. Each representative needs support from at least two distinct dictionary parents and two distinct pickup-fit parents. Only 5 of 16 group–fold combinations met that condition. The rest preserve the original representative exactly. No higher-dimensional reader was added.

For each possible grasp, the old model forecasts the probability of each group. The [new predictor](../../training/revision_v226_refinement/conditional.py) can redistribute probability *inside* each eligible group. It cannot move probability between groups. The expected release probability for an intent is

$$
s \sum_g p_g \sum_k r_{k|g} Q_O(c_{gk},v) Q_{W|O}(c_{gk},v).
$$

Here `s` is the common transport estimate 28.5/29, `p` is the frozen forecast, `r` gives the within-group weights, and `v` comes from the rack image. Only `r` is fitted. The continuous command-only comparator predicts a four-dimensional grip directly from the proposed offset and height. Its downstream scorer sees the same rack image. All methods choose among the same seven discrete grasps.

| Recorded role | Use |
|---|---|
| 42 earlier rack-free pickups on three parents | Fixed dictionary and real candidate representatives |
| 28 other rack-free pickups on four parents | Sole source of examples for learning the conditional weights |
| 56 old B placements on four parents | Inherited four frozen placement fits, each previously trained on 42 |
| 42 route practice records on three other parents | Development replay and subsequent scoring only |

The prior uses the command and four inherited predicted features. Its training predictions hold out an entire pickup parent at a time. A second, initially neutral correction uses extra visual and predicted motion features. All three seeds and four model folds are retained. The shuffled control exchanges the extra training features across different parents of the same command. No placement targets reach the isolated pickup learner. The [fit](conditional.json) and [seven scores per start](choices.json) were committed before the scoring join for this study. This ordering does not make the historical observations fresh.

## Predictive test

Lower is better for both losses. These are probabilities of release given arrival, scored only for the grasp actually executed on each of the 42 captures. Each parent contributes 14 records. The last column compares each method's choices to the primary scene refinement.

| Grip predictor | Brier | Log loss | Different choices |
|---|---:|---:|---:|
| Original four groups with combined effects | 0.12688 | 0.40505 | 4 |
| Uniform weighting inside eligible groups | 0.13352 | 0.41812 | 2 |
| Command as the only within-group input | 0.10698 | 0.35765 | 0 |
| Restricted prior | 0.10831 | 0.36201 | 0 |
| Capacity-matched restricted correction | 0.11046 | 0.36689 | 0 |
| Extra vision | 0.10928 | 0.36436 | 0 |
| Shuffled extra evidence | 0.10708 | 0.35928 | 0 |
| **Primary scene refinement** | **0.10889** | **0.36343** | **0** |
| Command only at both group levels | 0.10566 | 0.34931 | 0 |
| Continuous combined forecast | 0.09856 | 0.33432 | 0 |
| **Continuous command only** | **0.08668** | **0.29730** | **0** |

| Parent (short hash) | Original Brier | Refined Brier | Continuous command Brier |
|---|---:|---:|---:|
| 10ad5ddb | 0.11709 | 0.10003 | 0.07724 |
| 4157c5df | 0.13119 | 0.11220 | 0.07997 |
| 71fd76e8 | 0.13236 | 0.11443 | 0.10283 |

The 14.2% relative reduction in Brier versus the old coarse model measures forecast error. It gives no percentage of additional successful grasps. The secondary neural scorer also favored continuous command on Brier (0.09028 versus 0.11227). Its refined choices differed from that control six times, and from its restricted correction zero times. [All arms, marginal probabilities, seed, fold, setup and rack results](metrics.json) remain available.

### Is the forecast recovering real grip differences?

- Comparing to the **measured** arrival hand after prediction, the scene model's conditional grip log loss was 0.18432 versus 0.16091 using command alone. This comparison uses 106 split assignments across 168 fold–observation combinations, with just 42 physical records. All 19 out-of-radius assignments remain in the results.
- At the measured handoff, substituting the nearest refined representative improved release Brier from 0.13242 to 0.11288. The full measured four-coordinate grip scored 0.09620. This localizes a real loss of precision in compression. The measured hand is unavailable at reset.
- Four different-outcome pairs shared a command and rack, using six actual trials, all at 0 mm offset and 13 mm height. Three folds still mapped all four pairs to identical representatives. One fold separated two pairs. Pre-pickup scene refinement ranked 2/4 correctly under a common rack image. See [the wrist crops](../revision-v226-transfer-20261216/inspect.html) and [grip diagnostics](grips.json).

## Decision test

Every primary and continuous command choice was (+12, 17) mm on IO and (−12, 13) mm on OI. One command per layout already covers all six nominal parent–rack menus with an observed clear withdrawal. There is no remaining gain to show over this simple rule on these menus.

The four changes versus the original occur on captures **17, 21, 24 and 33** in the viewer (one-based). All are IO on parent 71fd76e8. Each switched from (−12, 13) to (+12, 17) mm. The restricted refinement already made all four changes. Adding extra scene information changed the winning grasp zero times. With original payoffs duplicated across children, altering weights alone changes every score by exactly zero.

A lookup by nominal setup gives four apparent improvements. It reuses the **same** withheld opening on capture 21 and the **same** clear withdrawal on capture 23 four times. On the four changed images, the original action was executed once, the new one zero times and a third action three times. The same-image decision gain over the old selector can range from −3 to +4 releases across 42 starts. Against command-only the decision gain is exactly zero because no intent differs. Repeating a setup with a new exposure does not identify the missing outcomes.

The [exploratory bound](../../plans/revision-v226-refinement-envelope.json) was added after the initial results. Every image permits *some* mathematical switch if weights are free. Even letting each recorded outcome choose the most favorable admissible weights, the primary model's best possible Brier is 0.08254, just 0.00415 below command-only. Its best possible log loss is 0.29817, worse than command-only at 0.29730. This is a scoring bound for these representatives, frozen coarse probabilities and frozen scorer. It supplies no model input or trained solution. [All 21 action margins per image and bounds](envelope.json).

## Execution integrity

[Native sensor replay](../../plans/revision-v226-refinement-replay.json) used RGB, five joint samples, the previous actuator target and the public task inputs. The isolated selector received no historical action choice or outcomes. The controller locked each decision before calling the unchanged BC05 GRASP decoder and writing the result to a mock actuator. All 42 winners and all seven candidate goal byte strings per observation matched the locked comparison. The maximum absolute score difference was below 1.0 × 10⁻⁸. [Independent reconstruction](factor-check.json) checked 3,528 member predictions and all 294 candidate scores. Summing the child probabilities recovered the prior group probabilities to 1.12 × 10⁻¹⁶.

Only **six** chosen grasps matched the original assigned action. Those six reproduced all **1,515** historical GRASP command targets and readbacks. The other 36 images support a mock first command only. No success rate for a new controller can be inferred. [Decision receipts](invocations.json) · [Command audit](commands.json).

The [initial launcher](launch-01.source.txt) called the previous package's worker path and [failed before fitting](launch-01.log). The [replacement scope](fit-scope-02.json) retains the first scope and failed source. It corrected only the worker launch with the same data, recipe and budgets.

## RQ3 disposition

**KEEP.** This is an engineering recommendation. No autonomous repair decision was tested. Keep the continuous command baseline and this within-group control for future comparisons. Preserve the original four coordinates as a strong recovery control before claiming newly discovered information. Further tuning on Candidate B cannot establish a need for scene-sensitive action selection here.

The next decisive test is the [original-rack opportunity screen](../../REVISEWAM_2_2_6_IMPLEMENTATION_PLAN.md#experiments) after independent sensor-only reviewer and handoff qualification. The same rack must favor different grasps under visible pickup variation, consistently across parents and repeats. Preserve both free and flat2, all seven D1 actions, table controls, separate fit and assessment roles, and independent replication if eligible. RQ3 additionally requires the system itself to choose a repair against alternatives and KEEP, followed by held-out verification and retention.

### Reproduce

The first command verifies the signed evidence and independently recomputes the primary losses with Python and cryptography. The full check needs the lab environment, the original local archives, the frozen DINOv2 and actor weights and ignored I-06/I-07 caches including the journals. It repeats the registered computations without launching Isaac Sim. Signatures establish internal integrity under the host key and clock.

```bash
python -B handoff/check_v226_refinement.py
python -B handoff/check_v226_refinement.py --full
```

The verification rerun reproduced the fitted models, forecast hashes, scores and exports before an interruption during actor startup (process exit 143). A separate run of the identical actor verification completed all 42 decisions and 1,515 matching commands. The four evidence files also reproduced byte for byte. The regression run passed 268 tests and the later inspection and invalid-credit checks passed four more.
