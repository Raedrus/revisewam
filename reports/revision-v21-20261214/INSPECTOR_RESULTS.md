# Can RGB tell a flush seat from a slight perch?

The new and original reviewers watched exactly the same robot executions. Each issued an image decision before the external scorer evaluated the sealed measurement. An improvement here changes which failures the robot could learn from. No reviewer affected these actions. The [method and data audit](INSPECTOR_METHOD.md) describe the dedicated training splits and the [training boundary](TRAINING_BOUNDARY.md) explains the later freeze.

## Preserve the original result

The [earlier 96-start transfer test](REVIEW.md) remains the primary result for the original convolutional reviewer. It missed all 64 seated objects, with 59 negative calls and five abstentions. The remaining 32 closed-gripper cases produced false positive image calls, all blocked by the motor checks. This comparison had no confirmed clear geometric miss. None of those 96 starts went into a new fit.

## First paired comparison on the ordinary racks

The [new 128-start allocation](contrast-assignments.json) included four independent reset parents with both layouts, both pickup setups, repeated attempts and four horizontal intents. The records contain 99 settled packets, 59 eligible releases, 32 actual seats and 27 actual misses after clearance. The other 40 withdrawals never confirmed an opening. The controller stopped before PLACE on 29 further attempts. Every reviewer saw all 99 available packets.

| Frozen instrument | Seats found | Missed / unknown seats | Clear misses rejected | False seats on 40 withheld openings | Task credits / 128 |
|---|---:|---:|---:|---:|---:|
| Original CNN | 0/32 | 30 / 2 | 27/27 | 40 | 0 |
| Local contours, original blind image labels | 32/32 | 0 / 0 | 27/27 | 0 | 32 |
| A1, contours and initial inspector supervision | 32/32 | 0 / 0 | 27/27 | 0 | 32 |

Both local models agreed with all 99 object verdicts. This panel establishes the benefit of a different image representation within these conditions. It provides **no incremental accuracy evidence for privileged initial supervision**. A separate [test of the original CNN](context-transfer.json) retained orange regions and an eight-pixel border and replaced the rest with the empty-rack reference. It recovered 32/32 positive calls. A 24-pixel border recovered 29/32. These artificial inputs help explain context sensitivity. They did not change motor actions.

A1's average absolute error on the highest bottom corner was 0.247 mm over the 59 eligible measurements. **None of the 27 clear misses was an isolated slight perch.** All 32 seats occurred with a free pickup. Twenty-six of the clear misses occurred on supported pickups. An easy visual cue correlated with that setup could explain the results. This is why the matched-pose comparison below matters.

[Locked predictions](inspector-predictions.json) · [Motor and blind decisions](contrast-sensor.json) · [External answers and paired counts](inspector-external.json) · [Action contrast](CONTRAST.md)

## Matched-pose experiment

The new fit used 32 independent groups, each with six controlled resting heights at a common gripper pose. The fixed physical inspector measured **96 seats and 96 laterally fitting slight perches** with clear grippers. The [frozen training record](inspector-matched-fit.json) includes leave-group-out numbers for development. All results below use held-out groups.

A slight perch must be stationary, keyed, laterally fitting and have a highest bottom corner above 1.5 and at most 4.5 mm. The camera comparison uses a physical support insert to vary that height. Two outcomes count as a matched pair only within the same reset, with both tool tips within 1 mm of each other and both jaw gaps within 1 mm. Pair counts may reuse a case. Parent counts identify the independent units. Staged examples carry zero motor credit.

### Staged challenge

All 128 new camera observations formed 32 independent pose groups, 16 per rack. The 64 positive and 64 negative labels below are actual measurements. The arm pose and jaw opening were identical within each group.

| Frozen model | Accepted / 128 | Seats found / 64 | Perches falsely called seats / 64 | Perches rejected / 64 | Pairs both correct / 128 |
|---|---:|---:|---:|---:|---:|
| Original CNN | 89 | 3 | 0 | 57 | 6 |
| Earlier visual-label contours | 102 | 64 | 37 | 1 | 2 |
| A1 inspector | 31 | 30 | 0 | 1 | 0 |
| A2 binary only | 127 | 63 | 0 | 64 | 126 |
| A2 binary and measured clearances | 127 | 63 | 0 | 64 | 126 |
| A2 oblique features | 124 | 60 | 0 | 64 | 120 |
| A2 overhead features | 117 | 49 | 1 | 61 | 92 |

The two-camera numerical arm recognized 31/32 IO seats and 32/32 OI seats. It abstained on one IO seat, so two comparisons were unresolved. It rejected all 32 perches on each rack. The whole-parent 95% bootstrap intervals are 97.7–100% for coverage and 95.3–100% for seat detection. The [independent optical template check](inspector_challenge-independent.json) also saw every positive but accepted 23 perches and abstained on 41. The check itself has poor resolution here.

[Staged prediction lock](inspector_challenge-predictions.json) · [Sensor records](inspector_challenge-sensor.json) · [Grading and intervals](inspector_challenge-external.json)

### Executed challenge

**64 physical successes and 64 physical failures.** These were real simulated attempts with unmodified learned GRASP, CARRY, P1 PLACE and the original handoff. All 128 had confirmed opening and a clear withdrawal. They were executed in the controlled insert environment. The count of physical successes is independent of which reviewer watched. Each rack contributed 32 seats and 32 slight perches across 16 independent reset parents.

| Frozen model | Found / 64 | Missed seats | Unknown seats | Rejected / 64 perches | False seats | Unknown perches | Matched pairs both correct / 115 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original CNN | 0 | 64 | 0 | 64 | 0 | 0 | 0 |
| Earlier visual-label contours | 64 | 0 | 0 | 0 | 57 | 7 | 0 |
| A1 inspector | 32 | 0 | 32 | 0 | 0 | 64 | 0 |
| A2 binary only | 64 | 0 | 0 | 64 | 0 | 0 | 115 |
| A2 binary and measured clearances | 64 | 0 | 0 | 64 | 0 | 0 | 115 |
| A2 oblique features | 64 | 0 | 0 | 64 | 0 | 0 | 115 |
| A2 overhead features | 63 | 0 | 1 | 49 | 5 | 10 | 85 |

All 128 camera decisions from the two-camera A2 models were correct. Among the 128 possible within-parent cross-class comparisons, 115 met the match rule across all 32 parents. Maximum tip distance was 0.999 mm, maximum gap difference 0.00021 mm. The other 13 comparisons are outside that tolerance. All individual attempts remain in the totals. The [independent template check](inspector_execution-independent.json) called 32 perches seated and 32 unknown. Its errors show why the physical cross-check matters.

The [independent playback check](inspector-film-replay.json) reproduced 4,781 complete policy outputs on the eight filmed attempts from the sealed sensor streams. GRASP contributed 2,017 decisions, CARRY 940 and PLACE 1,824. The [worker](../../training/revision_v21/motor_worker.py) had no scene, teacher or evaluator source in its package. Each recorded actuator dispatch also matched the guarded output, with zero overrides. This verifies the controller's origin. The experiment supplied the centered goal and the order of invocation.

With no observed error, whole-parent resampling returns a degenerate interval. For perspective, zero parents with any false seat among 32 independent parents gives a one-sided 95% upper bound of 8.94% on that parent-level event under identical independent sampling. The 115 comparisons are correlated. No population safety claim follows.

[Executed predictions](inspector_execution-predictions.json) · [Sensor-only credits](inspector_execution-sensor.json) · [External comparison](inspector_execution-external.json) · [Video](inspector-comparison.mp4) · [Video chapter and source receipt](inspector-video.json)

![Recorded camera pairs from the first IO group, showing the different physical outcomes](inspector-executed.png)

### What learned the distinction?

**The strongest evidence is for matched examples that isolate height.** A1's broad training set and the original visual-only data had no such cases. The A2 binary model and the A2 numerical model gave identical categorical decisions on the two panels above. Both were trained with the original inspector's binary labels. This comparison estimates what adding the numerical clearance targets changed. It does not establish that only simulator supervision could work. A matched set graded independently by people was unavailable.

The oblique camera carried much more height information than overhead alone. The two-view model further reduced height error. Mean absolute errors below are for the estimated highest bottom corner on supported inputs only.

| Regression features | Staged, mm | Executed, mm |
|---|---:|---:|
| Overhead | 0.393 on 128 | 0.346 on 128 |
| Oblique | 0.162 on 126 | 0.149 on 128 |
| Both | 0.036 on 127 | 0.024 on 128 |

The single-view ablations restrict regression features. All arms share the four-image input integrity checks, and outside numerical support a shared broad image classifier can reject a gross miss. These are errors relative to this simulator's floor under fixed rendering and calibration. They do not certify real-camera precision.

### What in the pictures mattered?

A [post-hoc diagnostic](reviewer-dependence.json) reproduced the original 128 executed outputs before perturbing the images. It never loaded a grade or updated a model.

- Replacing the two empty images with a sibling's references left all calls unchanged. Retaining only the largest orange component on a neutral background also preserved all 128 decisions. Removing that component removed all 64 positive calls. The fixed foreground extractor deliberately discards most context. This diagnostic cannot exclude rendering effects on the contour itself.
- Translating the empty and settled images of one camera by one pixel in each of four directions changed no calls, separately for each camera. Moving both camera pairs together moved seven seats to unknown for an upward shift and 26 misses to unknown for a downward shift. No negative turned positive. The 512 transformed presentations are repeated sensitivity checks on 128 recorded attempts.
- The executed positives measured up to 0.9503 mm, the negatives from 2.0500 to 3.2834 mm. Threshold behavior near 1.5 mm remains unresolved by the perfect score. The [separate resolution test](../../plans/revision-v21-boundary.json) fixes the model and narrows the physical spacing.

No result here authorizes automatic revision. The controlled support, nominal color and fixed camera calibration distinguish these tests from naturally occurring contact errors and other sensor setups.

## Near the actual threshold

The subsequent [64-execution stress test](RESOLUTION.md) put both sides much closer to 1.5 mm. With the original thresholds the clearance reviewer abstained on 13 attempts and made 51 correct calls. It resolved none of the seven matched pairs within 0.10 mm of the boundary. The independent blind template check accepted every perch. Any claim about a qualified reviewer must specify its support and how unknowns are handled.
