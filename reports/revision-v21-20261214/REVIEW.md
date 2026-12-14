# Can the robot recognize a seated tab from images?

**Both staged families passed.** This is a test of the reviewer. Each example was set up separately without a learned placement. Transfer to actual clear withdrawals requires its own test.

For each scene the instrument receives four ordinary RGB images. It compares the empty fixture with the settled fixture from the near and workspace cameras. A shared convolutional stem combines RGB, edge and image-validity evidence. The output is seated, missed or unknown. Jaw state is handled separately by the common event reducer.

We allocated 120 independent resets across the two layouts before collecting images. After the first 22 captures the simulator was stopped between assignments during a memory shortage. All 22 were verified before continuing the remaining 98. No setup class supplied a target. I made the first visual reads from randomly ordered paired crops, without motion, scene identity, setup, predictions or physical verdicts. A separate outline matcher used earlier visual examples and [agreed on 24/24 previous reference pairs](reference-check.json). The two reads share sensors. A disagreement, occlusion or uncertain second read gives an unknown reference.

| Role | Images paired by scene | Seat references | Miss references | Unknown | Reader disagreements |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fit | 48 | 16 | 24 | 8 | 4 |
| Calibrate | 24 | 8 | 12 | 4 | 2 |
| Challenge | 48 | 16 | 24 | 8 | 4 |

[Three fits](review-fit.json) used 800 updates per seed, with 119,023 trainable parameters each. The [calibration split](review-calibration.json) selected 0.50 from the frozen list. We [locked all 48 predictions](review-predictions.json) before reading the challenge images.

| Challenge | Settled | Accepted | Jointly known | Agreed | False seats / misses | False seats / seat calls | Missed seats / seats |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| IO | 24/24 | 20/24 | 20/24 | 20/20 | 0/12 | 0/8 | 0/8 |
| OI | 24/24 | 20/24 | 20/24 | 20/20 | 0/12 | 0/8 | 0/8 |

Each layout has 83.3% joint coverage (95% Wilson interval 64.1–93.3%) and 100% agreement on readable cases (83.9–100%). With only 12 adjudicated negatives per layout the Wilson upper limit for the false-seat fraction per miss is 24.2%. Unknowns comprised four obscured pairs and four empty stations. The first visual reader saw the empty stations as misses. The second reader withheld judgment on them. All four remained unknown. The accepted negatives include 4 each of off-axis, side in dim light, edge, tilted, lateral and end-displaced setups.

![Unmodified third challenge panel with near and overhead views](review-pairs.png)

Example pairs 17, 19 and 24 are seated. Pair 18 shows an empty rack and 20 is obscured. Both were unknown to the learned reviewer. Pairs 21–23 are misses.

After closure the independent object checks agreed on all 40 accepted calls. One additional physical seat and seven misses were among abstentions. These checks carry no action, reward, calibration or training credit. A [separate frozen process](review-isolation.json) replayed the predictions one pair at a time with just four RGB frames per request. All calls matched. The maximum probability difference from batched inference was 0.0000163.

[Protocol](../../plans/revision-v21-review.json) · [Challenge and uncertainty](review-challenge.json) · [Post-decision audit](review-external.json) · [Interruption receipt](review-host-pause.json)

## Independent live transfer failed on both racks

The [96 locked decisions](live-review-locked.json) came from 32 new reset parents, 16 per layout, with three assigned offsets each. The learned actor bundle, legacy handoff, motions, visual reviewer and threshold were frozen. I read each anonymized two-camera pair after predictions closed. A separate optical outline comparison used historical examples. The two reads agreed on all 96 appearances. The physical evaluator agreed on all 96 after the sensor grade closed.

| Layout | Settled / starts | Accepted images / starts | Eligible open and clear | Eligible accepted | Misses called on real seats | Unknown on real seats | False raw seat calls on withheld releases | Physical seats |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| IO | 48/48 | 43/48 | 32 | 27 | 27 | 5 | 16 | 32 |
| OI | 48/48 | 48/48 | 32 | 32 | 32 | 0 | 16 | 32 |

There were 64 physically correct placements and **zero** positive task labels from the new reviewer. Its standalone image classification called all 32 withheld releases seats. The robot still held the tab and the rack was empty. The actuator check blocked every such credit. All 59 accepted calls on eligible seats were wrong. The other five eligible calls were unknown. The legacy image classifier agreed on the task outcome here, but gave a false seat on a different [playback control](CONTROLS.md).

All eligible withdrawals seated. With no eligible geometric misses, this panel cannot estimate the false-seat rate among true clear-gripper misses. It fails both agreement and class-coverage requirements. Withheld releases count against seating performance and contribute no hypothetical placement label. Neither the independent visual references nor simulator grades were supplied to the learning system as replacement feedback.

The centered offset seated on all 32 parents. The +12 mm command seated on every IO parent, the −12 mm command on every OI parent. The opposite signs never seated. These 96 trials measure fixed-order execution at assigned intents and reviewer reliability. They provide no planning gain over center. The [new reviewer](live_review_qualify.json) has no authority for subsequent labels. The [post-decision physical score](live_review_qualify-external.json) is a separate measure of what the robot achieved.
