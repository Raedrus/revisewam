# ReviseWAM · Selective grip revision passed the prospective test

**13 December 2026 · Isaac Sim · Promote gated retrieval for the six registered right-station conditions.** Retain frozen v3 as the fallback and explicit rollback. The [v1.30 architecture](../../REVISEWAM_ARCHITECTURE_MASTER.md#s21-36) and its original study remain unchanged.

[Plan](../../plans/revision-confirmation.md) · [Protocol lock](../../outputs/revision-confirmation-20261213-v1/precommit.json) · [Release decision](../../outputs/revision-confirmation-20261213-v1/closed.json) · [Manuscript draft](paper.md) · [Demonstration](live-demo.mp4) · [Inference ZIP](../../outputs/revision-confirmation-20261213-v1/sensor-policy.zip) · [Run and verify](../../training/revision_confirmation/README.md) · [Evidence index](SHA256SUMS)

The robot had practiced picking up a tab on level supports. It could later recognize similar starts from the two cameras, substitute a stored prediction of how the tab would sit in the fingers, and reconsider the same three grasp offsets against the current rack. This raised mean first-choice seating from **56.1% to 69.1%**. Across 36 paired draws the gain was **13.01 percentage points** with a **95% interval of 9.69 to 16.34 points**. Every seed retained all 317 protected successes.

The policy pays for this restraint. Always retrieving seated 11 more tabs overall and lost 26 protected wins at 4 mm. Three alternatives behind the same gate made exactly the same choices as gated retrieval. The experiment supports the decision to revise on some starts and leave v3 alone elsewhere. It does not establish that a three-neighbor average is necessary.

![First-choice seating and paired changes](comparison.png)

## What changed for the robot

The robot scored −12, +12 and +32 mm before contact. Each score multiplies the predicted probability of lift, predicted probability of arrival and predicted placement compatibility with the currently visible nest. Only the source of the four-dimensional grip forecast can change. The frozen grip reader R supplied labels from earlier pickup records. The placement scorer, fixture encoder, original G, transport predictor, DINOv2 and GRASP, CARRY and PLACE routines remained fixed. There was no weight update or learning during confirmation.

The [practice bank](../revision-adaptation-20261213/README.md) used 54 earlier rack-free pickups across six resets. Each offset has six practice entries and 24 historical entries. The decision compares the current frozen DINOv2 key to the six practice keys and the 72 historical keys. It retrieves if the closest practice example is strictly closer than every historical example and its squared distance is at most 0.02148059784368298. The three closest entries per offset supply the grip code. On all 66 accepted starts, the retrieved mass for every command came entirely from practice.

The threshold is reproducible from [12 previously acquired rack-present RGB pairs](../../outputs/revisewam-passive-20261213-v1/proof.json). **Calibration uses images of the target rack configurations.** Phase 3C also ran 36 rack-present pickup probes for its wider selector. None of their movement records, hand targets or outcomes was needed to compute this threshold. Earlier placement data supervised the original reader and scorer. No new placement labels trained the revision. This was one prospective test of a previously secondary arm. The earlier [three-way selector claim](../revision-selective-20261213/README.md) remains unsuccessful.

## Registered result

All conditions have 36 starts, three repeated menus per start and three separately reset actions per menu. Each row has 108 menus. Triples give seeds 0 / 1 / 2. The seeds share executions. “Any” counts menus with at least one seated action. “Measured” substitutes the actual future hand retrospectively. Neither is a deployable policy.

| Condition | Gate open / 36 | v3 | Gated retrieval | Always retrieve | Measured | Any |
|---|---:|---:|---:|---:|---:|---:|
| IO free | 0 | 108 | 108 | 108 | 108 | 108 |
| OI free | 0 | 108 | 108 | 108 | 108 | 108 |
| IO close · 0.8 mm | 0 | 55 | 55 | 55 | 55 | 67 |
| IO level · 16 mm | 32 | 5 / 0 / 0 | 45 | 50 | 50 | 50 |
| OI level · 16 mm | 34 | 47 / 44 / 44 | 86 | 88 | 88 | 96 |
| IO level · 4 mm | 0 | 46 | 46 | 50 | 46 | 76 |
| **Total** | **66 / 216** | **369 / 361 / 361** | **448** | **459** | **455** | **505** |

IO and OI reverse guide offsets of 24/35 and 35/24 mm. Free starts have no stop or pads. Close uses a 0.8 mm stop without pads. The 16 and 4 mm conditions use two level pads. The policy received no guide, gap, pad or condition identifier.

| Registered criterion | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| Net additional seats ≥ 36 | 79 | 87 | 87 |
| Seats above best fixed command | 173 | 173 | 173 |
| Draws improved ≥ 23 | 28 | 29 | 29 |
| Protected v3 losses = 0 | 0 | 0 | 0 |
| Protected wins saved vs always retrieving ≥ 1 | 26 | 26 | 26 |
| IO 16 mm net positive and ≥ 9 helpful +32 → +12 draws | +40 on 18 | +45 on 21 | +45 on 21 |
| OI 16 mm net positive and ≥ 9 helpful +12 → −12 draws | +39 on 21 | +42 on 22 | +42 on 22 |
| Paired interval excludes zero in the positive direction | Across seeds | Lower bound +9.69 pp | Across seeds |

Each layout entry gives the net change across the layout and the count of draws where the specified switch helped. The paired gains / losses / ties across all menus were **86 / 7 / 555** in seed 0 and **94 / 7 / 547** in each other seed. All seven losses were at OI 16 mm. The candidate made identical first choices across seeds on 216/216 starts. The primary interval uses the sample SD of 36 within-draw, seed-averaged effects and 35 degrees of freedom. No additional draws, exclusions or replacement policies were used.

## What the controls resolve

| Policy | Seats out of 648, seeds 0 / 1 / 2 | Interpretation |
|---|---:|---|
| Gated retrieval | **448 / 448 / 448** | Selected before collection |
| Gated practice mean | 448 / 448 / 448 | All choices identical to the candidate |
| Gated historical forecast reuse | 448 / 448 / 448 | Same choices. The matching process still uses practice codes |
| Gated practice-only ridge | 448 / 448 / 448 | Same choices. No new fitting here |
| Gated ridge with historical replay | 423 / 448 / 448 | Seed 0 trails by 25 seats |
| Always retrieve | 459 / 459 / 459 | More seats, with 26 protected losses |
| Historical retrieval only | 430 / 448 / 448 | Different choices even when totals match |
| Rack-free leave-one-out gate | 436 / 436 / 436 | Radius 0.01947149, accepts 57 starts |
| Prespecified 7/6 scaling | 449 / 449 / 449 | Radius 0.02271674, accepts 68 starts. Remains a control |
| Fixed −12 / +12 / +32 mm | 196 / 275 / 101 by **command** | Same for every seed |
| Structured student | 370 / 361 / 427 | Historical comparison with differing data budgets |
| Direct student | 196 / 196 / 196 | Historical comparison |
| Direct with auxiliary grip loss | 275 / 451 / 407 | Historical comparison |

The practice-only ridge recovers the first seed when paired with the gate. Removing replay also alters effective regularization. This comparison cannot isolate a single causal explanation. The leave-one-out alternatives used no rack images for the radius calculation, although the scaling idea arose during development. Neither has a coverage guarantee. The 449-seat control cannot replace the locked candidate. See [all 22 arms plus measured hands](totals.csv) and [head-to-head contrasts](contrasts.csv).

## Where it still fails

All 1,944 actions lifted and arrived. The controller withheld release on 1,010 vertical stalls. Of 934 releases, 572 seated, 48 partially seated and 314 otherwise failed. These counts describe the full executed action set. In first, second and third execution position there were respectively 189, 193 and 190 seats from 648 attempts each. Each command occupied each position once at every start.

Of the selected policy's 200 misses, 143 had no winning alternative. The 57 avoidable misses split into IO 4 mm (30), IO close (12), OI 16 mm (10) and IO 16 mm (5). On the 4 mm preparation the gate preserves v3's +32 choices. Always retrieving selects +12, gaining 30 and losing 26. The measured-hand replay also scores only 46 there. Better prediction of the same code alone cannot guarantee the correct choice. In the earlier 10 mm challenge the downstream model also failed. That preparation was outside this sample.

**RQ3 remains partly open.** The robot determined when to apply a human-selected forecast substitution. The experiment has no mechanism that autonomously chooses among repairing fixture understanding, revising a forecast and adding a new measurement. A future study would need to distinguish these possibilities on separate development material. This cohort is closed.

## Integrity and deviations

The [precommit](../../outputs/revision-confirmation-20261213-v1/precommit.json) binds the 36 draws and 208 source and evidence digests. The [independent audit](independent.json) reproduced all eight gates, 1,944 terminal verdicts, 44,712 policy-menu records and 483 totals. The [second geometry implementation](crosscheck.json) reproduced all verdicts with maximum corner error below 0.000000001 mm. The original draw rates matched the independent calculation exactly.

- **Inference.** Only initial workspace RGB, wrist RGB and nine measured joints enter the endpoint. Calibrated camera conventions, known stations, kinematics and the public command set are fixed priors. Simulation state sets up scenes, checks physical integrity and scores outcomes. Current arrival hands, step-90 traces and terminal outcomes never enter the choice. The [role and endpoint audit](integrity.json) found zero overlaps of paired crops across the checked roles. All 14,256 pre-contact seed-by-arm rankings replayed before movement. Every initial localization used the same sealed images as its decision. Later motor feedback remained live. The [sensor replay](sensors.csv) recovered 504,713 GRASP, 222,220 CARRY and 422,643 PLACE commands. The [score replay](boundary.json) independently reconstructed 1,944 original and 5,832 retrospective scores before grades were read.
- **Execution interruptions.** The [custody record](custody.json) includes all four incidents. During passive capture a controller exited with status 143 after 22 sealed starts. The next start already had both images, crop, encoders and complete geometry bytes. A separate process finished publication on exactly those bytes. The following setup had no image. At zero-based index 212 an angle check stopped setup before an image was taken. During execution a worker stalled at index 113 after reserving empty directories, before the first reset image could return and before GRASP could run. A second stalled at index 143 before setup wrote anything. Both were stopped with preserved witnesses and logs. Only untouched actions continued, with one worker for the final 72 starts. The original decision seal and all completed receipts were retained. No physical action was repeated.
- **Rotation readback.** At the last draw's 0.029° yaw, the USD matrix gave a heading error of 0.00018439 radians, exceeding the original 0.0001 check. The [supplemental setup readback](heading.json) preserves that matrix and verifies the stored quaternion directly for the last four affected starts. The matrix matches reconstruction from the rounded scalar. The normalized quaternion agrees with the scheduled yaw within 8.46 × 10⁻¹² radians. The check changed before ranking. No transform was edited. Both readings matched between capture and execution. This is an instrumentation deviation and does not establish the renderer's internal numeric precision.
- **Numerical replay.** A supplemental dot-product check differed from the deployed compensated sum on four of 3,888 measured-code vectors by one float32 step, at most 3.73 × 10⁻⁹. The original check and [log](../../outputs/revision-confirmation-20261213-v1/initial-integrity.log) are retained. [Exact rational summation](rounding.json) of the rounded products recovered all issued codes with exact equality. All 5,832 donor sets and 1,296 candidate and rollback vectors agreed. No rank, score, action or gate changed.
- **Demonstration.** A centered unscored engineering recording stopped at the demo-only settling wrapper due to an omitted finger command. The [incident](demo-incident.json) is preserved. The separate corrected +0.5 mm example has 354 synchronized frames and [706 verified commands](demo-check.json). It illustrates +12 mm versus v3’s +32 mm. The observer view is display only. Neither demo was scored. The [isolated package check](portable.json) reproduced six complete score records from this ungraded sensor packet.

## Evidence for independent analysis

[Attempts and ordering](attempts.csv) · [All menu decisions](menus.csv) · [Paired draws](draws.csv) · [Per-condition records](conditions.csv) · [Neighbor identities and distances](support.csv) · [Sealed summary](summary.json) · [Score-level data](score-replay.csv) · [332 preflight tests](preflight.txt) · [14 additional tests](custody-tests.txt)

The simulation used a shared initial localization per start. This controls recapture noise but limits the inference to that observation protocol. The scope covers fresh resets on the six familiar right-station conditions. It excludes new clearance interpolation, physical robots, a unique learning-algorithm claim and automatic discovery of new representations. The separate release manifest only governs the standalone demonstration. Earlier deployments and weights are unchanged.
