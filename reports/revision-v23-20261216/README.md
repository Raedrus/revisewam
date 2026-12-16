# ReviseWAM 2.3 C0 · The feeder moved the grip, but no tested grasp recovered seating

16 December 2026 · [Explore all 168 attempts](inspect.html) · [Watch the 3 min 53 s replay](paired-replay.mp4) · [Design](../../REVISEWAM_2_3_CARRIER_DESIGN.md) · [Protocol](../../plans/revision-v23-carrier.json) · [Reproduce](REPLAY.md)

**Decision — KEEP the frozen system and close this opportunity screen.** Both feeder stops changed the grip. Neither produced a single confirmed seat in 112 first attempts. With the feeder open, the carrier opening alone explained every repeatable win. The new task therefore gives no evidence that revising a grip forecast would improve grasp selection. No training, deployment, family qualification or autonomous repair occurred.

**Watch the first nine seconds.** Setup 1, west opening, −12 mm offset and 13 mm height. Both open-feeder attempts seated. Both 16 mm attempts opened and withdrew, but the tab was outside the seat and did not sit flush. Both 4 mm attempts stopped at the handoff. The same command illustrates three distinct outcomes. The footage comes from the original recorded views.

## All assigned trials

| Feeder | Assigned | Lifted | Unknown handoff | Admitted to PLACE | Opened | Withdrew clear | Independently seated |
|---|---:|---:|---:|---:|---:|---:|---:|
| Open | 56 | 56 | 0 | 56 | 16 | 15 | **14** |
| 16 mm gap | 56 | 48 | 31 | 17 | 5 | 5 | **0** |
| 4 mm gap | 56 | 39 | 23 | 16 | 4 | 3 | **0** |
| **Total** | **168** | **143** | **54** | **89** | **25** | **23** | **14** |

The host assigned seven interventions twice on each carrier, feeder and setup combination. Each execution began with new sensor observations. The learned BC05 GRASP and CARRY policies and P1 PLACE policy produced the motion under their existing bounds. The skill sequence was fixed. The world model received **no credit for choosing a grasp, choosing a skill or revising itself**. There were only **two independent starting setups**. There were no interruptions or replacement simulations.

All four 42-attempt blocks passed the registered matching check across 861 pairs each. The worst observed XY difference was 0.626 mm, the largest orientation difference was 0.440°, and the initial joint difference was zero. Both setups seated 7/84 times. All seats were on the open feeder.

### Which grasps actually worked?

Each entry is an independently scored seat count out of four assignments, including both takes on both setups. The scoring process ran after the sensor verdict. A stopped trial has no completion credit. That tells us nothing about what PLACE would have achieved had the robot continued.

| Offset / height in mm | West open | West 16 | West 4 | East open | East 16 | East 4 |
|---|---:|---:|---:|---:|---:|---:|
| −12 / 13 | **4** | 0 | 0 | 0 | 0 | 0 |
| 0 / 13 | 1 | 0 | 0 | 1 | 0 | 0 |
| +12 / 13 | 0 | 0 | 0 | **4** | 0 | 0 |
| +12 / 17 | 0 | 0 | 0 | **4** | 0 | 0 |
| +22 / 13 | 0 | 0 | 0 | 0 | 0 | 0 |
| +32 / 13 | 0 | 0 | 0 | 0 | 0 | 0 |
| +32 / 17 | 0 | 0 | 0 | 0 | 0 | 0 |

[Assignment order](assignments.json) · [Sensor evidence](sensor-results.json) · [Independent scores](external-scores.json)

### Was a change of grasp necessary?

The unit here is a **menu** of seven commands on one setup, carrier and feeder. Each command must win twice. Maximum possible coverage gives simple rules the benefit of unresolved observations. These are descriptions of the observed panel, with the design factors disclosed only to the audit.

| Rule | Confirmed clear menus / 12 | Possible clear menus / 12 | Confirmed seated menus / 12 |
|---|---:|---:|---:|
| One command | 4 | 8 | 2 |
| Carrier only | 7 | 10 | 4 |
| Feeder only | 4 | 10 | 2 |
| Carrier and fence present | 7 | 12 | 4 |
| Carrier and exact feeder | 7 | 12 | 4 |
| Hindsight, separate choice per menu | **7** | — | **4** |

No action pair exchanged repeatable wins and losses in either direction, even on a single setup. That holds for open versus 16 mm, open versus 4 mm and 16 versus 4 mm, for both endpoints and for the historical four-offset subset. The 84 sensor repeat pairs contained 10 double wins, 39 double losses, 3 splits and 32 unresolved pairs. The independent audit found 6 double wins, 76 double losses and 2 splits. Eight entire menus had no successful execution.

Only the pre-motion match passed the five registered checks. Sensor coverage was incomplete. The primary contrast lacked a grip-mediated reversal. Confirmed hindsight did not exceed either the carrier-only upper bound by 15 percentage points or the full table by any positive amount. A different ranking cannot recover a success missing from the recorded menu.

## What the robot sensed

### The grip really moved

Compare the same grasp on the same setup and carrier, requiring both takes under each feeder to have accepted arrivals and usable optical estimates. Only 7 of 28 such groups were complete for open versus 16 mm. The longitudinal tab position shifted in the same direction in all seven, with a median shift of **7.63 mm** and range 6.71–8.62 mm. All seven retained ≥1 mm separation after expanding the repeat ranges by local optical sensitivity. For −12 / 13 this held on both setups at both stations. The secondary open versus 4 mm comparison had six complete groups with median shift 20.50 mm. These numbers describe the observable subset.

### The handoff failed for two different reasons

Of the 25 failures before a completed lift, ten failed the lift check, eight reached the lift timeout and seven hit the motion limit. Of 143 completed carries, 54 had unresolved handoffs. Every unresolved handoff came from a fenced pickup. The measured finger gaps at those 54 arrivals spanned 22.77–23.27 mm. This is consistent with a grip, though finger spacing alone cannot certify one.

The [frozen wrist check](../../training/revision_v2/handoff.py) fits a horizontal tab to the visible image extent. One unresolved view touched the image edge. On the other 53 it inferred a vertical offset below the −20 mm admissible limit. The median inferred offset was −27.29 mm.

**Post hoc diagnostic.** A separate [optical fit](../../training/revision_v21/hold_reference.py) used wrist and oblique images with a held-out workspace projection check. It never entered control. The fit resolved 53 of 54 unknown handoffs. Of those, 28 were inside the existing joint and 10 mm position limits, 24 were outside, and one was too close to tell under the local sensitivity check. These estimates have no independent possession labels. They neither qualify a replacement nor convert any stop into a successful handoff.

| Camera-based check | Accepted handoffs | Unknown handoffs |
|---|---:|---:|
| Multi-view measurement available | 65/89 | 53/54 |
| Median absolute tab pitch | 1.46° | 8.15° |
| Median estimated horizontal error at the destination | 2.03 mm | 9.15 mm |
| Median difference of wrist-inferred and multi-view vertical estimates | −1.15 mm | −13.92 mm |

On the 53 measurable unknowns, projecting a nominal box at its measured tilt reproduced 47 below-range readings. Flattening the same box reproduced one. Reversing the pitch reproduced none. The mean absolute disagreement with the original wrist estimate was 1.01, 17.44 and 28.28 mm respectively. This is a camera-geometry sensitivity check. It shares wrist pixels with the original estimator, assumes zero roll, ignores bevels and occlusion, and was performed after the disposition. It does not demonstrate what would happen after changing the gate.

[Per-attempt wrist checks](handoff-audit.json) · [Arrival alignment](optical-alignment.json) · [Projection check](pitch-check.json)

### Opening was insufficient

Of 89 entries into PLACE, 64 never requested opening, including two withdrawal-limit aborts. Two more opened without sustaining clear withdrawal. Among the 23 clear withdrawals, nine independently failed **both** footprint fit and bottom flush. Eight of those nine occurred with a fence. The independent score gives no credit on 81 stops and grades 87 completed withdrawal sequences after settlement.

The frozen RGB reviewer called 15 seats, 71 misses and one unknown among those 87. It called all 14 scored seats correctly. Its one false seat, trial 112, failed gripper clearance. The measured final gap was 4.04 mm. That attempt also failed the separate sensor withdrawal requirement. Every fenced clear miss received a raw RGB miss call. These correlated trials cannot qualify the reviewer.

## Did the previous forecast improvement transfer?

The two I-09 training distributions, four reader spaces, three seeds and 18 arms remained frozen. The reset-only pipeline produced 1,176 candidate arguments across 168 starts before the factual arrival readout. Errors below are mean squared errors in the corresponding reader coordinates, averaged equally across the two setups. The change rows require an observed hand at both ends. Missing handoffs reduce coverage.

| Balanced training | Usable comparisons | Command only | Mean per command | Visual difference model |
|---|---:|---:|---:|---:|
| Factual arrival | 89 | 0.120031 | 0.108338 | 0.119676 |
| **Open → 16 mm** | **17** | **0.141281** | **0.141281** | **0.141923** |
| Open → 4 mm | 16 | 0.254362 | 0.254362 | 0.255418 |
| 16 → 4 mm | 10 | 0.182814 | 0.182814 | 0.183390 |

The I-09 height-difference model (`diff_Z`) had 0.45% higher error on the primary change comparison than either command baseline. Its factual error was 0.30% lower than the neural command-only predictor and 10.46% higher than the empirical mean. Under the old release scorer, `diff_Z` and the neural command baseline both ranked −12 / 13 first on 168/168 starts. These rankings were offline, never dispatched and unqualified on the carrier. Complete arm comparisons are in the [viewer](inspect.html) and [diagnostic record](sensor-results.json).

## Execution and evidence boundary

The [actor replay](motors.json) reconstructed 75,407 frozen proposals exactly. The guards stopped 9 proposals. The remaining 75,398 applied commands comprised 43,068 GRASP, 16,073 CARRY and 16,257 PLACE commands. A further 3,915 unchanged settlement holds bring the verified drive total to 79,313. There were 25,600 camera exposures. Although median policy time was 1.53 ms, 13,876 of 75,230 measured consecutive drive intervals exceeded 33.33 ms. This offline verification does not establish sustained real-time performance.

The [allocation](v23-carrier-allocation.json) was signed before motion. The [readout implementation](readout.json) was signed during collection before outcomes were analyzed. The initial views, forecasts, rankings, hand observations, motor verification and sensor disposition were locked in sequence. The physical audit ran afterward. A second pass reproduced the starting packets, forecast bytes, release rankings, observed hands and sensor analysis. The first offline motor verification process was interrupted after 98 records. The complete verification restarted at record one from the same sealed data. No trial was rerun. The independent source and score reconstruction also passed.

## What this changes for RQ3

Keep C0 as a failure case. The older I-10 center grasp solved all menus. The new feeder produced a genuine longitudinal change, but the entire tested action set failed to rescue either fenced condition. No evidence here distinguishes a superior autonomous repair. The nominal grip forecast, the handoff measurement and downstream placement are separate issues.

The next defensible step is a **separate sensor-only comparison of handoff observability**. Use disjoint, eligible recordings to test whether ordinary wrist and workspace RGB plus joint history can separate a tilted but aligned hold from one outside the existing position limits. Hide the extra optical camera from inference. Preserve the original guard and compare against it offline. Report both recovered aligned cases and newly accepted invalid cases. This test cannot earn seating credit. Do not lower the cutoff or reopen a motor refit on these trials. The 33 fenced arrivals already accepted with zero seats are a reason to demand evidence of a real alternative before any planning or revision campaign.

The [capacity study](CAPACITY.md) treats 85% as conditional statistical power. It found 2,006 prospective geometric positions outside the old envelope. None was enrolled. There is no measured 85% probability of reaching RQ3 or publishing a conference paper.

**Retired evidence.** Both setups remain outside training, model selection, calibration and future verification. D1, D2, M4, Phase E and M5 remain unopened. Simulator state was confined to independent scoring and contradiction checks. No result changed a controller, forecasting weight, action menu, admission rule or repair decision.
