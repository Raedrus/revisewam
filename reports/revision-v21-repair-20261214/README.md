# ReviseWAM 2.1 · Seven-grasp motor and partial visibility repairs

**Decision — keep both candidates in development.** The CARRY correction recovered some valid arrivals but lost pre-opening alignment. Fitting the visible portion of the tab passed the controlled occlusion screen. It lacks absolute pose verification on actual housing clips. Neither candidate was promoted. M2 remains partial. No autonomous repair, task planning or confirmation result is claimed.

[Method, sensor permissions and training evidence](METHOD.md) · [Registered criteria](../../plans/revision-v21-repair-method.json) · [Readout](../../plans/revision-v21-repair-readout.json) · [Decisions and measurements](decision.json)

## CARRY on fresh starts

The 168 comparison starts form 56 matched triples under the same physics, policy weights outside the CARRY endpoint, and entry and motion limits. All reset matches passed. Eight fresh reset groups each supplied seven intents in each arm. Four groups used free pickups, four used the level support. Only two groups support each layout-specific result within one pickup condition.

| All 56 starts per method | Arrival-only prior | Previous pre-opening correction | Local correction |
|---|---:|---:|---:|
| Declined at 12 mm adjustment limit | 0 | 12 | 8 |
| Reached CARRY end | 56 | 44 | 48 |
| Optically valid arrivals | **40** | 32 | 35 |
| Optically invalid arrivals | 4 | 0 | 1 |
| Arrival pose unresolved | 12 | 12 | 12 |
| Legacy entry check authorized a PLACE prefix | 38 | 36 | 37 |
| Measurable pre-opening exposures | 19 | 18 | 16 |

On supported pickups the new adjustment produced 19/28 valid arrivals, compared with 16/28 previously and 24/28 for the arrival-only prior. Against the previous adjustment there were four gains and one loss. Gains exceeded losses on each layout. The change was +10.7 percentage points in these four supported groups. A descriptive whole-group bootstrap interval is +3.6 to +14.3 points. Against the prior there were zero gains and five losses. The local rule retained all previously verified free and centered arrivals, yet the legacy entry check stopped two of its eight centered starts. Both were on supported OI. Preserving a valid pose does not ensure that the installed check will let PLACE proceed.

| Mean absolute optical X error on common observations | Triples | Arrival-only prior | Previous | Local |
|---|---:|---:|---:|---:|
| Supported, arrival | 14 | 2.462 mm | 0.883 mm | 1.143 mm |
| Supported, pre-opening | 4 | 1.413 mm | **0.124 mm** | 0.517 mm |
| Free, arrival | 16 | 0.928 mm | 1.004 mm | 0.837 mm |
| Free, pre-opening | 10 | 0.784 mm | 0.763 mm | 0.599 mm |

**The motor screen failed.** Supported pre-opening error had to improve over the prior and remain no worse than the previous rule. The local version missed the second condition on both racks. Only two complete pre-opening triples per supported rack were available. The pooled result over 14 free and supported triples, 0.576 mm versus 0.580 mm previously, would hide this failure.

The [same-image replay](motor-locked.json) applied every formula to each of 168 lift images. The arrival-only rule would exceed the limit 3 times, the existing center-trained rule 30 times and the local model 20 times. A constant learned on the same practice targets would exceed it 14 times and global ridge 42 times. This limits claims about the kernel. Only the three main arms ran in simulation. The others have no observed consequence.

## Partial visibility on the unchanged arrival arm

The [locked hand estimates](optical-predictions.json) use 56 anchor attempts. The full-outline control has identical fitting code except for treatment of the hidden edge. H2 is the earlier learned estimator. A prediction counts only if the method made a decision and its measured 3D center error was within 3 mm. An abstention earns no credit. The controlled covers use the same 43 originally clear reference cases, so the two rows are dependent.

| Recovered centers within 3 mm | H2 | Full outline | Partial outline |
|---|---:|---:|---:|
| Unmodified, measurable reference | 26/44 | 42/44 | 39/44 |
| 20% of visible extent covered | 0/43 | 0/43 | **30/43** |
| 35% covered | 0/43 | 0/43 | **12/43** |
| Blackout admissions | 0/56 | 0/56 | 0/56 |

At 20% coverage loss the partial fit made 30 decisions, with median error 0.69 mm. At 35% it made 16 decisions, with median error 0.59 mm and four errors beyond 3 mm. The lower median reflects selective abstention. Clean valid admissions were 37 for partial, 34 for H2 and 39 for full outline. There were no known false admissions under the tested conditions. The trial had few known invalid examples.

**The controlled hand screen passed. Natural clipping remains unqualified.** On 12 actual housing clips, the partial method would admit eight without an absolute reference. Ten of twelve fits were consistent with the withheld oblique image, versus eight for the full-outline control. The partial method's consistency fell from 83.3% to 27.8% when a different reset group's estimated center on the same rack was substituted. All eight proposed admissions had consistent projections. Multiple 3D poses can share a projection. The shadow method never controlled a motor.

## Integrity, limits and next decision

All 280 starts are accounted for across 24 disjoint reset groups. The 84 practice starts, 28 optical calibration starts and 168 comparison starts issued 37,640, 10,000 and 73,343 commands respectively. The readback reconstructed packet hashes, CARRY endpoint values, guard responses and all issued targets. The [frozen-input replay](worker-check.json) additionally compared the actual neural outputs of three practice prefixes. The [visual measurements](references.json) were opened after both locks. I reviewed all 148 anonymized arrival image pairs for possession. All showed a tab between the fingers. Optical measurement gave 107 valid, five invalid and 36 unresolved across the three arms. This study provides no empty-gripper or seating-rate evidence.

The assessor had no simulator object poses, contact flags, environment labels or seating verdicts. The extra camera was used only for independent readback. Role and setup fields belong to allocation and analysis. GRASP, P1 PLACE, the original H2, both RGB reviewer families and the 12 mm and 10 mm limits stayed frozen. The corrections have no action-indexed cases or score-based override. The extra model weights remain separate from the parent.

The next independent question is whether a learned choice is actually connected to the motor on one fresh start. None of these experiments answers it. For later repair work, keep the anchor, previous and local corrections as competing proposals. Require independent natural visibility evidence and compare actual downstream performance before giving the new estimator authority. RQ3 still needs an autonomous KEEP or repair decision on a blind stream with separate verification and retention.

Run `python3 -B handoff/check_repairs21.py` for the portable checks or add `--local` to verify raw seals and frozen models. The [integrity tests](../../training/revision_v21_repair/test_integrity.py) cover numerical and information boundaries. The lab archive remains under `outputs/revision-v21-repair-20261214`. No study authorizes M5.
