# ReviseWAM 2.2.6 · The supports change the grip before placement

16 December 2026 · I-08 · [Watch the paired pickups](paired-grasps.mp4) · [Explore both setups and all 112 assignments](inspect.html) · [Signed measurements](hand-measurements.json) · [Comparison results](results.json)

**The two supports produced a repeatable change in the measured grip. The frozen scene-aware predictor still lost to the command-only forecast.** On the 16 groups of four with usable optical measurements, the median change in hand-relative tab height was **+2.09 mm**. The median absolute difference between repeats of the same condition was **0.05 mm**. Both figures describe measured camera estimates in simulation.

**Formal verdict — incomplete.** Of 112 assigned starts, 111 have complete recordings. Attempt 41 was interrupted and never repeated. The findings below describe the available data on two independent setups. No placement was attempted, so the experiment cannot establish which grasp would seat, whether the best grasp changes or whether the robot can choose a useful repair.

## Where the evidence is strongest

The original sensor gate accepted all 111 complete handoffs. The separate optical measurement could resolve 64. The remaining 47 were flagged for clipping near the camera housing, all at +22 or +32 mm. No measurement was substituted for them. An accepted handoff can therefore lack an independently measurable pose. There were no independently established natural negatives, and the gate accepted zero of 111 blacked-out wrist images. This cannot qualify the gate.

| Command offset / height (mm) | Pose resolved | IO, both setups separated | OI, both setups separated |
|---|---:|---|---|
| −12 / 13 | 16 of 16 | Yes | Yes |
| 0 / 13 | 16 of 16 | Yes | Yes |
| +12 / 13 | 16 of 16 | Yes | Yes |
| +12 / 17 | 16 of 16 | No | No |
| +22 / 13 | 0 of 16 | Unknown | Unknown |
| +32 / 13 | 0 of 16 | Unknown | Unknown |
| +32 / 17 | 0 of 15 complete, one interruption | Unknown | Unknown |

Of 14 possible rack–command comparisons, eight were measurable on both setups. **Six met the 1 mm repeat-range criterion**, including after the local sensitivity check. The two +12 / 17 comparisons showed smaller shifts, from +0.92 to +1.06 mm in the individual setup means. Their repeat ranges did not consistently clear 1 mm. No X or Y contrast met the same 1 mm criterion on both setups. Jaw gap cleared none of its 13 evaluable contrasts. Two of eight elevation contrasts cleared the secondary 1° cutoff. See the [full records](results.json) for both repeats and all missing values.

## Did the frozen model anticipate the change?

The [pre-motion forecasts](forecasts.json) cover every recorded start, including the intact initial observation from the interrupted trial. The forecast worker produced a grip for each of the seven candidate commands. The host locked those outputs before reading measured arrival grips for scoring. Every complete recording matched the candidate's exact six-float actor goal. Four-dimensional grip error is mean squared error in frozen reader coordinates. Lower is better.

| Predictor | All 111 accepted | Free, 56 | Supported, 55 | Change across conditions, 27 groups |
|---|---:|---:|---:|---:|
| Command only, continuous grip | **0.04227** | **0.04131** | **0.04326** | **0.02403** |
| Scene and command, continuous grip | 0.04505 | 0.04562 | 0.04447 | 0.02884 |
| Original four groups | 0.06534 | 0.07376 | 0.05677 | 0.02890 |
| Within-group refinement | 0.04927 | 0.04970 | 0.04883 | 0.02948 |

The scene-aware continuous forecast had **6.6% higher error** overall. It lost on both parents and both pickup conditions. Its error on the 64 optically measurable handoffs was slightly lower than command-only (0.01856 versus 0.01898). That subset excludes the three large-offset commands, and the advantage changes sign between setups. The 47 optically unresolved grips stay in the primary reader-based test. Their errors were 0.08113 and 0.07399 respectively.

The [cross-repeat check](visibility.json) also favored predicting zero change. Predicting the support effect on one repeat and scoring it against the other gave 0.04189 for the scene model versus 0.03544 for command-only. This result concerns predicted **grip codes**. It does not imply that the observed height stayed constant.

## Where the cue weakens

The following comparison measures whether the difference between supported and free conditions points in a consistent direction when the experiment is repeated. Values near +1 mean consistent differences, and values near zero mean little directional agreement. These are descriptive checks on 27 complete matched groups. They do not measure classification accuracy or the causal benefit of a feature.

| Stage | Positive repeat agreement | Median agreement |
|---|---:|---:|
| Masked workspace RGB | 27 / 27 | 0.949 |
| Masked wrist RGB | 27 / 27 | 0.932 |
| Frozen DINOv2 image features | 27 / 27 | 0.655 |
| Four-coordinate reduction of those image features | 13 / 27 | −0.004 |
| Combined forecast including other predicted effects | 21 / 27 | 0.672 |
| Measured hand code | 20 / 27 | 0.506 |

The four-coordinate **image projection** and four-coordinate **grip code** are different representations. The first is fitted on pickup images. The latter is the target learned by the hand reader. The combined predictor has other inputs, so the projection finding alone cannot explain the full error.

In an [additional post hoc check](input-audit.json), the masked RGB [localizer](../../training/revision_v226/boundary.py) estimated that the supported tab started higher on both repeats in 27/27 complete groups. The median initial difference was +1.96 mm, compared with 0.11 mm between repeat readings. The [grasp goal](../../training/revision_v2/control_data.py#L8) receives localized XY and yaw, with jaw height supplied by the candidate. Perturbing only the localized tab Z by 1 mm *after* localization left 784/784 goal byte strings unchanged. No motion was executed under the perturbed value. The [forecast inputs](../../training/revision_v226_transfer/forecast.py#L53) contain no separate measured tab-height channel. The images and predicted motion can still convey this information indirectly.

**One important confound remains.** All 28 pickup examples used to fit these forecasters were free pickups. A weak response can reflect missing variation in practice, information loss in the image projection, or both. We have no causal comparison isolating them.

## Decision for RQ3

Keep the current model unchanged. Retire these observations from learning, model selection, calibration and future independent assessment. Preserve the command-only control. A reasonable next comparison would use disjoint, balanced pickup practice with both supported and free pickups. Compare the current image reduction against a representation that retains local visual detail under the **same** training conditions. Use a separate RGB-derived location control to diagnose where the information was lost. Keep the motors and target reader fixed. Require improvement on fresh parents and opposite-repeat forecasts before considering any repair. Never supply preparation identities or camera-reference measurements to the predictor.

The larger unresolved question is whether the changed grip reverses which grasp succeeds on the same rack. That requires the independent evidence and original-rack D panels below. An informative grip change alone earns no RQ3 credit.

## Execution and verification

[Motor replay](motor-replay.json) reproduced every learned proposal, guard decision and applied target for the 111 complete trajectories. There were **27,466 GRASP and 12,837 CARRY writes**, totaling 40,303. No PLACE command was issued. Attempt 41 is excluded from verified command totals and retained in the assigned census. The time between successive command dispatches had median 5.80 ms, p95 36.90 ms and p99 76.58 ms. Of 40,192 intervals, 8,752 exceeded 33.3 ms. These were simulation-paced runs. The [92.8-second recording](paired-grasps.mp4) uses recorded wrist crops on the simulation clock from all seven assigned actions, first setup, first IO repeat. It is a sensor replay, with a held last frame at the end of each clip.

## What the robot did

This is I-08, a separately registered diagnostic of the transition from observed pickup to measured grip. The original IO and OI racks have no additional center obstruction. The free condition places the tab directly on the table. The supported condition adds two level 2 mm supports. Neither condition has a pickup stop. The camera calibration, physical parameters, old arrival check and BC05 GRASP and CARRY policies are unchanged. The original P1 interface stays in place. The recorder refuses the first PLACE request before it reaches the decoder.

The host assigned the grasp and invoked GRASP followed by CARRY. For each assignment, the frozen neural policies generated motor commands from the available observations. The operator supplied no motor targets or assistance. Every complete recording retains the native boundary views, all intermediate policy crops, encoder histories, proposals, safety checks, issued commands and drive target readbacks. This is a test of the surviving grip under fixed interventions. It gives no evidence of autonomous command or skill selection.

| Dimension | Prespecified levels |
|---|---|
| Independent reset parents | Two fresh, disjoint positions and orientations in the wider envelope |
| Racks | IO and OI |
| Pickup | Free and two supports |
| Offset / height in mm | −12 / 13, 0 / 13, +12 / 13, +12 / 17, +22 / 13, +32 / 13, +32 / 17 |
| Repeats | Two independent executions with fresh captures. Session order IO, OI, OI, IO |
| Total | 112 assigned starts, 28 groups of four attempts and 14 rack–command contrasts across the two setups |

A group of four uses two free and two supported pickups for one reset, rack and command. All six pairs must agree on sensed initial XY within 2 mm, undirected axis within 2°, and joints within 0.0001. An unmatched group stays in the census. An interrupted record has no scored arrival. Repeats, photographs and model folds never count as additional independent setups.

## What each measurement can establish

1. **Optical measurement.** The unchanged [optical fit](../../training/revision_v21/hold_reference.py) estimates the tab center in the hand frame from wrist and oblique RGB plus joint encoders. It checks the fit against the workspace image. The oblique view is unavailable to the actors and forecasters. The fit can abstain. Its sensitivity radius describes a local two-pixel perturbation and carries no calibrated confidence guarantee.
2. **Height comparison.** The primary observation is hand-relative Z when CARRY ends. For a particular setup, subtract the highest free reading from the lowest supported reading, and also check the reverse direction. A gap of at least 1 mm must hold with the same sign on both setups. The sensitivity check expands both ranges by the estimated uncertainty of each reading. X, Y, long-axis elevation and finger gap are secondary. A height effect alone cannot establish better placement.
3. **Prediction.** From each initial RGB pair, five joint samples and the previous actuator target, the frozen model forecasts the four-dimensional hand for all seven possible grasps. The output is locked before the measured hand is opened. The historical task's action index, observed hand, setup identity, support name and outcomes stay outside the prediction worker. The primary error uses exact physical goals and accepted handoffs. Each reader uses its own coordinate system. First average three seed predictions per reader, then average per-coordinate squared errors across four readers.
4. **Transfer across repeats.** The secondary [visibility test](../../plans/revision-v226-support-visibility.json) compares supported-minus-free changes on the two repeats. A positive dot product means the second change points in the same general direction as the first. Agreement is twice the dot product divided by the sum of squared norms. Opposite-repeat error compares one predicted change to the measured change from the other repeat and averages both directions. The command-only baseline predicts zero change for a fixed command. This comparison can reveal a scene effect even when absolute error is dominated by the command.

The target for predictive error is the frozen reader's code. Geometric measurements are reported separately. The reader, predictions and optical fit share some image evidence. Only visible sensors are available, and the actor has no access to the fitted geometry. No simulator truth, contact record, terminal grade, privileged training label or seating proxy enters any model or decision. The host's independent drive audit reads the controller target buffer and counts physics steps only.

## Scope and provenance

The second session was interrupted with process exit 143 after 40 complete records. The [signed incident](interruptions/040.json) preserves attempt 41 and its files as found. It was never repeated or converted into an inferred result. Only unstarted assignments were resumed. [Recovery terms](../../plans/revision-v226-support-recovery.json) preserve the original deadline, roster, evidence rules and motor implementation. The incomplete panel prevents a positive study verdict even if the complete groups show a strong pattern.

This study spends no D1, D2, blind reviewer, SELECT, VERIFY or Phase E cases. It cannot establish qualification, seating, an intervention rescue, RQ1 discovery, RQ2 planning or RQ3 autonomous repair. The independent reviewers, handoff evidence, retention and study storage in the [implementation plan](../../REVISEWAM_2_2_6_IMPLEMENTATION_PLAN.md#experiments) remain prerequisites for a placement study. Future allocations must append [this ledger](lineage.json), including both retired parents and every interrupted attempt, after the earlier camera cohort.

[Allocation](v226-support-allocation.json) · [Comparison](../../plans/revision-v226-support.json) · [Analysis](../../plans/revision-v226-support-analysis.json) · [Implementation](../../training/revision_v226_support/) · [Predecessor](../revision-v226-refinement-20261216/README.md)

### Reproduction

The combined regression suite passed 290 tests. The sensor measurements, visibility comparison, input audit and summary statistics reproduced in separate runs. The portable command checks signatures, chronology, exact action identities, missing outcomes, all four primary forecast errors and the repeated-height comparison. The full path requires the local sensor archives, the frozen weights, the lab environment and GPU. It does not launch Isaac Sim or execute further motions. The host controls its own key and clock.

```bash
python -B handoff/check_v226_support.py
python -B handoff/check_v226_support.py --full
```
