# ReviseWAM 2.3 · Loading a partially occupied carrier

16 December 2026 · Development experiment C0 · [Locked protocol](plans/revision-v23-carrier.json) · [Assignments](reports/revision-v23-20261216/assignments.json) · [Readout lock](reports/revision-v23-20261216/readout.json) · [Results](reports/revision-v23-20261216/README.md)

**Can changes at pickup make different grasps necessary at the very same destination?** This is the feasibility question behind the next world-model comparison. A better estimate of the grip helps control only when the change matters to an available decision.

The [2.2 architecture](REVISEWAM_2_2_ARCHITECTURE_DESIGN.md), [revision theory](REVISEWAM_2_2_REVISION_THEORY.md), [2.2.6 implementation plan](REVISEWAM_2_2_6_IMPLEMENTATION_PLAN.md) and [integration plan](REVISEWAM_2_2_6_INTEGRATION_PLAN.md) remain the references for the learned model, skills, autonomy and evidence gates. This document explains one new physical test and how to decide whether to invest in that family. The signed JSON and code determine the analysis. This companion was written during acquisition.

## Why change the workcell?

In [I-10](reports/revision-v226-contrast-20261216/README.md) the frozen visual model predicted the change in grip more accurately. The center grasp still seated on all 16 executions. Replacing the forecaster could not improve on that constant choice in the observed menus. Keep those trials as a closed control for unnecessary revision. No additional tuning of the seven-action menu, the reviewer or the actors follows from that result.

C0 retains the tab, keyed seat, robot, public destination, cameras, learned skills, collision materials and first-attempt cost. It changes two physical features. Neighboring components now limit where a gripper can reach the carrier. The feeder may limit how far the loose tab can slide during pickup. A fixed carrier is crossed with all feeder settings, so each feeder comparison holds the destination hardware constant. The overall comparison with I-10 changes several features and cannot isolate their individual effects.

### Physical hypothesis

The original pickup demonstration included a light-close slide. A stop behind the tab could change its longitudinal position in the hand even with the same requested grasp. The learned policy determines the actual motion. No specific travel, collision or shift is assumed. A useful observation would be a reproducible change in the arrival hold accompanied by an exchange of winning actions on the same carrier. A failed lift, a rejection before PLACE or an ambiguous optical measurement cannot establish that mechanism.

| Part | Public design in millimetres |
|---|---|
| Workpiece and seat | 90 × 24 × 12 tab, 94 × 28 seating envelope. Same 142 × 78 base, symmetric guides at ±38 and fixed lip at +32. |
| Adjacent components | Two identical 30 × 15 × 17 housings on the opposite side from the lip. Their centers are 31 either side of the opening center at Y = −27.5, Z = 15.5. |
| Service opening | A 32-wide gap centered at −12 (west) or +12 (east). The inner edges lie at [−28, 4] or [−4, 28]. Both housings remain 6 outside the bare seating envelope in Y. |
| Feeder | Identical level pickup with no fence, a 16 gap or a 4 gap. No support blocks. |
| Available (offset, height) | (−12, 13), (0, 13), (+12, 13), (+12, 17), (+22, 13), (+32, 13), (+32, 17). All remain available everywhere. |

The [scene wrapper](sim/revisewam_v23/carrier.py) builds one assembly per station block. No command-dependent geometry, center post, per-trial removal of obstacles, command masking or altered solver settings. The two openings are deliberately distinct. An opening-specific choice alone could therefore explain apparent success. That is a rival explanation to test explicitly.

## A bounded intervention

Reserve the first two eligible starts under the inherited exclusion map and all 30 earlier assignment books. Retire both, even on interruption. Each crosses two carrier positions, three feeder conditions, seven commands and two repeats, giving **168 assigned attempts on two independent starting setups**. The order of the two carrier positions reverses on the second setup. Shuffle the 42 assignments within each block. There are 12 menus and 84 pairs of repeated executions. None of these counts increases the number of independent starting setups.

1. The setup host alone knows the feeder, assembly position, sampling state, take and parent. It assigns the grasp intervention. The isolated BC05 GRASP and CARRY and P1 PLACE policies receive their existing sensor packets and compatible goals. The host runs the same stage sequence. This test gives zero credit for model choice or progress routing.
2. Compute the actor goal once from the pre-motion localization and the assigned offset and height. Preserve the observation, exact six-float argument, learned proposals, applied targets, actuator readbacks, subsequent measurements and exit. Check frozen actor replay including bounded commands and separate settlement holds. A claimed start is never retried.
3. The frozen reviewer returns its blind RGB call separately. It remains unqualified. Terminal simulator state is kept in a separate scoring archive. It never enters the sensor corpus, hypotheses, model parameters, acquisition or selection.
4. Seal source identity and timing, then use only the initial observations to lock all seven hypothetical forecasts and rankings on each usable start. Historical weights, preprocessing and scoring stay frozen. These are offline reconstructions after execution. Only the executed grasp has a factual hold target. No hypothetical recommendation receives motor or seating credit.
5. Recover arrival evidence and sensor events, verify the command stream, and sign the sensor readout with **KEEP**. Only then run independent terminal scoring on the settled withdrawals, with every failure retained in the assignment count. The audit can falsify a release interpretation. It cannot qualify an instrument, change the hardware, pick a model or alter a threshold.

[Runner](training/revision_v23/capture.py) · [Lineage](training/revision_v23/lineage.py) · [Forecasts](training/revision_v23/forecast.py) · [Motor replay](training/revision_v23/motors.py) · [Sensor analysis](training/revision_v23/analysis.py) · [External audit](training/revision_v23/external.py)

### Registered decision rule

The primary endpoint is measured opening and clear withdrawal on the first attempt. It does not certify a flush seat. Known stops count as failures. Missing observations, split repeats and unresolved sensor cases stay distinct. Within each block check every one of the 861 pairs of pre-motion observations. Require at most 2 mm measured XY discrepancy, 2° axis discrepancy and 0.0001 initial joint discrepancy, plus exact goal provenance. A mismatch cannot create a reliable win.

A win requires two reliable successes. A loss requires two reliable failures. For the primary open versus 16 mm contrast, the **same** pair of commands on the **same** carrier must exchange a win and a loss in the **same direction** on both setups. Require accepted handoffs for all eight involved attempts per setup. For at least one of the two commands the repeat ranges of the longitudinal hand-relative optical estimate must separate by ≥1 mm in the same direction on both setups, after expansion by local measurement sensitivity. This is a mechanism check, with residual confounding possible. The 4 mm contrasts, nominal ranges and historical four-offset subset are diagnostics. They cannot replace the primary comparison.

For each menu, hindsight earns one point if any command achieves a confirmed repeat win. A simple rule picks one action for each of its input combinations. Give each rule credit for every possible repeat win with no known failure, even if unobserved. Maximize within each input combination, sum and divide by 12. Compare a constant choice, carrier only, feeder only, carrier × fence presence and carrier × exact feeder. These are deliberately advantaged descriptions of the panel, with access to design labels for this analysis alone.

The [sensor gate](training/revision_v23/contrast.py) requires all outcomes known, pre-motion matches, the primary grip reversal, at least 15 percentage points of hindsight room above the carrier-only rule (at least two menus here) and strictly positive room above the full carrier-by-feeder table. Even a pass only motivates separate qualification. The strongest table also checks whether a discrete feeder classifier could make forecasting redundant. Failure closes this registered route to a planning claim. Do not discard the center action, choose a successful subset or move the opening after seeing the outcomes.

### Forecasting diagnostic

Reuse both I-09 training distributions and all 18 frozen arms, including the neural command baseline, empirical mean, global and within-group features, RGB height and difference models. Keep all four reader spaces separate. Average the three seed predictions in each space, measure squared error there, then average equally across starting setups. Compare same-command differences within setup, carrier and repeat. The predeclared comparison is balanced `diff_Z` against command and mean. Height cues need not capture lengthwise slip. Report all factual availability, the three pair counts and agreement of the unqualified release rankings. A lower error or a different argmax alone is insufficient evidence for a better choice.

## What has to happen before a model can revise itself

C0 is a retired intervention test. Its observations are unavailable for fitting, model selection, calibration, promotion and confirmation. Retain all earlier negative results. No new release number converts a failed gate into a pass.

1. **Qualify the family independently.** Keep the frozen-skill, handoff and blind RGB requirements in §3.1 of the implementation plan. Test valid and invalid entries and include close visual confounds with similar final gripper positions. Reference measurements must be permitted sensor evidence. Unknown reviews stay unknown. A leading release metric cannot replace the verified task endpoint. Independent simulator scoring is never a training label or a basis for changing the protocol.
2. **Require an actual world-model decision.** Once a task passes qualification and the formal opportunity tests, use the same measured state to evaluate continuing and starting supported learned skills. Advance copies of the frozen recurrent actors with predicted sensor transitions. Predict the longer skill outcome, survival, duration and distribution of arrival holds. Query the observed fixture with each forecast hold. Weight opening, conditional withdrawal and qualified conditional seating by survival and the hold probabilities. Unsupported actions have no authority. Retain the direct predictor, retrieval, empirical table, action-blind, endpoint-only and shuffled-successor comparisons under the same budgets. Test interrupted starts with genuine alternative options. An assignment sweep or a fixed sequence cannot prove routing.
3. **Prove an unbroken execution path.** Before motion seal the observation, eligible skills, forecasts, scores, winner, exact argument and model hashes. Pass those exact bytes to the selected learned actor on that very start. Advance only its live memory. Reconstruct bounded commands, verify writes and readbacks, and debit every abort or abstention. Compare real first-attempt outcomes on fresh paired starts. Keep the original fallback prohibition.
4. **Test retrospective learning.** For a newly relevant consequence compare the frozen representation, scorer repair, equal-width no-reread control and the 4→8 hand extension. Permit only the hand reader to cross from eligible placement evidence to historical pickup archives. Compare choices and held-out outcomes after rereading the old pickups without collecting new pickup targets. Raw wrist retrieval and command recovery remain explicit controls.
5. **Test RQ3 in an unannounced stream.** New fixture experience comes from ordinary task execution, with no advance batch of training placements for that fixture. Seal the forecast before its target is observed. A sensor discrepancy may trigger an alarm. Log any supported exploration prospectively and charge it. Clone one parent for KEEP, FORECAST, SCORE, FIXTURE, EXTEND and DYNAMICS. Enforce disjoint fit lanes, equal evidence budgets, isolated old-task retention and fresh, paired SELECT followed by independent VERIFY. Update only after verification. Keep the pre-alarm parent on failure. Audit the alternatives on separate starts after disposition. Preserve spent trials on rollback. The simulator never discloses the shift identity, chooses a repair or rewards the selector.

D1, D2, autonomous repair, Phase E and final confirmation require their own permissions and immutable rosters. The entire C0 panel is permanently excluded.

### Interpreting 85%

The [capacity calculation](training/revision_v23/budget.py) asks how often the existing changed-task gain and protected-task retention tests would jointly pass, conditional on fixed effect sizes. It computes exact multinomial paired gains and exact binomial loss bounds under the existing multiplicity correction for SELECT and VERIFY. It searches integer splits of four independent panels. The calculation assumes complete evidence, a single useful challenger, full baseline success on protected parents and no competing winner. It excludes the costs of discovery, monitoring, qualification, competing repairs outside the selected comparison and audit. It cannot estimate the probability of a scientific finding or publication.

A proposed wider placement of **pickup starts** is checked only against the inherited exclusion rules and nominal camera frusta and masks. No such position is allocated by this calculation. A projection cannot establish occlusion-free observations, skill reliability or statistical independence. Any expansion would require a separate population definition and prospective qualification.
