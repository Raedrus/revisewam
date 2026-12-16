# ReviseWAM 2.2.4 · Does forecasting short movements help predict a changed grasp?

This is the readable implementation record for one Phase C development experiment. The [2.2 master](REVISEWAM_2_2_ARCHITECTURE_DESIGN.md) governs the research questions. The [2.2.2 protocol](REVISEWAM_2_2_2_PROTOCOL.md) governs their order. The binding pre-motion rules are the [registration](plans/revision-v224-timescales.json), [source lock](reports/revision-v224-20261215/fit-authority.json), [model lock](reports/revision-v224-20261215/models.json) and [execution authority](reports/revision-v224-20261215/motion-authority.json). This description was written during collection. It cannot change those rules.

## One testable prediction

Suppose the robot sees one tab. Moving the grasp 20 mm along it changes where the tab will appear between the fingers. Can simulating short movements near predicted events improve the forecast of **how much the visible tab will move** over simply learning the average effect of that command?

The previous [visual study](reports/revision-v223-20261215/README.md) showed how to improve a short prediction after a camera refresh. A few ticks still cover only a fraction of a grasp. [Master §5.3](REVISEWAM_2_2_ARCHITECTURE_DESIGN.md#53-dynamics-must-influence-a-decision) calls for testing short predictions inside a longer forecast. Here *fast* means predicting each motor tick for short windows. *Slow* means predicting milestones and consequences across a whole invocation. Both happen before the first command. The other timescale in master §1, learning across attempts, stays off during this experiment.

## What runs

1. **Train from earlier experience.** Use only the six authorized A_fit groups of the same upstream actor, with 84 GRASP and 80 recorded CARRY invocations. Three groups were free and three supported. Use 22201, 22202 and 22203. Use fixed standardized features, 64 random tanh features and ridge penalty 0.01 with equal weight per parent. Fit the intermediate slow predictors on the other five parents when constructing each training group's final features. The inherited short predictors already saw the old training groups, so this is partial cross-fitting. Fresh assessment parents are separate from all fits.
2. **Predict event times.** Estimate two categorical times per skill from the measured entry using a Gaussian kernel with temperature 0.15 in standardized coordinates. Zero represents absent. For GRASP use the first gap below 35 mm and rise past 50 mm following descent below 40 mm. For CARRY use peak horizontal speed and the next drop below half that speed. These are observable motion landmarks. Their physical cause is unlabelled.
3. **Cross the long gaps.** Predict six knots of actor input, five joint readings, prior target and camera features. Interpolate the inputs, run the actual frozen recurrent cell and recover pose from predicted joints. Run the frozen 2.2.2 joint response and 2.2.3 plain visual transition for at most nine ticks per predicted event. Merge overlapping windows. No true future time, image, state, contact or duration enters this calculation. Independent fits predict macro terminal state, duration and sensor outcomes. The mixed endpoint head can use the short effects. Its independent macro terminal-state prediction alone earns no credit for planning.
4. **Commit before acting.** Each new GRASP invocation evaluates all seven arguments on one common measured entry. The wire format removes the assigned menu index. An isolated frozen BC05 actor controls the actual assigned goal. At a measured CARRY handoff the forecaster receives just that entry and a single public station goal. Its predictions also precede the first CARRY proposal. The audit checks the actor's starting state, actor inputs, reconstructed proposals, actuator bounds and every simulator readback. There is no fallback, retry, PLACE call, terminal inspector, reviewer, policy update or selection by the forecaster.
5. **Score after closing the cohort.** The signed ledger binds each per-start seal. The cohort lock binds all forecast files. Replay and analysis load the recorded future only after closure. Measured marker positions use native wrist RGB and the existing tab mask. Require visible support of at least 300 pixels and no vertical clipping. Measure vertical bounding-box midpoint, positive down, in the 960-row image. Missing markers remain missing. This measures appearance in the camera. It does not measure the exact physical grip, support or seating.

## Fresh intervention panel

The inherited nominal spacing rules leave at most one additional independent setup in the original domain. The [box calculation](training/revision_v224/space.py) covers a superset of the remaining feasible grid and the [schedule](reports/revision-v224-20261215/schedule.json) records the bound. Preserve the spacing rules. Register a distinct rotation generalization test with three positive and three negative setup angles, magnitude 4.10°–5.90° instead of at most 4°. Keep the original ±2 and ±3 mm translation limits. Setup values are available only for drawing and auditing scenes. This panel cannot estimate performance in the original nominal distribution.

Each of six setups gets the same seven public (offset, height) pairs in mm, in a preassigned randomized order. They are (−12, 13), (0, 13), (+12, 13), (+12, 17), (+22, 13), (+32, 13) and (+32, 17). The four comparisons per setup are −12 → +12 and +12 → +32 at height 13, plus 13 → 17 at offsets +12 and +32. Predict B minus A from the first scheduled observation of the setup. Execute each sibling from its own reset. Require both measured resets to match the first under the inherited [sensor tolerances](plans/revision-v2-development.json). Repeat with the stricter requirement of matching every sibling.

## Controls and decision

| Forecast | Information beyond measured entry |
|---|---|
| Action blind | Withhold the grasp argument |
| Command average | Use the historical mean outcome per argument without scene features |
| Direct | Add the candidate argument to the entry |
| Fast only | Add the first 18 consecutive imagined ticks to direct |
| Slow only | Add predicted macro state and event times to direct |
| Combined | Add predicted event-window effects to slow |
| Shuffled | Keep slow and the combined readout fixed, rotate only those effects among the seven arguments |
| Hidden regression | Replace the GRU advance across gaps with predicted memory as a diagnostic |

Average absolute error of the predicted **change** within setup, across supported setups equally, then across seeds. Report all 12 assigned offsets and 12 assigned heights. Use a 3 px indifference band on each side of zero. Give direction credit only for a material observed shift with the correct predicted direction outside the band. Require coverage of all six parents and at least ten offset pairs, at least 75% assigned direction agreement, improvements for every seed and at least four parents against each required control, and duration error no worse than direct. The separate height check requires eight material contrasts and 75% direction agreement on those. Bootstrap descriptive ranges resample the available parents, never seeds or individual ticks. The true CARRY-entry forecast and the pre-pickup forecast through arrival answer different questions. Only one CARRY destination exists here.

## Retained interruption

I omitted the PickupV2 import in the first collector. The first assignment reached reset and failed before forecast, proposal or write. The [incident](reports/revision-v224-20261215/interruption.json) preserves its empty command history. The [recovery](training/revision_v224/resume.py) supplies the missing import for unspent assignments. The [registered readout amendment](reports/revision-v224-20261215/interrupted-readout.json) predates the first actual motion. Scene 1 lacks its original anchor. Retain the charge, keep all assigned denominators and exclude the entire scene from primary matched contrasts. A separate sensitivity calculation uses its first available prediction without filling the missing action. This cannot restore the six-parent gate.

[Measured evidence](reports/revision-v224-20261215/README.md) · [Verification and restoration](handoff/V2_2_4.md)
