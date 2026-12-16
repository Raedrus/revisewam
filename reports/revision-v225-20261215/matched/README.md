# ReviseWAM 2.2.5B · Selecting and executing a grasp from RGB and joints

**The revised controller seated 8/8 tabs in a fresh simulation comparison.** It chose +12 mm at 17 mm height on every IO setup and −12 mm at 13 mm height on every OI setup. The direct visual controller seated 7/8. The difference between them came on an attempt where they chose **the same grasp**. This is evidence of a functioning end-to-end development system. Superiority to a direct policy remains unproven.

[Watch the first scheduled setup on both fixtures](matched-grasps.mp4) · [Every execution](executions.csv) · [Comparison design](../../../plans/revision-v225b.json) · [Verification and code](../../../handoff/V2_2_5B.md)

![Predicted release and clearance, the actual selected grips and independently graded results on all 32 assignments](grasp-decisions.png)

## What changed

The [original comparison](../README.md) ended at 4/8 seats. That result is still part of the record. During a subsequent inspection of the old training data, the four representative hand codes sometimes merged holds with very different effects. For one seed all 16 clear withdrawals mapped to the same representative. The neural scorer also produced similar values across different candidate holds in many images. These observations motivated a separate exploratory implementation and a new prospective comparison.

The robot still receives a public station goal, calibrated workspace and wrist RGB, encoder history, the previous applied target and its own memory. The whole comparison uses the same recurrent task belief, frozen DINOv2, four-dimensional hand reader, two-timescale predictor, BC05 grasp and carry actors and three P1 placement actors. The change is how the pre-pickup model represents possible grips and estimates their placement consequences.

1. **Forecast the possible holds.** For each of the seven grasp arguments, keep four actual rack-free hand observations from the authorized A training group. Give each hold weight according to similarity of its reset view and predicted motor effects to the current candidate. The pickup calculation has no fixture label, placement gradient or sibling observation.
2. **Estimate what each hold would do on the visible fixture.** Relate each of those 28 hand packets to the separately recorded 56 placement attempts using the wrist image, the frozen reader code and a rectified RGB crop of the fixture. The placement side receives no preparation command. Its outcome is observed gripper opening **and** clear withdrawal. Simulator grades and future frames play no role in its estimate.
3. **Choose and execute.** Average the estimated responses under the predicted distribution and count transport once. The learned router also evaluates skill support. Record the winning skill, exact target and scores before requesting a motor command. Compare each bounded proposal with the applied simulator command. Repeat at fresh exposures and handoffs.

This is a nonparametric readout over learned features and sensed experience. It combines a less compressed forecast with a different response estimator. The experiment does not isolate those two contributions. Its [fit-only diagnostic](bundle.json) classified 49–51 of 56 clear-withdrawal outcomes when each parent was omitted from the memory in turn. The reader itself had already been trained on those parents. Only the newly executed starts count as prospective evidence.

## Executed comparison

Four previously unused reset parents were crossed with both familiar fixture arrangements. They share pickup dynamics and the visible central obstruction. Each method had one attempt at all eight starts, a menu of seven choices, the same skills and no retry. All physical comparisons met the original sensor-matching tolerances.

| Method | Clear withdrawal | Independent seating | What happened |
|---|---:|---:|---|
| Paired hand and fixture observations | 8/8 | **8/8** | All eight executed GRASP, CARRY and PLACE |
| Direct visual model | 7/8 | 7/8 | One withdrawal abort on OI setup 2 |
| Frozen original WAM | 5/8 | 4/8 | One clear withdrawal still missed |
| Exchanged predicted hold distributions | 3/8 | 0/8 | Changed all eight decisions, with three clear misses |

The direct visual rival estimates observed release from an image of the fixture and the action using 42 old routing examples. It chose +12 mm at 13 mm height on IO. The candidate chose the same offset at 17 mm. **Both succeeded on all four of those starts.** They chose identical grasps throughout OI. Independent executions can diverge even when their intended grasp agrees. On the one differing outcome, the direct execution aborted before a terminal grade was available. It stays in the denominator. The paired win count of one against direct clears the descriptive registered screen. It cannot support an advantage from better grasp selection.

Swapping only which forecast distribution is attached to each candidate moved the winners to +22 mm on IO and 0 mm on OI. This shows the choice depends on the predicted consequences. The intervention deliberately breaks the action-to-consequence relationship. Its failure alone cannot prove accurate long-horizon dynamics or a benefit beyond fixture recognition. The useful action was constant within each fixture in this panel.

## Audit

- The 32 independent executions produced 18,576 actor calls and 19,970 verified targets, including 18,575 accepted active commands and 1,395 settlement holds. All native sensor histories, decisions, learned proposals, generic bounds and readbacks replayed. The one rejected motor proposal was retained. The successful controller alone issued 4,756 active commands.
- The candidate had 29 fresh decision points across the eight runs at which more than one motor skill was available. On IO setups 1 and 2 it switched from CARRY to PLACE before receiving a CARRY finish request. The remaining handoffs followed actor finishes. No controlled routing advantage is established.
- The [frozen RGB reviewer and sensor readout](sensor.json) were locked before [independent simulation scoring](independent.json). The inspector scored 31 withdrawals, confirming 19 seats and 12 misses. There was one unscored abort. No false seat was observed in this small comparison. Four confirmed clear withdrawals still missed. No seat label trained the controller.
- The [33-second video](matched-grasps.mp4) shows the preselected first pair, including both locked pre-motion forecasts, synchronized workspace and wrist views and the settled result. All eight candidate starts seated, so the registered additional-failure chapter was unnecessary. Playback is twice simulated speed. The [earlier failure video](../live-wam.mp4) remains available.
- The [original on-task revision rehearsal](../stream-result.json) kept the old forecast unchanged. The new readout was a researcher-designed follow-up. ReviseWAM did not autonomously discover this repair. It is a separately frozen development candidate. There is no deployment promotion, new-fixture claim or M5 result.

[Design lock](design.json) · [Signed execution authority](authority.json) · [Per-trial evidence](evidence.json) · [Grading check](verification-note.json) · [Verification receipt](verification.json)
