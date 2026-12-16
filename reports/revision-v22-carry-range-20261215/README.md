# ReviseWAM 2.2 · Can the learned arm reach the missing handoff?

**A combined horizontal and pitch request opened a route to handoff on 4 of 6 difficult practice starts.** The reference, horizontal-only and pitch-only arms each had 0 of 6. The requests were assigned for this experiment. Every moving command came from the frozen learned GRASP or CARRY decoder. The experiment ended before PLACE.

[Watch the four conditions side by side](carry-response.mp4) · [Inspect all 96 starts](starts.csv) · [Read the practice plan](../../plans/revision-v22-carry-range.json) · [Verify the recordings](../../handoff/V2_2_CARRY_RANGE.md)

## What the arm could change

The [previous diagnosis](../revision-v22-arrival-audit-20261215/README.md) found a repeated alignment problem after a +32 mm horizontal grasp at 13 mm height. The old predictor could anticipate many of those misses. Its permitted response covered a small region around the reference action. This test asked how the same motor policy responds to larger paired movements while retaining the total adjustment and tracking limits.

Six new reset groups were assigned one rack each, three IO and three OI. Every group included four grasp targets crossed with four interventions in randomized order. Each attempt used fresh RGB and a fresh grasp, so the actual lift and the remaining horizontal authority could vary between conditions. The arm received a horizontal change of up to −4.5 mm, a pitch request of +7.5°, both changes, or neither. The change was relative to the frozen arrival controller, with the previous corrective adapter removed. The host attenuated negative changes near the existing 12 mm limit. The greatest absolute cumulative adjustment sent was 11.951 mm or less.

| Assigned target, offset and height | Reference | Pitch only | Horizontal only | Both |
|---|---:|---:|---:|---:|
| +12 mm, 13 mm | 6/6 | 6/6 | 6/6 | 6/6 |
| +22 mm, 13 mm | 6/6 | 6/6 | 6/6 | 6/6 |
| +32 mm, 13 mm | 0/6 | 0/6 | 0/6 | 4/6 |
| +32 mm, 17 mm | 4/6 | 5/6 | 5/6 | 6/6 |

![Every measured arrival, uncertainty and earlier stop](arrivals.png)

All 96 lifts passed. Five starts stopped before CARRY because the existing reference itself exceeded the guard. Of 91 completed carries, 72 were admitted by the unchanged optical handoff check, 10 were outside, 5 landed in the uncertainty band and 4 were unresolved. None of those outcomes were removed. On the difficult target, three of the four combined admissions paired with measured reference refusals and one paired with an unresolved reference. Two gains came from each rack when counting all four admissions. The remaining combined starts were a boundary case and a range stop. There were six independent groups. Treat these fractions as small-sample development evidence.

In the [movie](carry-response.mp4), the difficult target starts at **12.5 s** on IO and **38.0 s** on OI. All 32 clips were specified before collection. They show the actual 10 Hz wrist crops, 30 Hz joint-derived measurements and number of applied CARRY targets. The final image is held for inspection. The camera views are recorded observations of the corresponding attempts.

## Command ownership and forecasting

Every one of 32,887 decoder calls reproduced exactly in a new isolated process. This includes 9,904 CARRY calls. All 32,887 guarded targets matched the issue log, setter and readback. The ordinary guard clamped at least one component on 2,578 calls. No policy override was used. Recomputing the first command with the belief held fixed gave a detectable arm change at all 22 eligible reference states for each axis. The observed hand moved in the requested direction on 17/17 measurable horizontal comparisons and 19/19 pitch comparisons. Median tab responses were 1.00 mm per requested mm and 0.58° per requested degree.

The old response model made a [locked forecast](locked-forecast.json) from lift sensors and the assigned command before reading out arrivals. Among the 23 measurable combined requests, including the command reduced mean absolute X error from 6.97 to 0.23 mm and pitch error from 4.47° to 0.21°. Both errors improved on all 23. The comparison reuses the same frozen map with the command set to zero. Of the 87 measurable cases across arms, 63 lay beyond the map's original action support. These are diagnostic extrapolations. The deployed controller retained its old limits.

## What was learned

The [conditional fit](../../plans/revision-v22-carry-range-fit.json) passed its practice prerequisites. It used 110 of 120 earlier training charges and 87 of 96 new practice charges with paired optical observations. Missing responses remained charged. The fit used lift features and requested goals with equal total weight per parent. Its targets were optical arrival X, pitch and relative slip. No evaluation records, placement verdicts, simulator truth or motion labels from an instructor entered the fit.

Leaving out each complete parent in turn gave mean absolute errors of 0.214 mm in X, 0.101° in pitch and 0.106 mm in relative slip. The corresponding command-blind errors for X and pitch were 2.464 mm and 1.625°. On the six new groups alone, the previous model already achieved 0.268 mm and 0.161°. The refit achieved 0.204 mm and 0.108°. The large contrast concerns knowing the action. The difference between the two action-aware fits is much smaller.

## Which movements would the model choose?

A [separate retrospective check](../../plans/revision-v22-carry-choice.json) withheld each new reset parent and every one of its 16 siblings together. On the held-out lift images and measured joints, the models chose their own corrections. The assigned offset, layout, perturbation and arrival were withheld from the proposal. Each alternative's first command was decoded on the same replay-verified belief. None of the proposed alternatives were sent to the simulator.

The table counts **possible horizontal reach** according to a common frozen forecast. It asks whether the predicted X error alone fits inside 8.49 mm, using the smallest eligible uncertainty radius. A larger Y error, an unsupported orientation or an unclear view can still defeat handoff. The old response map serves as a common diagnostic, so it cannot independently establish which controller is better.

| Proposal | Possible X reach, all 96 | Possible X reach, low +32 only |
|---|---:|---:|
| Frozen reference | 67 | 0/24 |
| Previous limited correction | 69 | 1/24 |
| Constant request projected onto local support | 70 | 2/24 |
| Refit, horizontal only | 69 | 2/24 |
| Old predictor with the new joint support | 74 | 6/24 |
| Refit with the same joint support | 74 | 6/24 |

The two equal-support models agreed on every binary reach decision. Their goal vectors were identical on 44 of 91 requests. Five starts stopped at the common range check. Relative to the old limited decoder, the refit added five possible starts across three parents and both racks, with no loss of possible reach on the other targets. It changed the first guarded arm command on 90 of 91 requests. Projection constrained 80 requests. These are calculated alternatives, and the 24 low grasps represent only six independent parents.

**The evidence supports testing the larger joint action range. It gives no decision advantage to the refit over the equally empowered old predictor.** Keep the deployed models unchanged. A fresh execution comparison must separate the contribution of the support from that of fitting new weights. Actual handoff, final placement, learned skill routing and autonomous revision remain separate gates. M2 remains open and Phase E stays sealed.

## Verification

The intervention design, assignments, worker and movie selection were registered before motion. The optical readout, supplemental forecast check and conditional fit were frozen during collection before opening the completed roster. The choice comparison was designed after the assigned study. The [verification receipt](verification.json) binds the artifacts. The audit reproduced all 96 trajectories' actor outputs and guarded writes from recorded sensor inputs in an independent replay, reproduced the grouped choice analysis, verified the regression suite and decoded all 1,516 video frames. No simulator truth was used for training, selection, inference or scoring here.
