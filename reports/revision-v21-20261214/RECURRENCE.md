# How much do the learned actors use their own memory?

The selected P1 system ran 24 GRASP, 24 CARRY and 24 PLACE invocations on the development screen. For this diagnostic the recorded sensors, previous target and command intent stay fixed. The GRU starts from its own initial state at each invocation. At later steps it either uses its own previous hidden state or resets to zero every tick. The unidirectional run receives no hidden-state corrections. Arm tolerances are 100 microradians per joint and finger tolerances are 20 micrometers per joint.

| Stage | Commands | Continuous state within tolerance | Reset state at entry | Reset state after entry |
|---|---:|---:|---:|---:|
| GRASP | 5,992 | 5,992 | 24/24 | 0/5,968 |
| CARRY | 2,759 | 2,759 | 24/24 | 0/2,735 |
| PLACE | 5,103 | 5,097 | 24/24 | 0/5,079 |

All 13,854 continuous-state event classes agreed. The reset test establishes that past observations influence the actual commands. A benefit for seating would require execution of a matched control. The recorded sensors still provide the true next input at every tick, so this experiment cannot establish prediction of future states or generalization to unseen actions.

## Explaining the six discrepancies

In the PLACE traces neither single-image versus batched visual encoding nor CPU versus GPU forward kinematics eliminated the six misses. Preserving the original image features and disabling TF32 in the batched recurrent decoding path brought all 5,103 commands within the original tolerances. The maximum finger difference fell from 40.42 to 2.09 micrometers and maximum arm difference fell from 40.80 to 0.924 microradians. Changing precision throughout the vision path too produced 60 misses. No variant changed an open request. These checks use the same trajectories after selection. They establish a numerical reproduction setting for offline comparisons. The original isolated worker separately reproduced all 84,632 screen commands bit for bit.

See [per-stage results](recurrent-probe.json), [input precision controls](recurrent-precision.json), [numerical controls](recurrent-math.json) and [independent policy replay](screen-policy-replay.json). This analysis never changed the live actor, the score or the assigned starts.
