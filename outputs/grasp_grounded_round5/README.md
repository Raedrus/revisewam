# Joint-space TD-MPC2 pickup and retention

## Held-out results

The updated planner achieved 16/16 sustained pickups and 16/16 terminal holds from home, with zero cube–wall and gripper–wall contacts. The previous online checkpoint achieved 0/16 on the same resets and contacted the wall with its gripper on 7/16. Median longest continuous qualifying hold for the updated planner was 6.0 seconds in a 10-second trial. Final cube center heights ranged from 16.1 to 16.6 cm. First runs of five consecutive close commands began between ticks 102 and 113; the runtime metric was computed from actual applied control targets.

| Development condition | Sustained pickup | Held at end |
|---|---:|---:|
| Full updated score | 6/6 | 6/6 |
| Neural-return term removed, actor proposals retained | 6/6 | 6/6 |
| Live hold estimate replaced by the training prevalence | 0/6 | 0/6 |

The unmodified neural model failed on the final layouts. The modified physical scoring with its live hold estimate accounts for the measured improvement. On the development panel the original neural return added no measured success-rate benefit. The actor proposals were present in the ablations, so their independent contribution remains unmeasured. The evaluator and a separate analysis checked the contact records and video length across 50 rollouts (15,000 ticks). [Synchronized video](final_01_comparison.mp4) · [Rollout summaries](results.json) · [Full updated rollout](evaluation/v1/native/final/final_01/video.mp4)

## Task and comparison

Both policies start the Franka arm at home and command seven bounded arm-joint increments and one gripper action at 30 Hz. The cube starts at rest, with both cameras in their round-2 positions. Six development layouts and sixteen new evaluation layouts are drawn over the same cube, pad and divider ranges used previously. Normal-reset pickup and retention are measured separately. The target is 12/16 in each measure. A pickup requires 15 consecutive ticks of gripper–cube contact above 10 cm, with the cube close to the fingers, finger closure, and zero external support or wall contact during those ticks. Retention applies the same physical test to the last 15 ticks of the 300-tick episode. The first held-out layout supplies the video. [Protocol](protocol.json) · [Frozen selection](final_selection.json)

## Model change

The reference is the frozen online TD-MPC2 checkpoint from round 4. Both versions use its normal joint-action MPPI search, three-tick horizon, six search iterations, warm start, and learned policy proposals. The modified version adds an action-conditioned model of physical motion to the candidate score. The original encoder, latent dynamics, actor, reward and Q-network weights remain frozen. This round fits the following auxiliary components:

- A joint-response model fits the next measured joint increment from the proposed motor increment and preceding measured joint velocity. Panda forward kinematics maps its predicted increments to changes in fingertip position and orientation. Training included the 192 matched branches and 48 online training episodes. The fitted response had 0.00058 rad per-component RMSE on these training transitions.
- A logistic outcome model estimates the chance of capture as a function of grasp offset, using 96 matched nominal, mildly displaced and large-miss training attempts. A second logistic model estimates whether the jaws hold the cube using current wrist-image colour features, the measured finger aperture and the preceding gripper command. Its supervision uses the training simulator's grasp proxy and finger gap. The physical evaluation uses recorded contact forces through PhysX contact flags.
- The workspace image at reset locates the cube using the existing visual model fitted on training layouts. The augmented scorer assumes the cube is initially resting on the tabletop at a known height, uses a top-down grasp objective, and estimates pickup and retention for this particular cube. It rewards fingertip alignment, clearance, lifting toward an 18 cm fingertip height, and continued gripping while the wrist observation and finger readings indicate an attached cube. The original TD-MPC2 return contributes a bounded residual when ranking candidates. These are task-specific, hand-designed scoring terms. The planner chooses each low-level arm and finger action jointly from its proposals using the combined score.

There is no recorded action retrieval, phase annotation, demonstration prior, timed gripper schedule or scripted IK controller at deployment. The live decision function consumes the two RGB streams, joint readings and its own recent control history. The fitted physical head receives scaled RGB features and joint kinematics. Training-time simulator object labels supply supervision. A full-episode countercheck on the designated layout injects false cube, phase, contact, skill and future-command annotations while preserving sensor values and planner randomness. [Implementation](../../training/grounded_joint_model.py) · [Fit provenance](fit.json) · [Deployment configuration and artifact hashes](runs/v1/model.json)

## Attribution tests

Each control uses the same six development layouts. The first sets the original neural-return score's weight to zero while retaining the TD-MPC2 actor proposals and MPPI. The second substitutes a constant training-set prevalence for the live wrist/joint estimate of whether the gripper holds the cube. These tests isolate parts of the scoring change. This evaluation covers fixed geometry and visual appearance with randomized placements, one trained model, and one matched planner seed.

## Loading the evaluated policy

Use the project's Isaac/torch environment and run from the project checkout. Construct one policy per episode so the first observed workspace image initializes the object location. Supply the RGB camera outputs and nine measured joint positions for each control tick. The output is the nine actuator targets in simulator joint order.

```python
from training.grounded_joint_model import GroundedJointPolicy, OUT
from training.online_pickup import read

configuration = read(OUT / "runs/v1/model.json")["config"]
policy = GroundedJointPolicy(configuration)
# Inside the control loop, after reading the real sensor streams:
target = policy.act(rgb, joint_positions)
```
