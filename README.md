# ReviseWAM

**Learning What to Predict When Familiar Skills Meet New Constraints**

A Franka Panda brings the same GRASP, CARRY, and PLACE routines from an open tabletop to a tight rack. On the tabletop, all 180 recorded pickups lifted the tab and carried it to its destination. At the rack, two grasps that both deliver the tab can have different outcomes. One lets the tab seat flush, while the other leaves a finger in the way of a guide. Transport success alone gave the robot little reason to predict that difference.

ReviseWAM is a world-action model that uses placement experience to revise what it forecasts **before pickup**. It learns from two separate collections of experience in Isaac Sim.

1. **Learn what matters at placement.** The placement dataset starts with a tab already held in the gripper. From wrist RGB, finger encoders, a view of the requested nest, and seating outcomes, the model learns a compact representation of the hold that helps predict whether the tab will seat.
2. **Revisit earlier pickups.** The tabletop recordings contain no rack, but each includes a wrist view after transport. Applying the learned grip reader to those old observations gives the model a new training target. For each candidate grasp, it learns to forecast the placement-relevant hold from the sensors and command available before pickup.
3. **Choose a grasp for the destination.** Given the current pickup and nest views, joint encoders, and a commanded destination, the model ranks three candidate grasps by predicted lift, arrival, and seating success. The same sensor-guided motor routines execute the chosen grasp. The revision changes the prediction used to make that choice.

## Getting started

- **Run a recorded decision on your machine.** Follow the [researcher handoff](handoff/README.md) for the environment, companion data archive, replay check and training command.
- **Read the method.** The [development ledger](DEVELOPMENT.md) describes both training pools, the grip reader, the fixture encoder, and the pre-pickup forecast. The [architecture design](docs/architecture-review/DESIGN.md) records the original proposal.
- **Read the evidence in order.** See the [Fixture A repair](outputs/breakaway-hold-repair-v3/results/REPORT.md), [Fixture B transfer](outputs/fixture-b-zeroshot-v1/results/REPORT.md), then the [Fixture C confirmation](outputs/fixture-c-milestone2-v1/results/REPORT.md). The C experiment stopped when its proposed failure did not recur at the precommitted frequency.
- **Explore the literature.** The [reading notes](Paper%20Notes/obsidian/Dashboard.md) are in the checkout. The companion archive includes the offline dashboard, figures and available PDFs.
- **Find the code.** Start with [model definitions](training/world_model/models.py), [training](training/world_model/train.py), [production data collection](outputs/full-pool-collection-v2/collect.py), [motor skills](training/rack_skills.py) and [Fixture C inference](training/fixture_c_milestone2/decision.py).

## Earlier tabletop simulation

A Franka Panda with a two-finger gripper faces a 5 cm orange cube, an 11 cm blue divider, and a green goal pad. The task is to carry the cube over the divider and release it inside the marked **7 × 7 cm square**. Its inner edge defines the goal. The cube’s entire footprint must remain inside for the last 0.5 s and the cube must settle on the pad after release. This check uses the measured cube orientation, so a rotated corner counts. A fixed, angled RGB camera sees the workspace. A second camera rides on the Panda hand. World coordinates are in metres, with +Z up and the tabletop at z = 0.

## Run the scene

```bash
# From the root of your ReviseWAM checkout
./run_scene.sh          # headless capture and checks
./run_scene.sh --gui    # capture, then keep the Isaac viewport open
```

The launcher uses `/home/rae/miniconda3/envs/lab/bin/python`, with Isaac Sim 5.1 and Isaac Lab. To use another compatible installation, set `ISAAC_PYTHON` to its Python executable. The scene uses CPU PhysX and GPU RTX rendering. `--output`, `--width`, and `--height` override the capture directory and resolution.

The headless run settles the cube, captures both cameras, moves the shoulder, and captures both again. It checks that the cube rests on the table and projects inside both views, both cameras produce RGB images, the workspace camera stays fixed, and the wrist camera follows the configured hand mount. It prints `SCENE_OK` after an episode reset also restores the arm, cube, and wrist camera to their starting positions.

Find `workspace.png` and `wrist.png` in `outputs/scene_smoke/`. The `_after.png` files show the same views after the shoulder motion. `scene.json` records the joint order, poses, simulation timestamps, calibration matrices, and world poses of both cameras. Camera orientation uses ROS optical axes (right, down, forward) and quaternion order `(w, x, y, z)`.

### Long-tab rack scene

Use the rack preview to inspect the loose 90 × 24 × 12 mm tab and the receiving nest from the same paused physics tick. The 72° front workspace camera sees the requested opening. The symmetric hand-mounted camera looks between the open fingertips. Previewing holds the arm at a fixed pre-pickup pose.

```bash
./run_scene.sh --fixture A --rack-side right --lip-end near --width 1280 --height 960
```

Change `--lip-end` to `far` to move the brass jaw obstruction along the opening while keeping the rack on the same side. Change `--rack-side` to `left` to move the whole rack. `--tab-yaw` sets the initial tab angle in degrees. Fixture B has a different base footprint and guide spacing for the planned transfer comparison. Add `--gui` to inspect the scene interactively.

Each layout writes raw `workspace.png`, `wrist.png` and a capture receipt under `outputs/fixture-preview/`. The preview establishes camera visibility before pickup. Grasp-dependent interference and seating after withdrawal require executed trials. [Fixture A camera pair](outputs/fixture-preview/fixture-A-camera-pair.png) · [Lip configurations](outputs/fixture-preview/fixture-A-lip-views.png)


### Wrist camera calibration

New scenes use `symmetric_v2`. The 19 mm sensor is rigidly mounted at hand-frame `(0.100, 0.000, 0.025)` m. Its optical axis passes through `(0, 0, 0.1034)` m, the nominal midpoint of the two inner finger pads. Image right points along negative hand Y, parallel to jaw travel. This puts the open jaws on opposite sides of the image center. At closure, the fingers touch the cube on its sides and the cube partially covers their inner surfaces.

The historical 100-episode pilot and first TD-MPC2 checkpoint used `oblique_v1`. Use `./run_scene.sh --wrist-profile oblique_v1` to inspect that mount. Round-1 evaluation selects it explicitly. New collection plans store the wrist profile per trial and preserve it on resume; untagged pilot trials use the original oblique mount. New episode manifests store the wrist parent, hand-local pose, and lens under `wrist_mount`. [Symmetric wrist grasp images](outputs/round1_diagnosis/symmetric_wrist/symmetric_grasp.jpg) · [Two-camera rollout](outputs/round1_diagnosis/symmetric_wrist/episode/episode.mp4)

## Record a task episode

`./run_scene.sh --record outputs/captures/my_episode` records one scripted pick, lift, transfer over the divider, placement, and retreat. Supply a new directory for each recording. FFmpeg encodes both views from the same simulation ticks.

Use `--cube-offset X Y` to shift the initial cube and `--place-offset X Y` to shift the controller’s placement target relative to the square centre (metres, world axes). The square stays fixed on the pad. In each new `episode.json`, `final_goal_margin_m` measures the distance from the outermost projected cube corner to the closest inner edge. A positive margin means the whole cube fits; a negative margin measures the overhang. Episode 001 was scored against the whole pad. Episodes 002–004 used the earlier 12 cm square. Read the recorded goal dimensions from each episode manifest when comparing results.

Play `episode.mp4` for a side-by-side preview with phase labels. The lossless `rgb.mkv` contains the two original camera images side by side, workspace on the left and wrist on the right. Each line in `trajectory.jsonl` corresponds to one video frame and gives its applied joint target, measured joint positions, cube pose, and wrist-camera pose. `episode.json` contains camera calibration, phase boundaries, minimum cube clearance over the divider at the recorded ticks, and final placement checks.

## Control and observations

Start Isaac with `AppLauncher(enable_cameras=True)` before importing `CarryScene`. One control step advances four 120 Hz physics ticks, giving a 30 Hz control rate.

```python
from sim.scene import CarryScene

scene = CarryScene()
scene.reset()  # restores the arm and cube and resets the control step counter
q = scene.robot.data.default_joint_pos.clone()  # shape (1, 9)
q[:, scene.robot.joint_names.index("panda_joint1")] -= 0.1
scene.step(q)
obs = scene.observe()
workspace, wrist = obs["rgb"]["workspace"], obs["rgb"]["wrist"]
```

Targets follow `scene.robot.joint_names` in order, `panda_joint1` through `panda_joint7` (radians), then `panda_finger_joint1` and `panda_finger_joint2` (metres). Each observation contains the control `step`, measured `joint_positions`, and two RGB NumPy arrays of shape `(480, 640, 3)` by default, with `uint8` channels. Both images correspond to the same control tick.

## Robot asset

`sim/assets/panda.usd` packages the flattened Isaac Lab model `Robots/FrankaEmika/panda_instanceable.usd`. It was copied from the local `SOA/simulation/soa_dualarm/assets/derived/panda_flat.usd` cache. Its SHA-256 is `392a9ba50b7548c7b6f077323ec32c1de36e8f5c87ab881ffdca7a5b79c96b96`.

## Task 1 labeled pilot

Run `python3 -m sim.collect outputs/task1_pilot_100 --workers 3` to collect or resume the saved 100-episode plan. The 60 nominal attempts use independently varied cube and pad locations and divider heights. The 40 consequence attempts reuse ten layouts, each with centered and offset grasps and high and low carry paths. The paths repeat a matched pickup before the transfer. A failed pickup or blocked waypoint ends the attempt and preserves its footage. The seven earlier review recordings are outside this pilot.

The plan splits **whole layouts** into train, validation, and test (80/10/10 episodes). The global `segments.csv` indexes inclusive frame ranges by skill and split. After the audit, `phases.csv` indexes the corresponding fine-grained ranges, including individual grasps and lifts. Each `episode.json` also lists finer phase ranges, and each row in `trajectory.jsonl` has a `skill` and `phase`.

| Skill | Recorded phases |
|---|---|
| setup | Start (initial hold) |
| pick | Approach, Descend, Grasp, Lift |
| carry | Set carry height (when needed), Cross divider |
| place | Lower, Release, Retreat, Settle |

For behavior cloning, select training-split skill segments with `use_for_behavior_cloning=true`. The frame records the state **after** its command: pair the previous frame's observations with the current frame's `joint_target_applied`. The current row's skill labels that action. Exclude frame zero from action pairs. Preserve all attempts, including early exits, for consequence modeling. Contact and outcome fields are simulator supervision.

Each camera pair corresponds to four consecutive 120 Hz physics steps. `contact_substeps` stores the four contact bitmasks in time order. Bit values are cube–wall 1, gripper–wall 2, cube–gripper 4, cube–table 8 and cube–pad 16. Gripper covers the hand and both fingers. Logged contact pairs come from PhysX. `cube_held` is a geometric proxy: the cube centre lies within 4.5 cm of the nominal grasp centre in the hand frame and both fingers are below 3.5 cm aperture each. The signed position of the cube in the hand frame and its contact with the gripper are also recorded. Skill outcomes describe executed segments. A skipped skill has no segment.

After collection, run `python3 -m sim.audit_collection outputs/task1_pilot_100` to verify both videos per episode, trajectory/skill alignment, contact summaries, paired lift poses, and layout isolation. Results are written to `audit.json`.

## Current TD-MPC2 training

Run this from the checkout. The isolated dependencies match the versions in the upstream environment file.

```bash
lab=/home/rae/miniconda3/envs/lab/bin/python
deps="$PWD/outputs/tdmpc2-native-archive/deps"
"$lab" -m pip install --target "$deps" --no-deps 'torchrl==0.8.1' 'tensordict==0.8.3'
PYTHONPATH="$deps" "$lab" -m training.tdmpc2_train outputs/tdmpc2-native-archive/new-run
```

This is offline fitting from scratch on the synchronized 30 Hz Task 1 rig-2 archive. It uses the official TD-MPC2 replay buffer, learner and planner at revision `332f19e4`. The Panda adapter stacks three successive workspace and wrist RGB pairs and adds measured joints through a learned fusion layer. The archive supplies one applied robot action per transition. Simulator geometry and contacts produce the scalar three-second unsupported hold reward. Camera frames and robot readings are the only observation fields. The training split is fixed by the source index and the run saves the exact episode list and a reload-checked checkpoint.

## Historical TD-MPC2 experiments

The modules below reproduce prior experiment artifacts. The current training entry point is `training.tdmpc2_train`.

### Original pixel input experiment

`training/tdmpc2_rgb.py` prepares the audited episodes for the upstream single-task pixel model. The raw cameras live in `rgb.mkv`. Split each frame into workspace and wrist RGB, resize each view from 640 × 480 to 64 × 48 with area averaging, and pad eight rows above and below to preserve aspect ratio. Store each synchronized pair as six uint8 channels. At sampling time, stack the last three pairs oldest first to form an 18 × 64 × 64 observation. At the start of an episode, repeat its first frame for missing history. The upstream encoder applies the random shift and converts pixel values with `x / 255 - 0.5`.

Replay windows stay within one episode and one dataset partition. A transition from frame t to frame t+1 uses the command on row t+1. Nine joint commands are scaled to the policy action range using the extrema of the 80 training episodes. For this baseline a strictly successful completion earns +1 at the last transition; all other rewards are zero. A controller timeout truncates the episode. Skill, contact, and goal-margin annotations remain available in the source recordings as supervision for separate experiments.

The prepared cache is in `outputs/task1_tdmpc2_rgb64`. The upstream checkout used here is in `outputs/upstream/tdmpc2-332f19e4`, commit `332f19e4aba4bffe2dc736f45ea7f7bdc585903a`. Run the short hardware check from the project root:

```bash
/home/rae/miniconda3/envs/lab/bin/python training/tdmpc2_rgb.py smoke \
  outputs/task1_tdmpc2_rgb64 outputs/upstream/tdmpc2-332f19e4 \
  --batch-size 256 --timed-steps 200 --device-replay
```

This measures native TD-MPC2 optimizer updates from random initialization. Throughput includes replay sampling after preload. Rollout evaluation and checkpoint writing are outside the timed region. The script stores measurements in the cache. To regenerate the RGB cache, run the same script with `prepare outputs/task1_pilot_100 NEW_CACHE_DIRECTORY`.

## Offline training round

The first 5,000-update TD-MPC2 run, its held-out Isaac videos, and the ground-truth input audit are in [the round 1 report](outputs/task1_tdmpc2_round1/README.md). To reproduce the fit in a new directory, use `/home/rae/miniconda3/envs/lab/bin/python -m training.train_pilot NEW_RUN_DIRECTORY`. The evaluation uses the final checkpoint, fixed train-only action ranges, and one 600-tick MPC rollout per unique validation layout. `training.audit_pilot_inputs` checks cached camera images, replay timing, normalization and split isolation.

### Round 2 camera, collection and controller

The fixed workspace camera for new scenes is now `front_oblique`, aimed at the tabletop task from (0.9791, −0.2817, 0.4915) m. To reproduce round 1, select `--workspace-profile wide_diagonal --wrist-profile oblique_v1`. The round-1 evaluator explicitly uses both historical mounts.

`training.rerender_pilot` replays the 100 original control traces, verifies measured joints, cube pose and contact masks, and records synchronized images from the revised calibration. `training.expand_rig2` adds training-only trials and rebuilds the segment indices. `training.audit_rig2` checks video frame counts, sensor pose, segment and command alignment, physical replay identity and layout split membership. The resulting dataset lives in `outputs/task1_rig2`.

Use the Isaac Python runtime with `python -m training.round2 prepare` followed by `python -m training.round2 train`. The second model fuses RGB history with measured robot joints, predicts local joint increments and uses one shared gripper command. Fixed validation windows compare recorded-action dynamics against shuffled actions and latent persistence. Rare terminal rewards are evaluated against controls with balanced class weighting. The [selection protocol](outputs/task1_round2_protocol/selection.md) records checkpoint and rollout criteria. `training.round2_panel_driver` runs native MPC and, conditional on validation failure, an image-conditioned demonstration prior with and without learned MPC reranking. The latter prior learns camera-conditioned reference trajectories; it uses demonstration phase labels only during fitting and a learned nominal timing schedule at deployment.

The [round 2 physical evaluation](outputs/task1_tdmpc2_round2/README.md) links the selected weights, matched rollout videos, checkpoint diagnostics and physical success counts.

The [joint-space pickup and retention experiment](outputs/grasp_grounded_round5/README.md) compares the previous online TD-MPC2 checkpoint with physically grounded candidate scoring on sixteen fresh normal resets.
