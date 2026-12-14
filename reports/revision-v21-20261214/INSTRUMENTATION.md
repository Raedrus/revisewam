# ReviseWAM 2.1 development instruments

## What was actually learned

The incumbent has three separately trained, recurrent imitation policies. A sensor-based routine supplied training demonstrations. At execution the actor decodes arm increments and the desired jaw command from camera features, measured joints, the previous target, its recurrent memory and a public goal. The dispatcher applies joint and jaw limits and uses the actor's finish or abort scores. This experiment assigns an intent and invokes GRASP, CARRY and PLACE in order. It cannot demonstrate learned task sequencing.

This round holds the incumbent GRASP and CARRY actors, learned visual features, physical scene, CARRY compensation and arrival check fixed. Four variants refit the PLACE policy from a common parent. This includes the observation network, recurrent memory, trunk, arm, jaw and event heads. A change in executed arm motion is therefore possible. The phase comparison measures the effect of the training treatment on the deployed actor, including any resulting change in its state distribution.

| Arm | Jaw | Supervision | Opening memory | Eligible for promotion |
| --- | --- | --- | --- | --- |
| P0 | Original continuous output | Historical incumbent | None | Reference |
| P1 | Bounded continuous | Prefix | None | Yes |
| P2 | Discrete | Prefix | None | Yes |
| P3 | Discrete | Through measured withdrawal | None | Yes |
| P4 | Discrete | Through measured withdrawal | Measured confirmation fed as input | Yes |
| P5 | P3 with an open override | Identical P3 weights | Hard override | Never |

The discrete head predicts three scores. PLACE allows only the open and closed endpoints. The light-slide anchor belongs to grasping. Each learned treatment uses three predetermined seeds and an ensemble decision. P0 is a historical reference. Only the P1–P4 fits have equal update budgets. See the [motor plan](../../plans/revision-v21-place.json), [weight manifests and optimization histories](fit.json) and [inference worker](../../training/revision_v21/motor_worker.py).

## Experience and exceptions

We assigned 32 training starts. A host memory incident occurred with two simulator workers and other jobs resident. The kernel killed ChatGPT and Feishu processes. One isolated actor timed out after 97 GRASP commands, before reaching PLACE. That start remains a charged failure with no training queries. Its files and the remaining untouched assignments are recorded in the [interruption receipt](rollin-interruption.json). The remaining simulator work ran serially with memory checks and lower process priority for survival under memory pressure.

The first P1 fit was interrupted before saving a model. The [fit recovery receipt](fit-interruption.json) preserves the original progress records. The identical training job reproduced the logged steps 600 and 1,200. This consumed additional compute without replacing a physical start, changing a seed or choosing a new configuration.

The 31 complete training trajectories produced 4,825 sensor-only correction targets. Of those, 3,304 concern descent and 12 concern an opening transition. The remaining 1,509 cover release response, withdrawal, late motion and recovery. The imbalance matters. A policy can learn to keep an already open jaw open while still failing to initiate release.

The 140 parent demonstration trajectories and eligible current learner queries are training data. The [offline replay](actor-offline.json) uses two learner trajectories for plumbing checks. All scores in that replay concern training states. The separate validation allocation contains 144 assignments, comprising six arms on four reset draws, two racks and three intents. Four independent draws give a descriptive comparison with limited precision.

## Evidence boundaries

- [The event reducer](../../training/revision_v21/events.py) distinguishes an opening request, a measured opening, an uninterrupted gap, a clear final withdrawal and a settled visual judgment. A physical release is never inferred solely from a requested jaw position. A withdrawal abort cannot supply a negative geometric seating label.
- [The historical regression](M1.json) recovers 13 raw visual positives, ten final-clearance completions and nine uninterrupted positives among the original 42 starts. It preserves the two earlier rankings and the discrepancy between 19 opening requests and 18 confirmations.
- [The training readback](instrument.json) checked 17,187 proposal records, including 1,086 exact isolated replays. [The native check](actor_rollin_fit-native.json) decoded all 5,832 saved exposure pairs and reconstructed the actual 128-pixel model crops. A recording fault cannot be hidden by the presence of a valid end frame.
- [The recurrence check](feedback-check.json) reconstructed all 17,187 first commands to the registered tolerances of 0.1 mrad per arm joint and 0.02 mm per finger. All events agreed. It used the previous recorded actor memory, current measured sensors and calibrated kinematics. A learned transition must separately predict future observations and win an action comparison.
- [The rectangular vision check](view-check.json) exercised 31 real training observations and a frozen DINOv2 backbone. It preserved the original camera crops and K=0 predictions at zero residual on the GPU. The new layers were randomly initialized. No fixture generalization or learning claim follows.
- [The two-camera feasibility check](handoff-feasibility.json) found an acceptable independent geometric match on three of the 31 arrivals. The three-view measurement uses the comparison image only as a training or evaluation reference. The deployable estimator receives wrist, masked workspace and robot encoders.
- Simulator state is available only in scene setup and the separate scoring sink. The screening program reads sensor records and publishes the decision before the external scorer opens terminal states. The three-second diagnostic is absent from the learning and control interfaces.

## Reproduction boundary

All raw exposures, telemetry, weights, temporary environments and per-slot logs are under the local directory `outputs/revision-v21-20261214/`. These large artifacts and the parent training archives are outside the tracked source tree. Machine-readable summaries link the parent digests, assigned starts, models, observations and audit decisions. Running a fresh simulation is a new experiment. An interrupted assignment cannot be regenerated and substituted under its old identity.

## Recorded control and measurement costs

The 144 validation simulations averaged 14.94 seconds per attempt in this run. The median was 14.77 seconds and the 95th percentile 17.53 seconds, excluding cold startup and independent reanalysis. The [validation recording check](actor_valid-native.json) decoded 7,240 native RGB pairs from all 36 first-draw starts. Later draws have full action and sensor logs, camera crops and original boundary images. The video uses only the native first draw.

The bounded PLACE actor has 86,068 parameters, of which 61,824 were updated per fit. Each categorical variant has 88,132 parameters, of which 63,888 were updated. The standalone rectangular fixture module has 95,688 parameters. The K=0 and expanded K=1 placement modules have 370,815 and 621,303 parameters respectively, excluding the DINOv2 backbone, actors, dynamics, entry model and router. These component counts do not give the deployed system size.

The validation program wrote its complete sensor decision and then raised an equality error because the event record stores jaw dips as Python tuples while JSON reads them as lists. The [readback program](../../training/revision_v21/screen_readback.py) accepts only a byte-identical rerun of the full analysis from the sealed sensor records. It checks every dip value and then requires exact structural equality after restoring just that field's type. No new simulation is permitted for this incident.

The subsequent [live comparison](HANDOFF_LIVE.md) changed only the assigned CARRY-to-PLACE sensor check between its two arms. It recorded both checks on each available arrival and never changed the prescribed order of the skills.
