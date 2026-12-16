# ReviseWAM 2.2 · Learning to release from above the rack

**[Fresh motor qualification](QUALIFICATION.md) reached 58/84 physical seats versus 16/84 for original P1. M2 remains open over two lost sensor wins, including one physical miss.** [Watch the three paired examples](gain-and-retention.mp4).

[Study of the two lost wins](ISOLATION.md) · [WAM command replay and timing](BANK.md) · [All qualification trials](qualification-attempts.csv)

## Background
 The [previous learned motor screen](../revision-v22-20261215/README.md) recorded 17/84 confirmed seats with each CARRY policy. The old training routine waited for the fingers to reach a low tip height before opening. At some grips the rack obstructed that descent. A training demonstrator can instead align the held tab while the fingers are still above the guides and open from a stable pose. We tested that possibility on the original racks without changing the physics or the seven commanded grips.

[Watch the learned policies](learned-place-22mm.mp4) · [Training and development results](LEARNING.md) · [Watch every +22 mm demonstration](all-22mm-demonstrations.mp4) · [Check the 16 source identities](all-22mm-demonstrations.json) · [Inspect all 112 starts](clearance-demo-result.json)

The video starts at the measured handoff and shows the scripted training segment. The rack and hand crops are actual camera exposures. The last motion exposure stays on screen during settlement, followed by the settled comparison image. The labels report measured gripper clearance and the frozen blind RGB decision. There is no independent physical grade in this experiment.

## Feasibility on the unchanged racks

The [registered exploratory comparison](../../plans/revision-v22-clearance-demo.json) used four new reset parents. Each was crossed with two rack arrangements, seven assigned grasps and both teachers. This makes four independent groups. Every start counts. Learned GRASP and the two-axis CARRY ran until success, refusal or failure. The same sensor-based gate decided whether a demonstration could begin.

Both [teachers](../../training/revision_v22/clearance_teacher.py) estimated the held tab from two RGB views and joint readings. One corrected heading. The other also compensated tilt. Both aimed at the public station and required six consecutive stable pose measurements with possession before opening at a nominal 55 mm tip height. That height and the stability test belong exclusively to the training program. The learned policy must issue every release and withdrawal command itself.

| Teacher | Rack | Assigned | Admitted | Open and clear | Complete sensor wins |
|---|---|---:|---:|---:|---:|
| Heading | IO | 28 | 24 | 24 | 20 |
| Heading | OI | 28 | 24 | 24 | 21 |
| Heading and tilt | IO | 28 | 23 | 23 | 20 |
| Heading and tilt | OI | 28 | 20 | 20 | 18 |

The registered choice maximized the smaller rack win count, then preferred heading on a tie. **Heading alone scored 41/56** with a worse-rack total of 20. Heading and tilt scored 38/56 with a worse-rack total of 18. These small development counts establish examples that a policy could imitate. They cannot establish a reliable advantage for either method.

| Assigned offset and absolute height | Heading IO | Heading OI | Heading and tilt IO | Heading and tilt OI |
|---|---:|---:|---:|---:|
| −12, 13 mm | 4/4 | 3/4 | 3/4 | 2/4 |
| 0, 13 mm | 3/4 | 4/4 | 4/4 | 3/4 |
| +12, 13 mm | 4/4 | 4/4 | 4/4 | 4/4 |
| +12, 17 mm | 4/4 | 4/4 | 4/4 | 4/4 |
| +22, 13 mm | 3/4 | 4/4 | 3/4 | 3/4 |
| +32, 13 mm | 0/4 | 0/4 | 0/4 | 0/4 |
| +32, 17 mm | 2/4 | 2/4 | 2/4 | 2/4 |

The two outer commands with repeated examples on both racks were **(+22, 13)** and **(+32, 17)**. All 16 assignments of (+32, 13) stopped upstream. Their zeros remain in the denominator. They give no evidence about how PLACE would perform from a valid handoff.

[Independent upstream replay](upstream-replay.json) reproduced 27,307 learned GRASP and 12,267 learned CARRY decisions. The verifier checked all 62,399 actuator writes, including 18,730 teacher commands and 4,095 settlement holds. The separate teacher replay regenerated the actions from sensor observations. The equipment never supplied seating scores, contact state or true object pose to the learning or execution processes.

## Authorization and learning

The initial 112 starts were hash-sealed. Their summaries were inspected before a signed source ledger was in place. **They are exploratory only.** Their images, motor states and command targets are excluded from fitting. The [signed collection supplement](../../plans/revision-v22-signed-demonstrations.json) replaces the proposed training input in the earlier [pose protocol](../../plans/revision-v22-release-pose.json). The old exploratory pose fitting entry point is superseded. It was never run.

1. Allocate 56 fresh training assignments for the selected teacher. The [recorder](../../training/revision_v22/release_ledger.py) signs the allocation and then each completed sensor source before any learning. It rejects exact image reuse across parents and inspects flagged near matches using measured RGB localizations. No scores are collected.
2. Reconstruct the learned commands, observed handoffs and teacher decisions from all signed records. Fit a small predictor of measured tip pose immediately before the first opening request. Hold out one entire parent at a time, including both racks and every command. Compare with an average, arrival kinematics and shuffled camera observations. The prediction task measures whether the handoff can encode the demonstrated alignment. Its target comes from the same teacher, so success would establish no new physical discovery.
3. Under a separate [clone plan](../../plans/revision-v22-placement-clone.json), compare the P1 architecture with the ordinary reference against the same actor using a learned pose reference. That estimate enters only the pose-error features. The original goal stays fixed. There is no runtime waypoint solver or commanded opening height. Three independent GRUs predict eight-row chunks, bounded jaw targets and continue, finish and abort logits. Only the first row is dispatched. With the new reference disabled, the isolated decoder exactly reproduced all [32 previous training entries](decoder-parity.json).
4. Require fresh [learner practice](../../plans/revision-v22-placement-rollin.json) before [correction training](../../plans/revision-v22-placement-corrections.json). Only recorded sensor prefixes can generate training queries. A loss of possession can yield an abort label without inventing a motor target. Compare equal additional updates with demonstrations alone. A separate [development cohort](../../plans/revision-v22-placement-validation.json) may select a candidate using blind RGB and measured events.

No development selection certifies skill competence, a beneficial world-model decision, autonomous repair or an M5 result. The ordinary and challenged entries, motor and feedback gates, retention test, independent scoring and disjoint later phases remain mandatory. There has been no change to the [official architecture](../../REVISEWAM_2_2_ARCHITECTURE_DESIGN.md).

## Read-only verification

Run `python -B handoff/check_v22_release.py` from the repository root in the lab environment. Add `--full` for local raw archives and model files. Use `python -B -m training.revision_v22.release_run status` to inspect progress. Neither command launches simulation. The signing key stays outside the repository.
