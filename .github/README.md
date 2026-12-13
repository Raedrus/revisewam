# ReviseWAM

**Learning what to predict when familiar skills meet new constraints**

A grasp can lift and carry a tab successfully but leave the gripper in the way when the tab reaches a rack. ReviseWAM uses placement experience to reinterpret earlier pickups, forecast the grip before contact and choose an offset for the current destination. GRASP, CARRY and PLACE remain fixed sensor-guided routines.

**13 December 2026 · v1.30 research snapshot**

Start with the [collaborator handoff](../handoff/V1_30.md), [architecture master](../REVISEWAM_ARCHITECTURE_MASTER.md) and [latest experiment](../reports/revision-selective-20261213/README.md). The master Markdown is current. The master PDF is the historical v1.8 edition.

![Phase 3C support check and first-choice seating](../reports/revision-selective-20261213/selection.png)

Frozen v3 remains the incumbent. The candidate for independent confirmation is **distance-gated retrieval**. It seated 97/144 in each seed and retained all 62 protected wins in development. Unconditional retrieval reached 104/144 but lost three of those wins. All seeds and policies shared the same executed alternatives. The separate 10 mm challenge exposed a limitation of the measured-grip scorer. No subsequent confirmation, promotion or hardware run is claimed.

## Start with just Git

Clone on Linux with symlinks enabled. This check needs only Python 3.11 and the committed files.

```bash
git clone https://github.com/Raedrus/revisewam.git
cd revisewam
python3 -B handoff/check_v130.py
```

The check verifies the Git-side Phase 3C hashes and recounts choices against the 504 archived branch grades. It does not run the neural models. For model replay, obtain the [private companion and restore instructions](../handoff/V1_30.md#restore-the-private-companion).

| I want to inspect… | Start here |
|---|---|
| The original learning pipeline | [Model definitions](../training/world_model/models.py), [training](../training/world_model/train.py), [v3 repair](../training/breakaway_hold_repair_v3/) |
| How practice changes the forecast | [Phase 3B code](../training/revision_adaptation/), [experiment report](../reports/revision-adaptation-20261213/README.md) |
| When the robot uses memory | [Phase 3C routing](../training/revision_selective/routing.py), [ranking](../training/revision_selective/rank.py), [decision criteria](../training/revision_selective/gates.py) |
| Simulator and grading | [Rack scene](../sim/rack_scene.py), [skills](../training/rack_skills.py), [settled checker](../training/fixture_seat_evaluation/terminal.py) |
| Design history and evidence | [Protocols](../plans/), [reports](../reports/), [earlier project overview](../README.md), [original rack handoff](../handoff/README.md) |

The original root README is preserved because the December 12 source index checks its bytes. Its early cube examples have a different training pipeline.
