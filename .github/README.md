# ReviseWAM

**Learning what to predict when familiar skills meet new constraints**

A grasp can lift and carry a tab successfully but leave the gripper in the way when the tab reaches a rack. ReviseWAM uses placement experience to reinterpret earlier pickups, forecast the grip before contact and choose an offset for the current destination. GRASP, CARRY and PLACE remain fixed sensor-guided routines.

## Latest experiment · Grip forecast confirmation

[Expert review guide](../handoff/CONFIRMATION.md) · [Frozen design](../plans/revision-confirmation.md) · [Implementation](../training/revision_confirmation/) · [Results](../reports/revision-confirmation-20261213/README.md) · [Paper draft](../reports/revision-confirmation-20261213/paper.md)

In a simulation with 36 fresh draws and 1,944 executed alternatives, gated retrieval seated 448/648 first choices in each seed. Frozen v3 seated 369/361/361. The gated policy retained all 317 protected v3 successes per seed. Unconditional retrieval reached 459 but lost 26 protected wins. The release applies only to the six tested right-station conditions. The original [v1.30 handoff](../handoff/V1_30.md) and [architecture master](../REVISEWAM_ARCHITECTURE_MASTER.md) describe the earlier snapshot.

![Paired confirmation results](../reports/revision-confirmation-20261213/comparison.png)

**Scope.** The robot selects an offset for fixed motor skills. A human designed the retrieval rule. Three simpler gated controls made exactly the same choices. The [ungraded video](../reports/revision-confirmation-20261213/live-demo.mp4) appears to show a failed seat after release. It illustrates execution and is excluded from all counts.

## Start with just Git

Clone on Linux with symlinks enabled. This check needs only Python 3.11 and the committed files.

```bash
git clone https://github.com/Raedrus/revisewam.git
cd revisewam
python3 -B handoff/check_confirmation.py
python3 -B handoff/check_v130.py
```

The first check reproduces the latest ranking and paired comparison from saved scores and grades. The second checks the earlier 504-attempt Phase 3C study. Both run without weights. The [v1.30 companion](../handoff/V1_30.md#restore-the-private-companion) predates confirmation. The newest raw simulator records and deployment package remain separate from Git.

| I want to inspect… | Start here |
|---|---|
| The original learning pipeline | [Model definitions](../training/world_model/models.py), [training](../training/world_model/train.py), [v3 repair](../training/breakaway_hold_repair_v3/) |
| How practice changes the forecast | [Phase 3B code](../training/revision_adaptation/), [experiment report](../reports/revision-adaptation-20261213/README.md) |
| When the robot uses memory | [Phase 3C routing](../training/revision_selective/routing.py), [ranking](../training/revision_selective/rank.py), [decision criteria](../training/revision_selective/gates.py) |
| Simulator and grading | [Rack scene](../sim/rack_scene.py), [skills](../training/rack_skills.py), [settled checker](../training/fixture_seat_evaluation/terminal.py) |
| Design history and evidence | [Protocols](../plans/), [reports](../reports/), [earlier project overview](../README.md), [original rack handoff](../handoff/README.md) |

The original root README is preserved because the December 12 source index checks its bytes. Its early cube examples have a different training pipeline.
