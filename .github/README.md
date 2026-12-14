# ReviseWAM

**Learning what to predict when familiar skills meet new constraints**

A grasp can lift and carry a tab successfully but leave a finger in the way of a rack guide. ReviseWAM uses placement experience to reinterpret earlier pickups and forecast the hold before contact.

## ReviseWAM 2.0.1 · Start here for the expert review

**Read the [post-run diagnosis](../reports/revision-v2-diagnosis-20261214/README.md) alongside the [original experiment](../reports/revision-v2-20261214/README.md).** The [sealed 2.0.1 snapshot](https://github.com/Raedrus/revisewam/tree/de35c4b6fe97b902c5d2d23d96e2842db55a14dc) contains the implementation and evidence as first recorded. The later audit rechecks how the trials were counted and isolates the failures. All results are from simulation. M5 remains open.

The robot learned motor commands for GRASP, CARRY and PLACE from demonstrations and corrections. The executor supplied the order. The world model ranked three pickup offsets before contact. Each alternative ran separately in shuffled order. The selected offsets seated the tab on **5 of 16 menus** from eight draws, compared with 4 for the best fixed offset. Removing GRASP or CARRY imagination also gave 5. Watch the [IO pass](../reports/revision-v2-20261214/choice-io.mp4) and [OI miss](../reports/revision-v2-20261214/choice-oi.mp4) on the same draw.

| Review question | Where to look |
|---|---|
| What actually controlled the robot? | [Training and execution map](../handoff/V2_01.md), [actors](../training/revision_v2/actors.py), [executor](../training/revision_v2/executor.py), [isolated replay](../training/revision_v2_audit/provenance.py) |
| What did the world model predict? | [Architecture](../REVISEWAM_2_0_ARCHITECTURE_DESIGN.md), [dynamics and scorer](../training/world_model/models_v2.py), [model analysis](../reports/revision-v2-20261214/MODEL.md), [choice comparison](../reports/revision-v2-20261214/CHOICE.md) |
| Does the planner use the guides? | [Source RGB and model inputs](../reports/revision-v2-diagnosis-20261214/fixture.png), [matched substitutions](../training/revision_v2_audit/fixture.py). Swapping only the fixture image changed zero of 16 choices. |
| What went wrong with qualification? | [Jaw traces](../reports/revision-v2-diagnosis-20261214/jaws.png), [review images](../reports/revision-v2-diagnosis-20261214/judge.png), [sensor calculations](../training/revision_v2_audit/feedback.py). The original 13/42 visual wins become 10/42 under the later final-clearance rule, below the required 11. That rule also reverses the validation ranking. No checkpoint was reselected. |
| What taught the conditional seat head? | [Recorded causes](../reports/revision-v2-diagnosis-20261214/causes.json). All 24 negative examples following measured opening in old Pool B fit were withdrawal aborts or jaw reclosures. No clear withdrawal had a visually observed bad seat. |
| Can it choose the next skill? | The [2.0.2 addendum](../REVISEWAM_2_0_2_PROGRESS_ADDENDUM.md) and [offline prototype](../training/revision_v2_progress/) came after the experiment. The prototype never drove the filmed robot. |

The main open question is how to separate grasp and fixture effects from withdrawal failures, then test whether forecasting skill consequences improves decisions over direct stage recognition.

## Earlier experiment · Fixed-skill grip forecast confirmation

[Expert review guide](../handoff/CONFIRMATION.md) · [Frozen design](../plans/revision-confirmation.md) · [Implementation](../training/revision_confirmation/) · [Results](../reports/revision-confirmation-20261213/README.md) · [Paper draft](../reports/revision-confirmation-20261213/paper.md)

In a simulation with 36 fresh draws and 1,944 executed alternatives, gated retrieval seated 448/648 first choices in each seed. Frozen v3 seated 369/361/361. The gated policy retained all 317 protected v3 successes per seed. Unconditional retrieval reached 459 but lost 26 protected wins. The release applies only to the six tested right-station conditions. The original [v1.30 handoff](../handoff/V1_30.md) and [architecture master](../REVISEWAM_ARCHITECTURE_MASTER.md) describe the earlier snapshot.

![Paired confirmation results](../reports/revision-confirmation-20261213/comparison.png)

**Scope.** The robot selects an offset for fixed motor skills. A human designed the retrieval rule. Three simpler gated controls made exactly the same choices. The [ungraded video](../reports/revision-confirmation-20261213/live-demo.mp4) appears to show a failed seat after release. It illustrates execution and is excluded from all counts.

## Start with just Git

Clone on Linux with symlinks enabled. This check needs only Python 3.11 and the committed files.

```bash
git clone https://github.com/Raedrus/revisewam.git
cd revisewam
python3 -B handoff/check_v2.py
python3 -B training/revision_v2_audit/verify.py
sha256sum --quiet -c reports/revision-v2-20261214/SHA256SUMS
sha256sum --quiet -c reports/revision-v2-diagnosis-20261214/SHA256SUMS
python3 -B handoff/check_confirmation.py
python3 -B handoff/check_v130.py
```

The v2 checks verify saved records and the two file manifests. The last two commands check the earlier v1 studies. Git includes the [motor replay package](../reports/revision-v2-20261214/sensor-policies.zip), [pre-contact decision traces](../reports/revision-v2-20261214/pre-contact.json.gz), six videos and both reports. Full sensor replay and retraining need the lab archive, planner weights and pinned DINOv2 dependencies described in the [reproduction guide](../handoff/V2_01.md). The [v1.30 companion](../handoff/V1_30.md#restore-the-private-companion) predates both confirmation and v2.

| I want to inspect… | Start here |
|---|---|
| The original learning pipeline | [Model definitions](../training/world_model/models.py), [training](../training/world_model/train.py), [v3 repair](../training/breakaway_hold_repair_v3/) |
| How practice changes the forecast | [Phase 3B code](../training/revision_adaptation/), [experiment report](../reports/revision-adaptation-20261213/README.md) |
| When the robot uses memory | [Phase 3C routing](../training/revision_selective/routing.py), [ranking](../training/revision_selective/rank.py), [decision criteria](../training/revision_selective/gates.py) |
| Simulator and grading | [Rack scene](../sim/rack_scene.py), [skills](../training/rack_skills.py), [settled checker](../training/fixture_seat_evaluation/terminal.py) |
| Design history and evidence | [Protocols](../plans/), [reports](../reports/), [earlier project overview](../README.md), [original rack handoff](../handoff/README.md) |

The original root README is preserved because the December 12 source index checks its bytes. Its early cube examples have a different training pipeline.
