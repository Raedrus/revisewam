# Three-grasp breakaway check on Fixture A

8 December 2026 · Isaac Sim · right-side Fixture A · one matched reset block

The four proposed winners all seated after withdrawal. Each was the sole visible seat among the three executed candidates in its cell. All 12 branches lifted and arrived holding the tab. The eight losing branches withdrew holding it.

## Physical check

| Pickup | Lip | −12 mm | +12 mm | +32 mm |
|---|---|---|---|---|
| Free | Near | Seated | Retained | Retained |
| Free | Far | Retained | Seated | Retained |
| Stop present | Near | Retained | Seated | Retained |
| Stop present | Far | Retained | Retained | Seated |

The targeted stop-plus-far +32 mm branch lifted, arrived with a wrist-estimated offset of +10.1 mm, and seated visibly inside both stops after gripper withdrawal. Its fingertip traveled 24.6 mm during breakaway. The same +32 mm command failed with the stop plus near lip and in both no-stop cells.

This grid reused the existing v2 executor. It commands a 28 mm stroke and estimates the held offset from two image edges. Encoders measured 24.6–25.0 mm of stroke across the stopped branches and about 27.1 mm across the free branches. The earlier 24 mm-command implementation used a different wrist estimator and left the stopped +12 mm grasp perched in the near-lip cell. The v2 controller seated it in this grid. These runs do not isolate which v2 change mattered.

## Pre-pickup rules

| Rule | Clean first-pass seats across four cells |
|---|---:|
| Best constant grasp | 2/4 |
| Best mapping using lip only | 2/4 |
| Best mapping using stop only | 2/4 |
| Rigid rule, estimated hold = commanded offset | 2/4 |
| Stop-aware RGB geometry | 4/4 |

The constant and single-cue entries are upper bounds computed from the matched branches. The rigid rule uses the RGB-observed lip to set a target hold of −12 mm for near and +12 mm for far. The stop-aware rule uses the same target and reads the green stop from the starting workspace RGB. It subtracts a fixed 24 mm from each predicted hold when the stop is visible, then chooses the candidate closest to the target hold. For stop-plus-far this gives a predicted +8 mm hold for the +32 mm candidate, closest to the +12 mm target. The rule used neither future frames nor the trial condition labels. Its 4/4 matches the best executed choice per cell.

## Sensor provenance and scope

The executor used fixed workspace RGB, wrist RGB and measured encoders. The side camera was synchronized and recorded for scoring. I labeled held lift and arrival from wrist RGB plus the logged encoder gates. I scored clean seating from shuffled RGB panels showing the workspace and far-end views after withdrawal and settling. The simulator supplied the prescribed reset and contacts through physics. Runtime decisions and scored labels used public observations.

At the extreme grasps, the two-edge wrist estimator sometimes saw only one end of the tab. The wrist housing hid an end on both free +32 mm branches, where the estimate returned +41.3 mm. On stopped −12 mm branches an end extended below the wrist image. Treat these numeric estimates as unreliable, particularly if using them to build grip supervision. The placement outcomes establish the unique winners with this executor and camera rig on the tested resets. The relative contributions of physical clearance and estimation error to the rejected extreme grasps were not isolated. One reviewer scored the 12 completed trials. A partially recorded free-far rollout was interrupted by the combined launcher and preserved separately. The free-far cell was rerun to completion.

Spec 1 passed the nominal Fixture A physics check. The binary stop and lip cues already determine a successful action on these four cells for a simple pre-pickup policy. This panel therefore gives no headroom for a learned selector to improve first-pass seating. It is a mechanism check. Pool A, Pool B, and the frozen Fixture B evaluation were outside this run.

[Terminal RGB grid](settled-grid.jpg) · [Per-trial outcomes](reviewed-results.csv) · [Frozen protocol](protocol.json) · [Targeted +32 mm far-end video](trials/stop-far-r1-g+32/outcome.mp4)
