# Fixture A terminal ground-truth scoring

**The third recorded clip remains a failure.** The RGB shows the end of the tab raised after release, withdrawal, and settling. That clip saved RGB and joint encoders. Its exact tab pose is unavailable. The new evaluator reads the true settled tab pose for fresh executions. It scored 6/18 placements seated in the focused audit.

[Original third replay and frame evidence](../breakaway-hold-repair-v3-replay/TROUBLESHOOTING.md)

## Terminal rule

At the settled tick after withdrawal, transform the tab’s eight bottom vertices from its PhysX root-link frame to world coordinates using the reported orientation. Measure each vertex relative to the measured upper face of the fixture seat. The right-side Fixture A floor was 9 mm above the world origin, and the opening bounded by the stops and guides measured 94 × 28 mm.

A success requires every bottom vertex within ±1.5 mm of the floor and at most 1.5 mm of height spread. It also requires the footprint within the opening to 0.5 mm, the keyed end facing correctly, a stationary tab, and a clear, open gripper. The original model choices and the motion executor remain separate from ground-truth scoring. [Evaluator](../../training/fixture_seat_evaluation/terminal.py) · [Scoring protocol](protocol.json)

## Fresh matched executions

| Setting | Capture | Grasp command | Terminal result | Highest bottom vertex above floor (mm) |
| --- | --- | ---: | --- | ---: |
| IO | sampled | -12 | failed | 75.362 |
| IO | sampled | +12 | failed | 87.152 |
| IO | sampled | +32 | seated | 0.000 |
| IO | sparse | -12 | failed | 76.760 |
| IO | sparse | +12 | failed | 86.479 |
| IO | sparse | +32 | seated | 0.000 |
| IO | video-1 | -12 | failed | 77.019 |
| IO | video-1 | +12 | failed | 87.710 |
| IO | video-1 | +32 | seated | 0.000 |
| IO | video-2 | -12 | failed | 76.117 |
| IO | video-2 | +12 | failed | 86.395 |
| IO | video-2 | +32 | seated | 0.000 |
| OI | sampled | -12 | failed | 75.795 |
| OI | sampled | +12 | seated | 0.000 |
| OI | sampled | +32 | failed | 86.447 |
| OI | sparse | -12 | failed | 75.567 |
| OI | sparse | +12 | seated | 0.000 |
| OI | sparse | +32 | failed | 86.107 |

The chosen IO +32 mm branch seated in all four fresh executions, including two using the original video recording path. OI +12 mm seated in both runs. The earlier video replay remains a distinct, visually observed failure. The new ground-truth readings apply to the fresh trials.

## Arrival comparison for IO +32 mm

| Execution | RGB-estimated hold (mm) | RGB-estimated depth (mm) |
| --- | ---: | ---: |
| earlier failed video | 9.77 | -11.05 |
| sampled | 8.28 | -9.40 |
| sparse | 8.87 | -10.00 |
| video-1 | 8.28 | -9.40 |
| video-2 | 8.28 | -9.40 |

The original failed video arrived lower in the jaws and farther along the tab than the four fresh executions. That comparison gives a measurable difference to investigate. It leaves the exact contact that caused the perch unresolved.

Seven regression tests passed, including a flat seat, a released but perched tab, a reversed tab, and a tab retained in the jaws. All 18 verdicts were recomputed from their saved terminal states and matched the saved results. [Per-trial terminal states and results](summary.json) · [Test output](logs/pytest.log)
