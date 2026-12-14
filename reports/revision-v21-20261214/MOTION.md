# Does changing a motor command change the prediction correctly?

On eligible one-tick interventions, the historical action-conditioned model predicted a small part of the measured response in all three skills. **PLACE has support for only one sign.** This result is a check on the learned local transition. The study stops before a task outcome and cannot establish better planning.

## Experiment

The [allocation](../../plans/revision-v21-impulse.json) crossed 12 independent reset parents, three skills and three command variants, charging all 108 starts. The live prefix used frozen GRASP and CARRY and the P1 PLACE ensemble. At a specified tick the [instrument](../../training/revision_v21/impulse_collect.py) computed all three bounded targets and sealed the model responses before applying one. The requested difference was ±7.5 mrad on arm coordinate 1 in zero-based indexing. A factual prefix can differ slightly across sibling executions. The measurement subtracts each sibling's own pre-command reading and then subtracts the nominal sibling's change.

The [frozen transition bank](../../training/revision_v21/impulse_model.py) comes from the historical 2.0 fits for seeds 17, 29 and 53. A nonactuating old-actor shadow produced the required PLACE embedding. Tip and gap come from public kinematics of the predicted joints. A separately trained command-blind network sees the same type of observations. Holding position, extrapolating measured velocity and instantaneously reaching the target supply three engineering comparisons.

## Joint response error

The unit is milliradians, lower is better. First average eligible signs within each parent. Intervals resample whole parents 10,000 times. An improvement is the comparator's error minus the command-conditioned model's error.

| Skill | Eligible signed comparisons / 24 | Parents / 12 | Both signs | Command | Blind | Hold | Velocity | Gain over blind, 95% interval |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| GRASP | 18 | 10 | 8 | 0.537 | 0.643 | 0.667 | 0.646 | 0.106 [0.092, 0.120] |
| CARRY | 16 | 11 | 5 | 0.780 | 0.888 | 0.846 | 0.841 | 0.108 [0.075, 0.161] |
| PLACE | 12 | 12 | 0 | 0.792 | 0.889 | 0.890 | 0.879 | 0.098 [0.082, 0.113] |

The direction was correct on a parent-weighted 95%, 82% and 92% of supported cases respectively. Blind controls were at 50%, 50% and 33%. All three individual seeds improved on their blind counterpart. Improvements in tip response were small, around 0.021, 0.006 and 0.020 mm respectively. The average achieved change was under 1 mrad in either direction. A correct sign alone says little about useful displacement.

Five GRASP and five CARRY comparisons failed matching. One GRASP, three CARRY and all twelve positive PLACE perturbations lay outside historical support. These appear in the [complete record](motion-probe.json). The PLACE estimate applies only to negative perturbations. The sample meets the eight-parent minimum for a descriptive check on each skill. No live option selection or revision used these results.
