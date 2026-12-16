# What an 85% target would cost

[Signed calculation](planning.json) · [Source](../../training/revision_v23/budget.py) · [Retired starts](lineage.json) · [Admission rule](../../training/revision_v21/admission.py)

An 85% target has a testable interpretation here. Suppose one of the five challengers really helps, and suppose the frequencies of rescued starts and lost wins are known. How often would that fixed challenger pass the changed-task gain and protected-task retention tests in both selection and independent verification?

This calculation uses **no observed success rates** from C0 or I-10. It grants complete paired measurements, independent starting setups, no competition from a stronger challenger, and a KEEP win on every protected setup. Extra coverage, discovery and other gates can reduce the probability of advancing. No publication probability is assigned.

## Conditional power

Each row gives the smallest total number of independent starting setups for at least 85% joint power under the stated assumptions, optimized over integer allocations. The last column gives the largest modeled pass probability with at most 462 remaining setups and 1% protected loss. Even 462 is an upper bound.

| Changed-task rescues | Changed-task losses | Required with 0% protected loss | Required with 1% protected loss | At most 462, 1% protected loss |
|---:|---:|---:|---:|---:|
| 25% | 10% | 944 | 1,464 | 0.55% |
| 25% | 5% | 557 | 1,014 | 6.11% |
| 25% | 2.5% | 452 | 882 | 13.98% |
| 30% | 10% | 670 | 1,155 | 2.97% |
| 30% | 5% | 461 | 897 | 12.80% |
| 30% | 2.5% | 393 | 812 | 22.46% |

A rescue is a challenger win on a KEEP loss. A loss is a KEEP win that the challenger loses. Both rates use all changed-task parents in their denominator. Distinguish these from the lost-win rate on the separate protected panel.

For example, under 25% rescues, 10% losses and 1% protected loss, the calculation uses 443 changed and 372 protected setups for six-arm SELECT, then 356 changed and 293 protected setups for two-arm VERIFY. That is **1,464 setups and 6,188 executions** for one competition, before any fit, monitors, qualification, alternatives audit or final confirmation. Optimizing the number of parents and optimizing run time are different objectives.

## Calculation and limitations

- SELECT uses five challengers and VERIFY uses one. In either phase with k challengers the one-sided exact bound has tail probability 0.05 / (6k).
- Sum the multinomial probability over counts where the lower bound on rescues exceeds the upper bound on losses. For an independent protected panel sum the binomial probability that the exact loss upper bound is at most 5%. Multiply the four factors under the stated independence assumption. Enumerate discrete panel splits and check that truncation cannot hide a smaller design meeting the target.
- After C0, exclusions fully cover 186 of 648 bins in the inherited ±5 mm by ±6 mm, ±5.9° pickup-start envelope. The remaining 462 cannot all be assumed attainable or independent. C0 used two starting setups irrespective of the number of commands and repeats.
- A prospective lattice extends XY to ±12 mm in 1.5 mm steps and uses yaw ±5.6° in 1.4° steps. Of 2,601 lattice points, 2,034 lie outside the inherited position box. A total of 2,006 satisfy the inherited separations, exact exclusions and nominal projection checks for the tab and both possible fences. Minimum crop margins are 37.5 workspace and 76.0 wrist pixels. The camera calculation uses public design dimensions, calibration and nominal preview joints.
- Those 2,006 positions are unallocated. They demonstrate geometric capacity only. Occlusion, grounding, actuator range, observational distinctness, task opportunity, success of the frozen skills and independence all remain untested there. No position from this list can silently enter an existing evaluation population.

**Implication.** An expanded sampling population would be useful only if the task itself admits repeatable decisions that depend on the forecast. More repetitions of the same two starts cannot close that gap.
