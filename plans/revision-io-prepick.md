# Can a starting observation distinguish which grasp will seat?

Retrospective development diagnostic under master §§16.1 and 21.23. The outcomes and earlier timing results are known. Freeze the protocol, extraction and statistics before making the new comparisons. No new data collection, model updates, readout fitting, threshold choice, feature search or access to reserved splits.

## Data and information boundaries

Use the original pre-choice workspace and wrist RGB and nine starting joint values. Fixed camera calibration, kinematics, known tab dimensions and the same public command menu and station calibration are permitted. Replay the original frozen scores with that input alone. Do not use execution-time re-renders, perturbations, guide settings, simulator object state, later observations, grades, outcomes or the step-90 measurement for feature construction or ranking. Process every start in anonymous order and seal pairwise distances, scalar values, choices and score margins before the evaluation join. Verify reproduction in reversed order.

Evaluate all 24 starts from §21.23. The primary contrast is exactly the four +12-only and seven +32-only starts, as determined by final seating. Report the four both-win and nine no-win cases in the full accounting. Use only the first twelve broad resets from §21.21 for a separate check, with three +12-only and five +32-only starts. Do not pool cohorts, count seeds as resets, substitute nearby resets or select on release behavior. Use only the recorded seated command sets for grading. Once the main results are sealed, describe the three-second warning by winner group separately. It may never affect inclusion, features, comparison direction or the result.

## Fixed comparisons

Use Euclidean distances on the two production RGB crops individually and concatenated, initial joints, the two camera-estimated tab endpoints (90 mm span), the frozen DINOv2 workspace patch grid, the incumbent base encoding, and the predicted grip codes for +12 and +32 from v3 and the revised forecast. Concatenate the three seeds for learned codes and base features. No scaling learned from the sample. For each distance compare the ordering of different-winner versus same-winner pair distances (AUC with half credit for ties). Also score how often the closest earlier broad sole-winner start shares the current winner, averaged equally across winner classes and distance ties. This compares labels after all distances are fixed. It does not change the controller. Report nearest-other agreement inside each cohort descriptively, excluding self.

Compare camera-estimated tab X, Y, Z and yaw by absolute departure of rank AUC from 0.5. Test the v3 and revised mean weighted score margins (+12 minus +32) in the direction of larger values favoring +12. Report per-seed behavior and full-menu choices. Do not flip a model's sign, tune a cutoff or treat a higher relative score as an executed choice.

## Uncertainty and scope

Enumerate all 330 assignments of four +12 wins among the eleven current resets. Recompute each statistic under each assignment, keeping earlier labels fixed. Compute exact upper-tail p values and adjust jointly for all nine distance orderings, nine earlier-neighbor checks and six scalar tests by permutation of the minimum p value. Count ties conservatively. Require adjusted p ≤ 0.05 for evidence on the current contrast. Report the same within-cohort checks separately over the 56 earlier assignments as a descriptive stability check. No result here qualifies a new prediction target. A null result cannot establish that all visual information is absent. A positive result needs a prospective first-choice test against the incumbent and fixed strategies.
