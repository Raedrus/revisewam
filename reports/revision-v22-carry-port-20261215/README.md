# ReviseWAM 2.2 · Isolated CARRY goal interface

The full practice fit and the old predictor were sealed in a separate process. Its only observation packet contains a wrist RGB image, a workspace RGB image and five nine-joint readings. It computes the six alternative goals on every available lift without receiving an arm assignment. The host can then commit the registered alternative. A missing measurement or an excessive total adjustment results in a refusal.

On the [96 practice observations](../revision-v22-carry-range-20261215/README.md), the isolated and reference computations matched for every goal and refusal. Five readings hit the common total guard. On the remaining 91 lifts the reference, projected constant, X-only, combined and equal-support prior each had 91 proposals. The previous limited adapter had 89. All 544 first commands were decoded on the recorded beliefs and checked against the guard. Two complete preflight passes agreed. This proves interface consistency. No alternative was physically executed in this check.

The [initial isolated process](startup-failure.txt) failed before inference. The package filter omitted the 2.1 camera evidence helper imported by foreground processing. [Package v2](package-v2.json) restores just that source. The original weights, control code, observations and requirements are unchanged.

Reproduce the check from the project root with the lab environment and local archives using `python -B -m training.revision_v22.carry_port_package verify`. The [full result](preflight-v2.json) binds the isolated inputs, proposals and command digests.
