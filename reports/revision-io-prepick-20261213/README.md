# Can the starting observations distinguish +12-only from +32-only wins?

**13 December 2026 · Frozen retrospective diagnostic · [Master §21.24](../../REVISEWAM_ARCHITECTURE_MASTER.md#s21-24)**

The frozen rankers missed all four opportunities to choose +12. Their relative scores also failed to favor +12 on those starts. One comparison using DINOv2 features looked promising, but it depended heavily on one earlier example. We lack reliable evidence that the tested representations distinguish which grasp will work. This leaves open whether a different use of the same images could succeed.

![Eleven single-winner starts, the closest earlier DINOv2 match and the unchanged first choices](prepick.png)

## What the frozen scores tell us

The 24 starts from [the three-second experiment](../revision-io-step90-20261213/README.md) contained four +12-only wins, seven +32-only wins, four where both worked and nine where none worked. The −12 grasp never seated. The same 11 single-winner starts define every primary comparison. The full 24 remain in the first-choice accounting.

| Frozen choice | +12-only hits | +32-only hits | All 24 starts | Margin AUC |
|---|---:|---:|---:|---:|
| v3 | 0/4 | 7/7 | 11/24 | 0.143 |
| Revised forecast and sliding scorer | 0/4 | 7/7 | 11/24 | 0.357 |
| Always +32 | 0/4 | 7/7 | 11/24 | 0.500 |
| Always +12 | 4/4 | 0/7 | 8/24 | 0.500 |

Each model made the same choices across all three seeds. For each start we averaged the three weighted +12 scores minus the corresponding +32 scores. A useful margin should be higher when only +12 succeeds. The incumbent did this on just 4 of 28 comparisons between the two groups and the revised model on 10 of 28. This is a check for useful ordering even when neither ranker switches. We did not reverse the scores or tune a threshold. Constant preferences tie every pair.

## Where the visual evidence weakens

| Starting representation | Different vs same winner distance AUC | Nearest other current start, balanced agreement | Nearest earlier start, balanced agreement |
|---|---:|---:|---:|
| Workspace RGB | 0.433 | 53.6% | 67.9% |
| Wrist RGB | 0.450 | 53.6% | 67.9% |
| Both RGB crops | 0.431 | 53.6% | 67.9% |
| Estimated tab endpoints | 0.435 | 53.6% | 55.4% |
| DINOv2 workspace patches | 0.405 | 53.6% | 80.4% |
| Frozen base encoding | 0.525 | 41.1% | 41.1% |
| v3 predicted grip codes | 0.423 | 48.2% | 48.2% |
| Revised predicted grip codes | 0.423 | 21.4% | 41.1% |

A distance AUC above 0.5 means differently labeled pairs tend to be farther apart than identically labeled pairs. Nearest agreement gives the two winner classes equal weight and splits ties. The within-cohort comparison excludes the query itself. Initial joints were constant and contributed no separation. See [all comparisons](comparisons.csv), including the four camera-derived scalar checks.

For DINOv2, the nearest of the eight earlier single-winner starts shared the winner on 3/4 +12 cases and 6/7 +32 cases. All three correct +12 matches pointed to earlier reset 6. Current reset 24 matched that same earlier image, yet +32 won. When considering neighbors only among the eleven current starts, the agreement fell to 2/4 and 4/7. The earlier reference set and the eleven queries were filtered to sole winners after sealing the distances. **9/11 is retrospective agreement, not first-choice performance.**

The earlier check used the twelve broad starts from [§21.21](../revision-io-repeat-20261212/README.md), excluding the four nearby resets. Three had only +12 and five only +32. A camera-estimated tab height that ordered all pairs in that earlier subset gave an AUC of 0.286 in the same direction in the current subset. That instability argues against turning a visually estimated scalar into a decision rule.

## Integrity and interpretation

- The [protocol](../../plans/revision-io-prepick.md) fixed nine distance orderings, nine comparisons with earlier neighbors, four camera-derived quantities and two score margins. All outcomes were previously known. This is a retrospective check on development data.
- [Extraction](../../training/revision_io_prepick/sensors.py) takes the actual pre-choice workspace and wrist RGB and nine measured joints. It uses the existing calibration, known tab span and public command menu. No scene identifiers, simulator poses, intervention parameters, execution-time camera views, grades or step-90 readings enter the feature calculation. IDs index records outside the calculation. No model was fitted or modified.
- All 40 archived starts, including the four nearby controls excluded from evaluation, reproduced their original frozen scores exactly. Reversed extraction produced identical scalar values and distances. The [sensor lock](../../outputs/revision-io-prepick-20261213-v1/sensor-lock.json) preceded the seating join. The [evaluation](../../training/revision_io_prepick/grade.py) used recorded seated command sets only.
- We permuted winner labels over whole starts, holding earlier labels fixed. Among 330 assignments, 29 matched or exceeded the DINOv2 earlier-neighbor result (p = 0.088). After accounting for the 24 comparisons using the minimum p in each assignment, 173 did (adjusted p = 0.524). This was the smallest adjusted p. The earlier eight starts were analyzed separately over 56 assignments. [Independent pair counting](../../training/revision_io_prepick/audit.py) reproduced every primary statistic and adjusted probability.
- Only after the [result lock](../../outputs/revision-io-prepick-20261213-v1/results-lock.json) did we inspect the [three-second warning](timing-only.json). It flagged all four +12-only starts and all nine no-winner starts. It stayed silent on the seven +32-only and four both-win starts. It measures risk during +32 placement and cannot establish that another grasp will seat.

**Decision under [§16.1](../../REVISEWAM_ARCHITECTURE_MASTER.md#s16-1)** · Keep v3 and the current reader, scorer and motor routines. Before fitting another predictor, repeat the two competing commands on the same eleven prescribed starts using independent resets and fresh observation captures. Measure how often the sole winner persists, retaining both-win and no-win outcomes. If winners change across nominal repeats, quantify that variation before attributing the error to representation. If stable, test the frozen DINOv2 comparison on new starts with multiple independent references for each winner. Any first-choice claim still requires sealed advance choices evaluated on the full population.

[Per-start scores](current.csv) · [Earlier scores](earlier.csv) · [DINOv2 matches](dino-neighbors.csv) · [Results](summary.json) · [Checksums](SHA256SUMS)

## Replay

From the repository root with the original model cache and archived recordings, the following checks use no new simulator motion. The regression and diagnostic suite passed 232 tests.

~~~bash
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 XFORMERS_DISABLED=1
py="$HOME/miniconda3/envs/lab/bin/python"
for phase in replay grade audit diagnose figure; do
    "$py" -m training.revision_io_prepick."$phase"
done
"$py" -m pytest -q -p no:cacheprovider training/revision_{io_prepick,io_step90,io_timing,io_repeat,forecast,sliding,placement,grip,encoders,internals,routing,discovery,alignment,arrival,clearance,qualification,stage2,study}/tests training/fixture_seat_evaluation/test_terminal.py
sha256sum --quiet -c reports/revision-io-prepick-20261213/parent-v1.17.sha256
sha256sum --quiet -c reports/revision-io-prepick-20261213/SHA256SUMS
~~~
