# Phase 3C · Selective use of practice

[Protocol](../../plans/revision-selective.md) · [Findings](../../reports/revision-selective-20261213/README.md) · [Historical audit](../../reports/revision-selective-20261213/expert-audit.md)

## Verify an existing run

From the repository root with the lab environment, DINOv2 cache and raw outputs available, run the following. Preserve the relative symbolic links in this package. The modules use the Phase 3C protocol when called by their package name.

```bash
set -e
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 XFORMERS_DISABLED=1
py="$HOME/miniconda3/envs/lab/bin/python"
g=reports/revision-selective-20261213
sha256sum --quiet -c "$g/SHA256SUMS"
"$py" -m pytest -q -p no:cacheprovider training/revision_selective/tests
"$py" -m training.revision_selective.lock --check
for stage in sensors boundary evaluate results audit verify readback figure close
do
  "$py" -m "training.revision_selective.$stage"
done
```

Verification replays recorded tensors, commanded movements and grades. It requires no new simulator motion. The historical audit and the one-time acquisition and ranking calls use exclusive creation. Leave the sealed study roots intact. The raw data are under `outputs/revision-selective-20261213-v1`. Keep the Phase 3B archive and the v1.29 master snapshot for parent checks.

## Evidence order

1. The [study plan](../../plans/revision-selective.md) predates the descriptive [retired readback](retrospective.py). The former test cohort supplies no selector rows or cutoffs. The [protocol](protocol.py) checks role identities, original practice artifacts and parent ledgers. It registers all 14 new draws and binds [gates](gates.py) before collection. A separate analysis receipt binds the reducers before test capture.
2. [Calibration](calibrate.py) uses the two familiar racks, unchanged sensors and unchanged GRASP and CARRY skills. Every start has three commands. Stop at arrival, with no PLACE or grading. [Lock](lock.py) reconstructs all commands from camera frames and encoders. It computes 12 independent start keys and 12 × 3 × 3 reliability observations from this calibration role. The rows are paired by draw across two layouts. The number of independent calibration draws is six. The extra observations remain outside the original retrieval banks and G weights.
3. [Routing](routing.py) receives numeric arrays alone. It tests a query’s minimum squared distance to the six Phase 3B practice keys against the empirical maximum on calibration and the nearest archive key. It estimates local error by three-neighbor averaging across calibration starts. The reliability loss compares each three-score prediction with the original frozen placement head applied to measured grips. Only the stored error vectors, calibration keys and cutoff survive in the selector artifact. No current outcome, setup variable or condition code enters routing. Each seed uses one forecast path for all commands.
4. [Ranking](rank.py) produces one record per fresh start before motion. A second pass reverses query and calibration order and uses renamed disposable folders with only the two images and nine joints, plus invalid decoys. It compares every serialized choice, score, code, donor and route. [Collection](collect.py) runs two independent Isaac processes at most. The original start RGB localizes the scene throughout the paired reset schedule. Subsequent joint readings and lift corrections are live.
5. [Sensor replay](sensors.py) checks all three skills and seals measured-hand substitutions. [Independent model replay](boundary.py) verifies the original and retrospective scores. [Evaluation](evaluate.py) replays all arms before accessing the terminal grader. [Results](results.py) aggregates the same executed alternatives under every policy. [Audit](audit.py) independently reconstructs decisions, terminal check outcomes and gates. [Verification](verify.py) checks provenance, key overlap, timing, empirical support and routing with a separate calculation. [Closure](close.py) traverses nested seals and binds the final report.

## Table conventions

A draw is one reset jitter crossed with all regimes. A start is a captured condition within a draw. A menu is one repeat of a start with three physical alternatives. Seeds share all alternatives. Draw and condition numbers are one-based. Seed and repeat numbers are zero-based. The six matched regimes define the primary result. IO 10 mm is scored separately. The combined 168 menus appear under `all`. The matched panel has 144 menus.

- In `routes.csv`, the numeric arm columns count seats out of three at that start. `before`, `chosen`, `lookup` and `adapted` give command offsets. `exposed` counts v3 wins lost under unconditional retrieval. `saved` counts the subset preserved by the selector.
- `support.csv` gives the support decision for each start and the actual path taken in each seed. The legacy-looking `novel` field in the per-seed JSON counts accepted matched starts. A route change can leave the commanded action identical.
- `totals.csv` compares each method with v3. `contrasts.csv` compares the full selector against each alternative. `draws.csv` contains matched-panel seats and net challenge differences. `menus.csv` retains every paired decision. Regret equals the best binary outcome available on that repeat minus the selected outcome. The diagnostic arm uses observed hands after motion.
- The retrospective file and split auditor have access to setup metadata for provenance. The grade checker has access to physical state. The sensor path uses an array interface and file guards during inference. The checks cover these particular execution paths and do not establish OS-level isolation.
