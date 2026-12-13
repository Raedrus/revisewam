# Phase 3B · Grip forecast adaptation

[Blueprint](../../plans/revision-forecast-adaptation.md) · [Report](../../reports/revision-adaptation-20261213/README.md) · [Master](../../REVISEWAM_ARCHITECTURE_MASTER.md#s21-35)

## Read back a closed run

Use the repository root, pinned lab environment and local model cache. The raw evidence under `outputs/revision-adaptation-20261213-v1/` is required. The Markdown and CSV report alone cannot reproduce the simulator outcomes. Preserve the six relative symbolic links in this package. Invoking a linked file by its original module name would select the wrong protocol.

```bash
set -e
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 XFORMERS_DISABLED=1
py="$HOME/miniconda3/envs/lab/bin/python"
g=reports/revision-adaptation-20261213
sha256sum --quiet -c "$g/SHA256SUMS"
"$py" -m pytest -q -p no:cacheprovider training/revision_adaptation/tests
"$py" -m training.revision_adaptation.lock --check
for stage in firewall sensors boundary grade_json results audit splits diagnostics figure close
do
  "$py" -m "training.revision_adaptation.$stage"
done
```

These stages check existing bytes, including nested practice, start and execution bundles. They do not launch Isaac, update the banks or access the reserved confirmation set. The coefficient checks recompute predictions in memory. [costs.py](costs.py) is a one-time timing harness with exclusive publication, so its recorded values are checked by digest on replay.

## One-time sequence

1. [protocol.py](protocol.py) verified the previous ledgers, froze the split and pinned the blueprint, source tree, versions, thresholds and preflight log. It wrote separate practice and evaluation plans. Registration and acquisition are closed. A future study needs independent draws and a different output root.
2. The practice root must exist before log creation. The first logger startup failed before capture. After creating the root, the sequence was `practice capture 2`, `export seal`, `practice execute 2`, `export prepare`. [practice.py](practice.py) builds the rack-free scene. [motor.py](motor.py) passes the actual public command to the original routines. [export.py](export.py) verifies every command from RGB and measured joints, joins the 72 historical TRAIN packets and exports five arrays per command. Each of the six new starts supplies three arrival observations per command.
3. [fit.py](fit.py) forms detached reader means and fits separate forecast corrections with [adapters.py](adapters.py). The placement head raises if called during fitting. Original v3, Base, R, V, Q and DINOv2 are fingerprinted. [lock.py](lock.py) reconstructs targets, reuse assignments, dual predictions and all endpoints on permitted packets before locking the artifacts. No evaluation directory existed at this point.
4. The evaluation directory was created after the lock. The sequence was `collect capture 2`, `rank`, `collect execute 2`. [rank.py](rank.py) scores one current sensor packet at a time, using the same query fixture and predicted transport across all scored alternatives. The keys contain no donor IDs. The scorer sees only a proposed code and the query nest. Setup and execution metadata route files outside model calls. The initial camera pair is shared for localization. All feedback after reset remains live.
5. [sensors.py](sensors.py) followed the completed trace receipts, replayed the motor commands and sealed substitutions before grading. [boundary.py](boundary.py) separately reconstructed parent forecasts, observed holds and weighted scores. [firewall.py](firewall.py) checks all starts in disposable folders with renamed paths, missing or poisoned side files and stripped encoder archives. It also verifies the practice-only coefficients without historical rows in the solve. These are checks of the exercised interfaces, with no OS-level sandbox claim.
6. [grade_json.py](grade_json.py) invokes the registered [grader](evaluate.py) and converts only the in-memory donor triples from tuples to the lists used by JSON. It requires byte-for-byte reproduction of the entire issued record before any terminal reads. The direct Python comparison fails on tuple versus list and stops before grading. This wrapper and the reporting reducers were separately hashed before evaluation motion. The registered acquisition code and [gates](gates.py) are unchanged.
7. [results.py](results.py) joins paired menus and applies the six registered checks. [audit.py](audit.py) reconstructs choices, terminal success, errors and gates independently. [splits.py](splits.py) checks actual role membership, chronology, setup and cross-role camera crops. [diagnostics.py](diagnostics.py) verifies every neighbor and reports changes against each control. [close.py](close.py) verifies the complete evidence chain and generates the report ledger.

## Reading the tables

Seeds and repeats start at zero. Draws and conditions start at one. The ordered commands are −12, +12 and +32 mm. A scene has one pre-pickup decision per arm and seed. The three repeats share that decision. Each repeat has a full three-command outcome menu. A draw comprises six scenes, or 18 such menus. All methods and seeds use the same physical alternatives.

`totals.csv` reports hits, regret, no-win menus, paired changes against v3, selected-command transport and execution status. Brier and saturation use all three candidate scores per available menu. Saturation counts weighted probabilities at or below 0.01 or at or above 0.99. It is descriptive. Fixed choices have no invented probability. Grip error averages squared differences over the four components and all commands. Score-difference error uses +12 minus +32 for IO and −12 minus +12 for OI. The observed arm is retrospective. Its self-comparison errors are zero by construction. `contrasts.csv` compares the primary against each reference. `changes.csv` identifies the actual paired switches, including regressions. `draws.csv` reports primary minus v3 counts and divides them by 18 for the draw effect.

The matched bank has 30 rows per command and seed. In `donors.csv`, indices 0–23 refer to the archive and 24–29 to new practice. The separate practice verification manifest resolves those indices to source records. Neither the index nor any source identity enters the feature vector. Deleting the residual or bank leaves the original v3 endpoint available. No deployment pointer is changed.
