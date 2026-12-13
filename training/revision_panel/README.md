# Phase 3A replay and split checks

[Qualification plan](../../plans/revision-panel.md) · [Results](../../reports/revision-panel-20261213/README.md) · [Phase 2E](../revision_replication/README.md)

The replay reads saved observations in the original lab environment. Run from the repository root. It does not launch Isaac, fit a model, open the reserved confirmation cohort or collect future adaptation and evaluation data. Existing analysis files must match on replay.

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 XFORMERS_DISABLED=1
py="$HOME/miniconda3/envs/lab/bin/python"
g=reports/revision-panel-20261213
sha256sum --quiet -c "$g/SHA256SUMS"
"$py" -m pytest -q -p no:cacheprovider training/revision_panel/tests
for stage in sensors boundary evaluate splits results audit diagnostics figure close; do
  "$py" -m "training.revision_panel.$stage" || exit 1
done
```

## Evidence and isolation

[protocol.py](protocol.py) writes a role allocation, a qualification-only manifest and a pre-motion ledger under `outputs/revision-panel-20261213-v1/`. The manifest contains no adaptation or evaluation jobs. All layouts at a given jitter belong to the same role. The six adaptation and eight evaluation draws are future reservations only. The active six qualification draws and their traces are excluded from both. Do not issue further jobs under this output root. Preserve the role ledger if later steps proceed. No post hoc subset of these qualification runs is a fresh test.

[setup.py](setup.py) handles the historical bare free and close setups plus the paired level pads. The 24/35 and 35/24 mm guides use the same right station, lip and body. [splits.py](splits.py) verifies the physical stop and pad transforms, role disjointness, acquisition membership and seal chronology. The simulator object state is restricted to terminal evaluation. The one-time order was `protocol`, `collect capture 2`, `rank`, `collect execute 2`. Separate Isaac sessions handled capture and execution for each regime and draw. At most two sessions ran concurrently.

Five relative symbolic links preserve the parent collection loop, recording taps, decision model, ranker and independent forward replay. Run them through this package's module name so the protocol points here. The Phase 2D sensor and evaluation modules are copied with only population checks changed to accommodate 36 starts and 324 motions. Model and motor sources are pinned in the precommit. The raw starting camera pair and joints yield the station, input crops and fingertip. The saved simulator goal, precomputed tip, setup category and trial metadata are unavailable as model inputs. The ranker never uses labels. Initial localization shares the sealed RGB pair. All later feedback stays live.

[sensors.py](sensors.py) can follow the completed traces during collection. It reconstructs GRASP, CARRY and PLACE commands, replays incumbent scores and seals the hypothetical replacement rankings before [evaluate.py](evaluate.py) opens terminal grades. The replacement uses each command's wrist crop and four finger ticks. The predicted transport weights, fixture input and frozen head stay fixed. Missing arrival evidence prevents substitution. [boundary.py](boundary.py) independently reconstructs those model calls in reverse order. This guards the exercised sensor paths. It does not certify all possible future uses of the saved data.

## Decisions

[gates.py](gates.py) is included in the pre-motion seal. [results.py](results.py) grades every menu and the six paired draws. Draws and conditions are one-based, seeds and repeats zero-based. The choices column in the totals table counts −12, +12 and +32 in that order. A fixed comparison on the complete panel uses the largest of the three global command totals. Picking the best fixed command independently in each row would use regime identity. The separate five-regime subtotal excludes IO 4 as registered.

[audit.py](audit.py) recomputes the gates, fixed benchmarks and ranking comparisons directly from the terminal checks, sealed scores and diagnostic substitutions. [diagnostics.py](diagnostics.py) supplies failure types and paired changes. [figure.py](figure.py) displays all draws. [close.py](close.py) checks nested sensor and trial hashes and seals the final analysis. This ledger is distinct from the pre-motion design lock.
