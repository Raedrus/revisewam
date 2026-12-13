# ReviseWAM research report · 12 December 2026

Start with [the report](ReviseWAM.pdf) or [the offline HTML edition](ReviseWAM.html). [Markdown](ReviseWAM.md) is the editable source. Keep the figures subdirectory beside it. The eight numbered figures use recorded images, diagrams drawn for this report and plots of the archived decisions. The cover shows an Isaac Sim wrist-camera image. This is a local research report prepared for discussion, with no external publication or robot trials.

## Evidence and status

The checkout revision is `87b841c6b1b996ee8610c92bac121f1b1ea9427f`. The historical directory name is TheOneWAM. [The source index](evidence/source-index.json) lists the originating paths, hashes and historical report identifier. The linked literature is in the report and [a structured index](evidence/references.json). Project-local evidence keys S1–S11 are on page 44. D1–D3 are on page 45.

- [Results summary](evidence/summary.txt) and [replay console output](evidence/replay.log)
- [Choices](evidence/replay/choices.csv) and [branch scores](evidence/replay/branches.csv)
- [Crop substitution](evidence/replay/nest_swap.csv) and [its console output](evidence/nest_swap.log)
- [Weight comparison](evidence/weights.log) and [placement training membership](evidence/placement-training.csv)
- [Test record](evidence/tests.log)

The CSVs cover the 24, 32 and 18 scene panels only. The initial smaller transfer panels and the separate A terminal audit are distinct. Each start has three commands, irrespective of the number of checkpoints. A uses archived anonymous visual labels. B and C use recomputed PhysX verdicts. The `observed_choice_mm` column uses the arrival reading of every alternative, which is unavailable at decision time. `precommitted_choice` marks the presence of a corresponding sealed decision, not the status of this later analysis. The frozen-reader v3 arm was sealed only for A. The other B/C frozen-reader outputs and all nest substitutions are post hoc. Reported agreements are nested within reset blocks.

The A score columns preserve both CPU replay and the original weighted score. A's largest absolute v3 difference was 0.0003412, with no changed winners. The original runner auto-selects a device. The exact source of the discrepancy was not isolated. The B/C replay compares probabilities and weighted scores to the sealed decisions with absolute tolerance 1e-6. For B and C, the retrospective comparison reuses the control checkpoints from A. They keep the v2 grip reader and forecaster fixed and retrain the fixture encoder and placement scorer on the expanded v3 data.

## Review without the original archive

From this directory, the standard library suffices to regenerate the numerical summary and compare it with the delivered one.

```bash
python3 evidence/summarize.py evidence/replay | diff -u evidence/summary.txt -
sha256sum -c SHA256SUMS
```

## Full decision replay

The package deliberately omits the separate multi-gigabyte research handoff. Use the existing restored checkout with its original timestamps and Python dependencies, as described in `handoff/README.md`. To use a different checkout, set the audit path to the absolute path of this report's evidence directory. Use the trusted project checkpoint files whose hashes match the receipts. The main scripts call the project's original checkpoint loader. They never call a decision-issuance, training or recording command.

```bash
# Run from the Git checkout root with the reference Python environment.
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
audit=reports/ReviseWAM-2026-12-12/evidence
dest=$(mktemp -d)
python "$audit/replay.py" "$dest"
python "$audit/nest_swap.py" "$dest"
python "$audit/weights.py"
python "$audit/summarize.py" "$dest"
python -m pytest -q -p no:cacheprovider \
    training/fixture_seat_evaluation/test_terminal.py \
    training/breakaway_hold_repair_v3/test_protocol.py \
    training/fixture_b_zeroshot/test_protocol.py -k 'not archives_unchanged'
```

This last command ran 20 targeted tests. It omits the historical test comparing the entire current directory inventory, inodes and timestamps to the original pre-B filesystem snapshot. That inventory includes the training directory, which subsequently gained the C package. File and decision lineage are still checked by the targeted tests and replay scripts. This is not a clean-machine reproduction of training, an audit of every file in the archive or a new physical execution.

## What to discuss

Pages 23–25 contain the new diagnostics. Pages 26–30 assess the five inherited innovations. Pages 31–42 develop a proposed discovery procedure and its falsification tests. No proposal in those pages was trained, authorized as a new run or put into production by this work.

