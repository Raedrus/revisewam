# Replaying the Phase 2E development replication

[Protocol](../../plans/revision-replication.md) · [Report](../../reports/revision-replication-20261213/README.md) · [Phase 2D implementation](../revision_attribution/README.md)

Use the original lab environment and output archives at the repository root. These commands run on the recorded evidence. They do not launch Isaac or train models. Existing analysis products are checked for exact reproduction.

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 XFORMERS_DISABLED=1
py="$HOME/miniconda3/envs/lab/bin/python"
g=reports/revision-replication-20261213
sha256sum --quiet -c "$g/SHA256SUMS"
"$py" -m pytest -q -p no:cacheprovider training/revision_replication/tests
for stage in sensors boundary evaluate results audit diagnostics figure close; do
  "$py" -m "training.revision_replication.$stage" || exit 1
done
```

## What changed

[protocol.py](protocol.py) defines eight new paired draws using seed 478701. Both 4 mm and 16 mm conditions use the level preparation on the existing IO rack. Physical constants and initial jitter ranges follow Phase 2D. The eight shared modules are relative symbolic links to that study's source. Preserve the links and the parent directory. Run each as a module under `training.revision_replication` so its relative protocol import resolves to the separate Phase 2E allocation and output tree. Tests verify that the source bytes match and that the output roots differ. No parent receipt or checkpoint is rewritten.

The one-time sequence was `protocol`, `collect capture 2`, `rank`, `collect execute 2`. Each condition used a capture session and a separate execution session. At most two sessions ran concurrently. All commands ran on independent full resets with the same decision RGB for localization. Keep `outputs/revision-replication-20261213-v1/` closed. Its manifest binds 16 conditions and 144 trial IDs. The sealed reads and acquisition modules follow the [original evidence flow](../revision_attribution/README.md).

## What counts

- [gates.py](gates.py) is bound before capture. A primary case requires +32 chosen by all seeds, 0/3 seats with +32, 3/3 with +12, and all nine retrospective rankings selecting +12. Two fresh draws at 16 mm are required. The identical test at 4 mm is reported separately. Repeats, model seeds and the two clearances in a draw are dependent observations.
- [sensors.py](sensors.py) follows completed traces, independently replays all skill targets and seals grip substitutions before [evaluate.py](evaluate.py) reads terminal grades. [boundary.py](boundary.py) decomposes each model path and checks scores again in reverse order using the raw image and joint streams. The future wrist crop and finger history are available to the diagnostic only. Filesystem reads through common Python interfaces are blocked during replay of the model and control calls.
- [results.py](results.py) retains the original general miss definition and separately scores the direction-specific gate, strict paired reversals and fixed alternatives. In the totals table the choice counts are ordered −12, +12, +32. Condition and draw numbers start at one. Repeats and seeds start at zero. Each menu pairs one independent execution per command from the same condition and repeat.
- [audit.py](audit.py) recomputes the critical decisions with terminal check matrices using an independent implementation. [diagnostics.py](diagnostics.py) reports the weighted +12 minus +32 margins, terminal failure modes and matched wins and losses against fixed choices. These summaries do not change the preregistered decision. [figure.py](figure.py) shows all draws. [close.py](close.py) checks the nested evidence and records a final ledger binding the analysis separately from the pre-motion lock.
