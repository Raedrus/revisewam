# ReviseWAM · learning from placement and interaction

[Experiment report](../../reports/revision-redesign-20261213/README.md) · [Design](../../plans/revision-learning-redesign.md) · [Precommitted execution](../../plans/revision-redesign-run.md)

## Verify the completed run

From the repository root, with the local lab environment and preserved output tree, run the following. The CUDA replay rereads the original camera packets in reverse order. The report verifies the locks, recomputes the gates and joins the choices to independently verified outcomes. These commands compare existing results byte for byte and do not fit models or start the simulator.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 XFORMERS_DISABLED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
py="$HOME/miniconda3/envs/lab/bin/python"
g=reports/revision-redesign-20261213
sha256sum --quiet -c "$g/parent-v1.19.sha256"
sha256sum --quiet -c "$g/SHA256SUMS"
"$py" -m pytest -q -p no:cacheprovider training/revision_redesign/tests
"$py" -m training.revision_redesign.verify
"$py" -m training.revision_redesign.report
"$py" -m training.revision_redesign.figure
```

The machine-local evidence lives in `outputs/revision-redesign-20261213-v1/`. It includes the cached tensors, trained weights, scores, RGB panels, physical receipts, motor traces and interrupted files. Retain the earlier archive, DINOv2 checkpoint and simulator installation. The checksum ledger covers the live v1.20 Markdown and all new source and report files. The parent ledger covers a preserved v1.19 edition.

## Implementation map

| Design step | Implementation |
|---|---|
| 3 · Learn a detail | [model.py](model.py) defines the four-coordinate baseline, wrist and finger reader, nest interaction, calibration and direct control. [learn.py](learn.py) fits the reader, soft preferences and removal controls. |
| 4 · Reread the archive | [prepare.py](prepare.py) verifies historical membership and caches fixed patches. [model.py](model.py) centers each cell and precomputes the ridge operator with λ = 0.1. Gradients pass through the changing targets. Final inference uses per-cell affine maps. [fit.py](fit.py) locks the inputs and records results by seed. |
| 5 · Choose from the start | [infer.py](infer.py) reads RGB and joints, computes fingertip and station, and exports scores before any motion. The comparison harness loads v3 separately. The pure DINOv2 policy receives no legacy features. [verify.py](verify.py) checks the isolated input set, decisions and coefficient removals. |
| Feedback | [collect.py](collect.py) draws independent conditions, captures starts, randomizes order and calls frozen skills. [review.py](review.py) shuffles the terminal RGB crops. [feedback.py](feedback.py) admits reviewed TRAIN outcomes and observed hands for the auxiliary control. [interaction_checks.py](interaction_checks.py) performs the grouped B refits and task/preference removals. |
| Evidence | [evaluate.py](evaluate.py) verifies terminal receipts and independently reconstructs each complete PLACE trace. [report.py](report.py) audits both tracks and writes CSV tables. [figure.py](figure.py) renders those tables. |

## Recorded execution sequence

Each module below uses the prefix `"$py" -m training.revision_redesign.`. The experiment is write-once. A new run needs new output and report roots, independent draw seeds and its own registration. The following describes how the existing receipts were produced.

1. Replay the earlier blueprint rankings, run `collect register` and `prepare`. Use `collect diag capture 3`, `collect diag_lock`, `collect diag execute 3`, then `evaluate diag`. Capture the TRAIN and development starts independently before motion.
2. Use `fit A lock`, `fit A S` for S in 0, 1, 2 and `fit A close`. Run `infer train`, `collect train execute 3`, `review train stage` and commit blinded tokens with `review train TOKENS`. Tokens s, m and u represent seated, missed and unknown. Run `feedback` and verify the support counts. No physical grading is needed to train.
3. Lock the additional checks with `interaction_checks lock`. Use the same lock, three seeds and close sequence for B. Run `infer dev` and `interaction_checks S ablate` for each seed. Hash the six ablate.json files and dev/decisions.sha256.json into ablations.json using common.hashes relative to the repository. Seal before `collect dev execute 3`. Run `interaction_checks S cv` for each seed and `interaction_checks close`. The grouped checks see TRAIN outcomes only.
4. For this run only, a termination interrupted the final three sessions. [continuation.py](continuation.py) froze the incomplete record, checked the geometry and ran only unstarted IDs in separate processes. [interrupted_review.py](interrupted_review.py) forced missing photos to unknown. No synthetic images or terminal outcomes were added. The default collector rejects partial sessions.
5. Run `evaluate train` after B is sealed and `evaluate dev` after the development review is committed. Finish with the verification commands above. The only physical-grade consumer downstream is reporting.

Three full A fits took 85.6–87.1 seconds per seed and the full B fits took 26.5–26.8 seconds each on this host. A includes grouped refits in that timing. The B grouped checks, removals, feature preparation, simulation and review were separate. Each optimization used 120 full-batch AdamW steps at 0.001, weight decay 0.0001 and gradient clip 5. Each coupled update rereads 144 cached hand examples. The final 144-row map is compiled after fitting. No encoder or motor updates are made.
