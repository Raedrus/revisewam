# Replaying Phase 2A

[Design](../../plans/revision-pool-a-audit.md) · [Results](../../reports/revision-pool-a-audit-20261213/README.md)

## Reproduction

Use the existing lab environment and the local, pinned DINOv2 checkpoint. Run from the project root. The archive, previous model exports and earlier source locks must remain available. Every generated file is write-once with a byte comparison on rerun. These commands perform no updates to the model and do not launch a simulator.

```bash
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XFORMERS_DISABLED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
py="$HOME/miniconda3/envs/lab/bin/python"
g=reports/revision-pool-a-audit-20261213
sha256sum --quiet -c "$g/parent-v1.21.sha256"
sha256sum --quiet -c "$g/SHA256SUMS"
"$py" -m pytest -q -p no:cacheprovider training/revision_pool_a_audit/tests
for stage in measure analysis checks context figure; do
  "$py" -m "training.revision_pool_a_audit.$stage" || exit 1
done
```

## Implementation

- [common.py](common.py) checks the manifest, the exact 1,080 input file hashes, parent ledgers and the two prior redesign seals. The historical v1.20 ledger resolves to its preserved edition. Run outputs use `outputs/revision-pool-a-audit-20261213-v1/`.
- [measure.py](measure.py) checks all session, split and triplet identities against the original collection. The only setup annotation used for matched diagnostics is the stop group. It is excluded from the feature vectors. The start view uses fixed 4 × 4 DINOv2 grids from each of two cameras. The alternate RGB grid averages 8 × 8 pixel blocks. The actual v3 reader runs on the 128 × 128 hand crop and four finger samples. All three seeds and the frozen encoder are checked against previously cached outputs.
- [geometry.py](geometry.py) segments orange pixels with the original HSV range and repeats with a narrower range. The reader-crop measurements use the central strip's median horizontal position, the difference between two strip centers along the image, visible pixel fraction and count of rows at least eight pixels wide. Skew in pixels is a proxy separate from yaw. The finger measurements are four-tick averages of the sum and signed difference of the measured positions.
- For the separate full-resolution diagnostic, project the 90 × 24 × 12 mm nominal chamfered prism into the calibrated wrist camera. The local frame follows the hand X axis, reversing hand Y and Z to point Z upwards. Depth is signed relative to fingertip center. Use a fixed translation initialization search and robust least squares on 72 silhouette support directions for one image at a time. Reject a clipped end (upper pixel ≤330 or lower pixel ≥958), a solution within 0.1 units of a bound, an unsuccessful solver, residual RMS above two pixels, or a Jacobian minimum singular value at most 0.1 in the chosen units. These are conservative diagnostic filters. They are not measurement guarantees. Rejected numeric estimates are retained only for inspection. The primary analysis masks them in both reference and query sets.
- [neighbors.py](neighbors.py) builds deterministic prediction contrasts. A query uses references from different TRAIN sessions with matching command and station. A second control also fixes stop group. Average exact ties at the neighborhood boundary. Each outcome is compared against a reference mean, one neighbor and three neighbors. For v3 residuals, form the query error relative to its observed-code neighbors. Each donor error uses the same pool with that donor's session also removed. Predict the query error by averaging donor errors among the nearest start images. Compare this against the mean donor error. For k = 3 both the code and start comparisons use three neighbors. The script verifies zero cross-session contamination and no development donors. The vector measurement uses a Gram matrix to evaluate the same linear contrasts without averaging the features spatially.
- [analysis.py](analysis.py) reports per-row error, per-session and six station/command cells, pooled TRAIN and development, and the two development sessions in lexical ID order. Cell IDs 0–2 are left and 3–5 right, each ordered −12, +12, +32. Gain is one minus the ratio of the two mean errors. An undefined reference or missing comparison cannot pass. The primary DINOv2 screen and same-stop checks use the [design thresholds](../../plans/revision-pool-a-audit.md). The development sessions are descriptive.
- [checks.py](checks.py) independently reconstructs the one-neighbor gap errors and all three v3 residual comparisons with direct indexing. It renders idealized, known-pose silhouettes numerically through a second camera projection path to test the inversion. The separate raw RGB analysis is a sensitivity check. [context.py](context.py) adds donor identities, centered associations and one-axis geometric scales. [figure.py](figure.py) reads the tables without changing the decisions.

The diagnostic code never passes an estimated pose, recorded stop group, or future reading into a candidate first-choice model. No learner is fitted. The cohort has no placement labels and cannot qualify a deployment improvement.
