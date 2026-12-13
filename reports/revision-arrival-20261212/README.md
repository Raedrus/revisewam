# What was visible before PLACE?

[Inspect the recorded wrist crops](inspect.html) · [Master §21.10](../../REVISEWAM_ARCHITECTURE_MASTER.md#s21-10) · [Analysis plan](../../plans/revision-arrival-audit.md) · [Earlier replay](../revision-clearance-20261212/clearance-repeats.mp4)

**The wrist observations contain alignment information. Two frozen reader seeds preserved it consistently among released grasps. The frozen placement scores did not reliably separate the outcomes.** This is a retrospective diagnostic on left far-lip B development records. It provides no evidence that changing the grip target would improve first-choice seating. All model weights and GRASP, CARRY and PLACE routines stayed fixed.

## What we compared

We used every left far-lip start in coverage, guide, design and replication, including all three commanded grasps. There were 63 recorded arrivals from 21 starts across 12 reset blocks. Trials shared by model seeds count once. The sensor pass used the original wrist crop and the last four finger readings at the end of CARRY. The reader sees each finger position and their sum. The seven arm joints were a separate control. No training or tuning took place.

For each arrival, find the most similar arrival **from another study**, holding base length and command fixed. Use Euclidean distance on the indicated input or representation. Read off that neighbor's pitch and tab displacement from the seat center along x. Compare absolute errors with the median and a uniformly random reference from the same eligible set. No pose entered the model or the neighbor selection. This tests whether similar readings correspond to similar physical states. It does not train a pose predictor.

## Alignment by input

The table gives mean absolute error as **pitch in degrees / x displacement in mm**. Lower is better. The middle and right columns use only trials where the fingers later opened, which isolates misalignment despite release. This is a retrospective split. A release is unknown at arrival. All nine +12 trials on the short base released.

| Reference or input | 142 mm +32, all 9 | 142 mm +32, 6 released | 104 mm +12, 9 released |
|---|---:|---:|---:|
| Eligible median | 0.48 / 0.80 | 0.57 / 0.78 | 0.93 / 1.92 |
| Uniform random match | 0.57 / 1.11 | 0.61 / 0.96 | 1.26 / 2.48 |
| Wrist pixels | 0.33 / 0.65 | 0.28 / 0.50 | 0.89 / 1.92 |
| Orange mask in wrist crop | 0.48 / 1.05 | 0.24 / 0.44 | 0.74 / 1.61 |
| Finger history | 0.51 / 1.12 | 0.38 / 0.55 | 0.75 / 1.60 |
| Arm history | 0.64 / 1.25 | 0.70 / 1.15 | 0.81 / 1.55 |
| Frozen reader 0 | 0.51 / 1.18 | 0.20 / 0.42 | 0.60 / 1.37 |
| Frozen reader 1 | 0.24 / 0.69 | 0.35 / 0.62 | 1.05 / 1.93 |
| Frozen reader 2 | 0.60 / 1.32 | 0.24 / 0.44 | 0.52 / 1.20 |

- **The answer depends on release.** Only seed 1 beat the median for both quantities across all nine 142 mm starts at +32. Seeds 0 and 2 did so in both released groups. In a [post-hoc sensitivity check](sensitivity.csv), their released-group advantages survived removing any one arrival and recomputing matches. These overlapping comparisons are descriptive. The three 154 mm +32 trials all failed in one study, so no cross-study or success ranking is available.
- **The wrist drives the reader.** Swapping only wrist crops among the six 142 mm releases moved the four-value code by median Euclidean distances of 0.0353, 0.0267 and 0.0643 across seeds. Swapping only fingers moved it by about 0.00002. This measures input sensitivity. Finger readings alone still carry some information. All three image embeddings before fusion beat the median for both quantities in both released groups.
- **Tilt and displacement travel together.** Their Spearman correlations were −1.00 and −0.92 for the two released groups. No latent coordinate can be identified specifically as pitch or displacement from this evidence. The wrist may carry correlated appearance or grasp cues.

## Does the frozen scorer use the distinction?

The scorer was evaluated using the observed arrival code for diagnosis. Scores stayed between 0.9872 and 0.9893 across the two released groups. On 142 mm, two seated and four failed. On 104 mm, six seated and three failed. Scores clustered near one even for failed grasps.

| Group | Correctly ordered success–failure pairs, seeds 0 / 1 / 2 | Same nest image for both grips |
|---|---|---|
| 142 mm +32 | 0 / 0 / 4 of 8 | 5 / 6 / 5 of 8 |
| 104 mm +12 | 13 / 18 / 4 of 18 | 14 / 18 / 4 of 18 |

For each common-image comparison we rescored every grip against each original pre-pickup nest crop in that group. The counts above held for every common crop. Original rankings used each trial's own crop. Changing only those pixels in the scoring call changes ordering. This comparison cannot identify a particular fixture part as the cause. Both 142 mm wins came from coverage, which used different decorative fastener positions. All 104 mm failures came from restricted replication. There is no within-study mixture of successes and failures in either released group. Neither pair counts nor seeds are independent replications.

**Recommendation.** Keep the reader and scorer frozen. The next informative test needs wins and misses for the same command within the same fixture and acquisition conditions. Compare arrivals with overlapping x displacement but different tilt, and vice versa. Retain every failure and the full command bank. The earlier [physical qualification](../revision-clearance-20261212/README.md) still blocks a claim that a better pre-pickup forecast will improve seating. No final confirmation data were opened.

## Verification and reproduction

[Trial readings](arrivals.csv) · [Errors and distance correlations](alignment.csv) · [Individual matches](neighbors.csv) · [Modality swaps and score rankings](controls.csv) · [Verified sources](verification.json)

The [isolated replay](../../training/revision_arrival/replay.py) used recorded reset and lift images for the original controller observations. It read simulator poses only for the audit at the third observation, before the first PLACE step. All 63 matched the original encoder history, camera ticks, PLACE commands and terminal verdicts. Four prior film readbacks agreed exactly on pitch and x. These are measurements of existing trials. The [analysis](../../training/revision_arrival/audit.py) reproduced all 189 recorded grip codes and scorer logits. The three models passed parameter and buffer checks before and after inference. The [viewer](inspect.html) embeds the 63 model-input crops. All 27 base, command and seed combinations passed display checks with both filter settings. The synchronized master has 98 pages. All 112 targeted tests passed.

Use the local lab environment with the original outputs and [replay receipts](../../outputs/revision-arrival-audit-20261212-v1/complete.json). The following checks reuse those receipts without launching Isaac Sim. The v1.4 editions are archived under `outputs/revision-study-baseline-v1.4-20261212/`.

~~~bash
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py="$HOME/miniconda3/envs/lab/bin/python"
d=reports/revision-arrival-20261212
sha256sum --quiet -c "$d/parent-v1.4.sha256"
sha256sum --quiet -c "$d/SHA256SUMS"
"$py" -m training.revision_arrival.audit
"$py" -m training.revision_arrival.sensitivity
"$py" -m training.revision_arrival.view
"$py" -m pytest -q -p no:cacheprovider training/revision_arrival/tests training/revision_clearance/tests \
  training/revision_qualification/tests training/revision_stage2/tests training/revision_study/tests \
  training/fixture_seat_evaluation/test_terminal.py
node docs/build_revisewam_master.cjs --check
~~~
