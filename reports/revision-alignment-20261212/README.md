# Arrival alignment on a fixed rack

[Inspect the wrist inputs, scores and settled views](inspect.html) · [Master §21.11](../../REVISEWAM_ARCHITECTURE_MASTER.md#s21-11) · [Earlier retrospective audit](../revision-arrival-20261212/README.md)

**Horizontal offset at arrival separated wins from misses in both groups.** The frozen reader preserved some alignment information, but the scorer’s ranking depended strongly on the model seed. A different fixture image did little to explain that instability in this fresh study. Keep the current models and controller frozen.

## Same command, same fixture, different outcome

All 72 branches lifted and arrived in Isaac Sim. On the 142 mm base, +32 released nine times and withheld three times. On the 104 mm base, +12 released all twelve times. Both groups met the requirement of at least two seated and two failed releases.

| Within each group of releases | 142 mm base, +32 | 104 mm base, +12 |
|---|---:|---:|
| Seated / released | 2/9 | 5/12 |
| Absolute x error on wins | 1.19–1.35 mm | 0.003–0.80 mm |
| Absolute x error on misses | 1.54–2.93 mm | 1.48–3.37 mm |
| Pairs where winner was closer along x | 14/14 | 35/35 |
| Pairs where winner had less tilt | 11/14 | 34/35 |
| Higher observed-grip score for winner, seeds 0 / 1 / 2 | 14 / 9 / 0 of 14 | 35 / 21 / 4 of 35 |
| Same nest pixels for every grip, seeds 0 / 1 / 2 | 14 / 9 / 0 of 14 | 35 / 23 / 4 of 35 |

**A concrete comparison.** On the 104 mm base, resets 0 and 5 arrived at −0.775° and −0.747° pitch. Reset 0 was 0.80 mm off center and seated. Reset 5 was 1.54 mm off center and missed. On 142 mm, reset 6 seated and had two similar-tilt misses to compare against, resets 4 and 5. Both comparisons use the same success. This yields only one independent displacement contrast per rack. Neither rack supplied a pair meeting the reverse requirement of similar displacement with different tilt. The signed pitch–x rank correlations among releases were −0.80 and −0.92. We cannot isolate a cause or establish a physical cutoff.

**Scorer.** Observed-grip scores covered only 0.9875–0.9892 across the released groups. Seed 0 ranked all win–loss pairs correctly while seed 2 ranked nearly all backwards. Every common crop gave the same rank counts within a seed. On 142 mm, including all three withheld grasps gave 20, 11 and 2 correct pairs out of 20 with the original crops, and 19, 11 and 2 with common crops. The earlier strong crop effect did not recur among 142 mm releases. No seed was selected or changed.

## Did the wrist and reader preserve alignment?

Mean absolute error when matching each released arrival to a different reset, given as **horizontal mm / pitch degrees**. Lower is better. Simulator alignment was used to evaluate neighbors only.

| Input | 142 mm +32 | 104 mm +12 |
|---|---:|---:|
| Median of other resets | 0.65 / 0.22 | 1.14 / 0.74 |
| Wrist crop | 0.43 / 0.31 | 0.74 / 0.29 |
| Orange silhouette | 0.34 / 0.26 | 0.68 / 0.19 |
| Finger history | 0.40 / 0.37 | 1.56 / 0.86 |
| Arm joints alone | 0.41 / 0.26 | 0.96 / 0.69 |
| Reader seed 0 | 0.53 / 0.32 | 0.82 / 0.27 |
| Reader seed 1 | 0.59 / 0.30 | 1.41 / 0.77 |
| Reader seed 2 | 0.75 / 0.43 | 1.15 / 0.41 |

Only reader seed 0 beat the median for horizontal error in both released groups. On the longer rack, none beat the pitch median. Including the three withheld +32 grasps changed the horizontal comparison to 0.54 mm for the median, 0.59 for wrist pixels and 0.68, 0.47 and 0.59 for the three reader seeds. The evidence for a stable representation across all arrivals is limited.

## What this changes for clearance forecasting

The incumbent, structured student and auxiliary direct student each chose +12 on all 24 starts and seated five per seed. The direct student chose −12 and seated zero. Substituting later observed grips selected +32 on 142 mm and +12 on 104 mm, recovering all seven available wins in hindsight. Seventeen starts had no winner. Only reset 0 had +32 alone win on 142 mm and +12 alone on 104 mm. This is one development example of opposite winners. It does not satisfy the earlier repeat requirement or justify training.

**Next diagnostic.** Test whether the existing wrist contour estimate combined with the measured fingertip position can rank horizontal error on a separate study. Use only public images, calibration, joints and the requested seat center as inputs. Check held-out ordering against the frozen codes. Retain the original forecaster, reader, scorer and motions. The diagnostic cannot establish pre-pickup predictability on its own.

## How to read the experiment

[Protocol](../../plans/revision-alignment.md) · [Manifest](../../outputs/revision-alignment-dev-20261212-v1/manifest.json) · [Sealed predictions](../../outputs/revision-alignment-dev-20261212-v1/decisions.sha256.json) · [Closure](../../outputs/revision-alignment-dev-20261212-v1/closed.json)

This development study uses the same left B far-lip seat, guides, fasteners at ±44 mm, cameras, lighting and acquisition code. We compare outcomes **within** each base length and command. Both bases use each of the same 12 new resets. The design crosses four x offsets and three yaw levels with small perturbations and lateral jitter. These ranges were chosen using earlier development evidence. They sample the range where +32 previously released and the range where +12 previously seated. Counts describe this deliberately chosen panel.

All six orders of −12, +12 and +32 occur twice per fixture. Each start contributes three actual Isaac Sim executions, shared by all policies and seeds. Starts were captured and choices locked and independently reproduced before motion. We recorded an evaluation-only tab pose at the last camera reading before PLACE, alongside the original wrist crop and finger inputs. We checked its joints and tick against PLACE entry. The terminal evaluator grades the tab 45 ticks after withdrawal. Every miss and withheld release stays in the records. No simulated pose or later score enters pre-pickup choice, motor control or fitting.

The primary comparison uses releases. It asks whether an already delivered grip distinguishes a tab that seats from one that fails after opening. Release is unknown at arrival. The all-arrivals comparison includes withheld branches. Ranking counts all possible success–failure pairs within a group, with half credit for ties. These pairs reuse resets. They are descriptive and cannot be treated as independent trials.

The matched comparisons use signed pitch and the signed displacement of the tab center from the seat center along x. To compare tilt, require an x difference at most 0.25 mm and a pitch difference at least 0.35°. To compare displacement, require a pitch difference at most 0.15° and an x difference at least 0.65 mm. The protocol requires two reset-disjoint pairs in a direction for a repeated contrast. These are design tolerances, separate from the unchanged physical seat test.

For the no-fit comparison, find the closest other reset by Euclidean distance on a recorded feature, then use that neighbor’s pitch or x as an estimate. Compare absolute error with the eligible median and the expected error of a random neighbor. For the scoring check, score each observed grip on its original image and all 12 pre-pickup nest images for that base, with the same three-command inference batch. Only the nest pixels change. The original diagonal must reproduce the recorded logits exactly. A change in the rank count indicates sensitivity to the crop. It does not identify a particular pixel or contact.

## Evidence and reproduction

[Trials](trials.csv) · [Choices](choices.csv) · [Pair differences](pairs.csv) · [Rank counts](results.json) · [Common nest scores](common-nest.csv) · [Alignment errors](alignment.csv) · [Verification](verification.json)

With the local lab environment and recorded outputs, the following commands recheck the closed study and reproduce the analysis without simulator motion. The previous master is preserved under `outputs/revision-study-baseline-v1.5-20261212/`. The collection code, prior metrics and protocol were sealed before capture. The [analysis digest](analysis.sha256) records the separate reporting code while acquisition was underway.

~~~bash
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py="$HOME/miniconda3/envs/lab/bin/python"
e=reports/revision-alignment-20261212
sha256sum --quiet -c "$e/parent-v1.5.sha256"
sha256sum --quiet -c "$e/SHA256SUMS"
"$py" -m training.revision_alignment.study audit
"$py" -m training.revision_alignment.audit
"$py" -m training.revision_alignment.verify
"$py" -m training.revision_alignment.view
"$py" -m pytest -q -p no:cacheprovider training/revision_alignment/tests training/revision_arrival/tests \
 training/revision_clearance/tests training/revision_qualification/tests training/revision_stage2/tests \
 training/revision_study/tests training/fixture_seat_evaluation/test_terminal.py
node docs/build_revisewam_master.cjs --check
~~~

The closure audit passed. All 11,694 PLACE commands were reconstructed with zero maximum absolute error. All 216 arrival codes and corresponding logits matched the recorded outputs. All 116 targeted tests passed. The viewer was checked against 156 ranking combinations and at a narrow viewport. The synchronized 99-page master passed the page-fit and source checks.
