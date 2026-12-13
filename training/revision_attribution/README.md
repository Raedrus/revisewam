# Phase 2D verification

[Pre-motion protocol](../../plans/revision-attribution.md) · [Report](../../reports/revision-attribution-20261213/README.md) · [Parent study](../revision_isolation/README.md)

Run at the repository root with the original lab environment and local output archives. These replay commands read saved sensors and verdicts. They do not launch a simulator or optimizer. Existing analysis products must reproduce byte for byte.

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
py="$HOME/miniconda3/envs/lab/bin/python"
g=reports/revision-attribution-20261213
sha256sum --quiet -c "$g/SHA256SUMS"
"$py" -m pytest -q -p no:cacheprovider training/revision_attribution/tests
for stage in sensors boundary transfer evaluate results audit figure close; do
  "$py" -m "training.revision_attribution.$stage" || exit 1
done
```

## Evidence flow

1. [protocol.py](protocol.py) checks frozen sources and locks the design, assignment, ranker and collector. The one-time acquisition sequence was `protocol`, `collect capture 2`, `rank`, `collect execute 2`. One Isaac session per condition per phase ran with at most two concurrent sessions. Do not reissue this experiment in its existing directory. Keep `outputs/revision-attribution-20261213-v1/` and the two archived setup checks.
2. [setup.py](setup.py) attaches static pads to the inherited right IO rack scene using the 2C support dimensions, relative offsets and starting drop height. The earlier passive grasp-state logger stays disabled. Static transforms are for integrity. The original simulator runner writes a separate terminal audit only after withdrawal and settling. Two initial setup checks stopped at the first two scene constructions before start data or motions. Both have independent ledgers. The final check bounds the difference between requested and recorded unit-axis components at 0.0001 and between the pad and stop axes at 0.000001. Translation tolerance is one micrometre. Compare execution and capture transforms exactly.
3. [rank.py](rank.py) uses only raw start RGB and measured joints. It ignores the simulator runner's saved goal-based crop and saved tip. The existing sensor preprocessing infers a calibrated station from RGB, computes the tip from joints and rectifies the rack crop. [decision.py](decision.py) evaluates only the incumbent for three public offsets and three pinned seeds. It multiplies predicted lift, arrival and seating probabilities and chooses the first maximum in ascending order. Reverse replay precedes any motion.
4. [collect.py](collect.py) shares decision RGB with initial localization, keeps live reset images for audit and preserves every feedback stream. [record.py](record.py) adds measured joints and target taps around the unchanged GRASP and CARRY functions. The original PLACE tracer remains in use. All commands are scheduled in advance. A chosen branch is evaluated from the same full-menu experiment.
5. [sensors.py](sensors.py) can follow completed sensor receipts during acquisition. It checks images, measured joints, every skill target and the incumbent scores. It substitutes observed arrival codes as a separate retrospective test. The same station, predicted transport probabilities, scorer, command order and tie handling apply. An incomplete arrival menu gets no substituted ranking. No terminal grades are read by this analysis. The measurement ledger binds the substitutions before terminal evaluation.
6. [boundary.py](boundary.py) independently reconstructs the forward calls in reverse order, including explicit grip-transition steps, fixture encoder and scorer calls. The reader input is rebuilt directly from the arrival crop and last four encoder pairs and sums. Python file reads are guarded during tensor and controller replay. [transfer.py](transfer.py) separately checks the +12 wrist silhouette effect and support sensitivity of all three codes. These diagnostics do not influence choices or change the registered rules.
7. [evaluate.py](evaluate.py) checks the issue seal, trial order, complete menu membership, placement trace, physical setup and terminal labels using the frozen seating checker. [results.py](results.py) applies the registered rules. Rows in the report use one-based condition and draw numbers, zero-based seeds and repeats. [audit.py](audit.py) independently reconstructs seat counts and decisions from the recorded terminal checks. [figure.py](figure.py) displays all conditions. [close.py](close.py) checks the nested receipts and locks the final analysis and report. Analysis code is sealed separately from the pre-motion specification.
