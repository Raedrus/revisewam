# Prepared grasp-depth coverage v3

**Stage 5 completed. Gate passed.** Scope is simulated right-side Fixture A with known 24/35 mm guides and a 32 mm lip.

## Stage 1 · Grasp-height smoke

Selected height above the work surface **17.5 mm**. The selector chooses the qualifying candidate closest to a −11.5 mm mean measured depth.

| Height (mm) | Setting | Hold command (mm) | Lifted | Arrived | RGB hold (mm) | Depth (mm) | Tab top (px) | Blind label |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 16.5 | IO | -12 | yes | yes | -11.33 | -10.85 | 407 | missed |
| 16.5 | IO | +12 | yes | yes | 12.42 | -10.45 | 357 | seated |
| 16.5 | OI | -12 | yes | yes | -11.70 | -10.35 | 406 | seated |
| 16.5 | OI | +12 | yes | yes | 12.06 | -10.25 | 357 | missed |
| 17.5 | IO | -12 | yes | yes | -11.92 | -11.30 | 410 | missed |
| 17.5 | IO | +12 | yes | yes | 11.83 | -11.00 | 360 | seated |
| 17.5 | OI | -12 | yes | yes | -11.92 | -11.30 | 410 | seated |
| 17.5 | OI | +12 | yes | yes | 11.54 | -10.85 | 360 | missed |
| 18.5 | IO | -12 | yes | yes | -11.43 | -12.70 | 414 | missed |
| 18.5 | IO | +12 | yes | yes | 11.91 | -12.50 | 365 | seated |
| 18.5 | OI | -12 | yes | yes | -11.99 | -12.35 | 414 | seated |
| 18.5 | OI | +12 | yes | yes | 12.19 | -12.35 | 364 | missed |

| Height (mm) | Mean depth (mm) | Lift, arrive, readable | Strict reversal | Depth in range | +12 top row in range | Qualifies |
| --- | --- | --- | --- | --- | --- | --- |
| 16.5 | -10.48 | yes | yes | yes | yes | yes |
| 17.5 | -11.11 | yes | yes | yes | yes | yes |
| 18.5 | -12.47 | yes | yes | yes | yes | yes |

The v2 checksums and inherited manifests verified. The 12 smoke trials were excluded from all model splits. The first collection invocation stopped at import because a type annotation lacked an import. The import was fixed before Isaac started, and the same trial schedule was verified byte for byte.

[Smoke results](smoke.json) · [Blind review receipt](../smoke/scoring/review-receipt.json)

## Stage 2 · Fresh deep prepared holds

Deep training arrived 32/32 with 32/32 readable. Deep development arrived 16/16 with 16/16 readable. Strict physical reversal held in 3/4 development blocks.

| Development block | Comparable hold pairs | OI · −12/+12 | IO · −12/+12 | Support |
| --- | --- | --- | --- | --- |
| 1 | 2/2 | seated / missed | missed / seated | yes |
| 2 | 2/2 | seated / missed | missed / seated | yes |
| 3 | 2/2 | seated / missed | seated / seated | no |
| 4 | 2/2 | seated / missed | missed / seated | yes |

[Training physical results](deep_train.json) · [Development physical results](dev_deep.json)

## Stage 3 · R/V/Q fits on prepared Pool B

3/3 repaired seeds passed. The 224 training trials combined 96 original, 64 existing 24/35 mm, 32 v2 extremes, and 32 deep prepared holds. All fitted arms shared their 6+3+3+4 draws. Frozen tensors were hash-identical before and after fitting. The nest-only arm tied exactly within common nest crops at every evaluation.

| Arm | Seed | Step | Nominal blocks | Deep blocks | Old Brier | Nominal Brier | Deep Brier | Mean Brier | Min nominal R L2 | Min deep R L2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rvq-v3 | 0 | 600 | 4/4 | 3/4 | 0.00028 | 0.00060 | 0.05489 | 0.01859 | 2.427 | 2.412 |
| rvq-v3 | 1 | 600 | 4/4 | 3/4 | 0.00884 | 0.00148 | 0.05260 | 0.02097 | 2.312 | 2.539 |
| rvq-v3 | 2 | 550 | 4/4 | 3/4 | 0.00369 | 0.00030 | 0.05660 | 0.02019 | 1.964 | 2.244 |
| vq-v3-frozen-r | 0 | 200 | 4/4 | 3/4 | 0.00046 | 0.00398 | 0.04884 | 0.01776 | 2.651 | 1.313 |
| vq-v3-frozen-r | 1 | 550 | 4/4 | 3/4 | 0.00001 | 0.00425 | 0.05068 | 0.01831 | 1.735 | 2.225 |
| vq-v3-frozen-r | 2 | 450 | 4/4 | 3/4 | 0.00004 | 0.00079 | 0.05701 | 0.01928 | 1.535 | 1.899 |
| rvq-v2 | 0 | 0 | 4/4 | 2/4 | 0.00194 | 0.00014 | 0.13717 | 0.04641 | 2.651 | 1.313 |
| rvq-v2 | 1 | 0 | 4/4 | 3/4 | 0.00108 | 0.00009 | 0.06139 | 0.02085 | 1.735 | 2.225 |
| rvq-v2 | 2 | 0 | 4/4 | 0/4 | 0.00232 | 0.00003 | 0.27412 | 0.09216 | 1.535 | 1.899 |
| nest-only | 0 | 500 | 0/4 | 0/4 | 0.20290 | 0.20846 | 0.27200 | 0.22779 | 0.073 | 1.859 |
| nest-only | 1 | 450 | 0/4 | 0/4 | 0.20691 | 0.20233 | 0.27338 | 0.22754 | 0.052 | 2.821 |
| nest-only | 2 | 50 | 0/4 | 0/4 | 0.20387 | 0.20156 | 0.28408 | 0.22983 | 0.007 | 2.467 |

[Selected checkpoints and per-block scores](dev-downstream.json)

## Stage 4 · Rack-free G distillation

3/3 repaired seeds passed on the 144/36 rack-free Pool A split. The four comparisons per close pair match session and side. Their command trials retain the published command-specific reset jitter.

| Seed | Arrival MSE | Arrival cosine | Lift-to-arrival cosine | −12/+12 predicted | −12/+12 observed | +12/+32 predicted | +12/+32 observed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.00365 | 0.99859 | 0.99941 | 2.144 | 2.314 | 2.051 | 2.239 |
| 1 | 0.00346 | 0.99848 | 0.99922 | 1.861 | 1.863 | 2.363 | 2.416 |
| 2 | 0.00453 | 0.99799 | 0.99964 | 2.162 | 2.187 | 1.872 | 1.996 |

| Condition | Command (mm) | Mean arrival L2 · seed 0 | Seed 1 | Seed 2 |
| --- | --- | --- | --- | --- |
| free | -12 | 0.082 | 0.065 | 0.059 |
| free | 12 | 0.069 | 0.083 | 0.110 |
| free | 32 | 0.069 | 0.054 | 0.056 |
| stop_close | -12 | 0.161 | 0.269 | 0.091 |
| stop_close | 12 | 0.091 | 0.078 | 0.048 |
| stop_close | 32 | 0.218 | 0.121 | 0.315 |
| stop_far | -12 | 0.083 | 0.067 | 0.056 |
| stop_far | 12 | 0.079 | 0.083 | 0.135 |
| stop_far | 32 | 0.067 | 0.057 | 0.053 |

[Pool A validation and both close-stop pairs](adapter-val.json)

## Stage 5 · Fresh paired pre-pickup test

3/3 repaired seeds passed the primary gate. The 24 starts and all forecast choices were sealed before the 72 branches executed. Blind review found 72/72 readable branches. The executed oracle was 24/24.

All three repaired seeds reached 24/24 first-pass seats and 4/4 in every cell. OI close median margins were 0.878, 0.870, and 0.683. On the same starts, v2 also reached 24/24, with OI close margins of 0.005, 0.866, and 0.014. The frozen-reader control reached 24/24 and cleared the 0.25 OI close threshold on seeds 1 and 2. Updating V/Q with depth coverage was therefore sufficient to clear the gate in two seeds using the v2 reader and adapter. The joint arm cleared it in all three and had the lowest weighted forecast Brier in each seed.

The largest remaining calibration error in the close-stop diagnostic was an OI reset where +32 mm seated alongside +12 mm. The +32 branch had an RGB-estimated hold of +8.87 mm and a depth of −10.00 mm. All three repaired seeds assigned it a seating probability below 0.25 and chose the seated +12 branch. On the other three OI close resets, +32 mm missed and received forecast seating probabilities of 0.005–0.322. On IO close, +32 mm seated in 4/4 and received probabilities of 0.990–0.993. [Per-scene scores](prepickup.json)

Primary choices maximize forecast P(lift) × P(arrival) × P(seat). The IO free/far margin pools eight scenes. Observed arrival and seat-only estimates are diagnostic. A complete observed-arrival ranking requires all three commands in a scene. Fixed-command Brier uses deterministic branch scores.

The repaired reader used its newly distilled G. The frozen-reader control and v2 shared the v2 G. Prev-VQ and original used the original G.

| Method | Seed | Weighted seats | Seat-only seats | Weighted Brier | Seat Brier | OI close margin | IO free/far margin |
| --- | --- | --- | --- | --- | --- | --- | --- |
| rvq-v3 | 0 | 24/24 | 24/24 | 0.031 | 0.026 | 0.878 | 0.827 |
| rvq-v3 | 1 | 24/24 | 24/24 | 0.032 | 0.027 | 0.870 | 0.772 |
| rvq-v3 | 2 | 24/24 | 24/24 | 0.028 | 0.024 | 0.683 | 0.835 |
| vq-v3-frozen-r | 0 | 24/24 | 24/24 | 0.049 | 0.050 | 0.155 | 0.686 |
| vq-v3-frozen-r | 1 | 24/24 | 24/24 | 0.032 | 0.028 | 0.876 | 0.724 |
| vq-v3-frozen-r | 2 | 24/24 | 24/24 | 0.031 | 0.027 | 0.844 | 0.810 |
| rvq-v2 | 0 | 24/24 | 24/24 | 0.104 | 0.107 | 0.005 | 0.840 |
| rvq-v2 | 1 | 24/24 | 24/24 | 0.033 | 0.027 | 0.866 | 0.849 |
| rvq-v2 | 2 | 24/24 | 24/24 | 0.051 | 0.054 | 0.014 | 0.874 |
| prev-vq | 0 | 12/24 | 12/24 | 0.227 | 0.263 | 0.000 | 0.000 |
| prev-vq | 1 | 12/24 | 16/24 | 0.159 | 0.189 | 0.000 | 0.000 |
| prev-vq | 2 | 20/24 | 20/24 | 0.076 | 0.083 | 0.000 | 0.729 |
| original | 0 | 8/24 | 8/24 | 0.315 | 0.386 | 0.000 | 0.000 |
| original | 1 | 8/24 | 13/24 | 0.316 | 0.380 | 0.000 | 0.000 |
| original | 2 | 8/24 | 8/24 | 0.294 | 0.356 | 0.000 | 0.000 |
| Fixed -12 mm | — | 8/24 | — | 0.472 | — | 0.000 | 0.000 |
| Fixed +12 mm | — | 13/24 | — | 0.333 | — | 1.000 | 1.000 |
| Fixed +32 mm | — | 5/24 | — | 0.556 | — | 0.000 | 0.000 |

| Seed | ≥20 seats | Beats fixed +12 | Beats prev-vq | All cells ≥3 | OI close ≥.25 | IO free/far ≥.25 | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | pass | pass | pass | pass | pass | pass | pass |
| 1 | pass | pass | pass | pass | pass | pass | pass |
| 2 | pass | pass | pass | pass | pass | pass | pass |

| Seed | RVQ v3 comparator | Gains | Losses | Ties | Unresolved |
| --- | --- | --- | --- | --- | --- |
| 0 | rvq-v2 | 0 | 0 | 24 | 0 |
| 0 | vq-v3-frozen-r | 0 | 0 | 24 | 0 |
| 0 | prev-vq | 12 | 0 | 12 | 0 |
| 0 | fixed_plus_12 | 11 | 0 | 13 | 0 |
| 1 | rvq-v2 | 0 | 0 | 24 | 0 |
| 1 | vq-v3-frozen-r | 0 | 0 | 24 | 0 |
| 1 | prev-vq | 12 | 0 | 12 | 0 |
| 1 | fixed_plus_12 | 11 | 0 | 13 | 0 |
| 2 | rvq-v2 | 0 | 0 | 24 | 0 |
| 2 | vq-v3-frozen-r | 0 | 0 | 24 | 0 |
| 2 | prev-vq | 4 | 0 | 20 | 0 |
| 2 | fixed_plus_12 | 11 | 0 | 13 | 0 |

### Six-cell breakdown

Each cell shows seats over scheduled scenes and the median score for the selected branch minus the highest score among missed branches. An undefined margin is marked with a dash.

| Method | Seed | Inputs | Score | OI/free | OI/far | OI/close | IO/free | IO/far | IO/close | All seats | Brier (readable n) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rvq-v3 | 0 | forecast | weighted | 4/4 (0.884) | 4/4 (0.884) | 4/4 (0.878) | 4/4 (0.827) | 4/4 (0.827) | 4/4 (0.824) | 24/24 | 0.031 (72) |
| rvq-v3 | 0 | forecast | seat | 4/4 (0.993) | 4/4 (0.993) | 4/4 (0.986) | 4/4 (0.928) | 4/4 (0.928) | 4/4 (0.926) | 24/24 | 0.026 (72) |
| rvq-v3 | 0 | observed_arrival | weighted | 4/4 (0.884) | 4/4 (0.884) | 4/4 (0.883) | 4/4 (0.825) | 4/4 (0.825) | 4/4 (0.823) | 24/24 | 0.031 (72) |
| rvq-v3 | 0 | observed_arrival | seat | 4/4 (0.993) | 4/4 (0.992) | 4/4 (0.991) | 4/4 (0.926) | 4/4 (0.926) | 4/4 (0.924) | 24/24 | 0.026 (72) |
| rvq-v3 | 1 | forecast | weighted | 4/4 (0.874) | 4/4 (0.874) | 4/4 (0.870) | 4/4 (0.772) | 4/4 (0.772) | 4/4 (0.780) | 24/24 | 0.032 (72) |
| rvq-v3 | 1 | forecast | seat | 4/4 (0.990) | 4/4 (0.990) | 4/4 (0.988) | 4/4 (0.876) | 4/4 (0.876) | 4/4 (0.887) | 24/24 | 0.027 (72) |
| rvq-v3 | 1 | observed_arrival | weighted | 4/4 (0.874) | 4/4 (0.874) | 4/4 (0.872) | 4/4 (0.779) | 4/4 (0.778) | 4/4 (0.775) | 24/24 | 0.032 (72) |
| rvq-v3 | 1 | observed_arrival | seat | 4/4 (0.991) | 4/4 (0.991) | 4/4 (0.990) | 4/4 (0.884) | 4/4 (0.883) | 4/4 (0.881) | 24/24 | 0.027 (72) |
| rvq-v3 | 2 | forecast | weighted | 4/4 (0.879) | 4/4 (0.879) | 4/4 (0.683) | 4/4 (0.835) | 4/4 (0.835) | 4/4 (0.830) | 24/24 | 0.028 (72) |
| rvq-v3 | 2 | forecast | seat | 4/4 (0.990) | 4/4 (0.989) | 4/4 (0.770) | 4/4 (0.941) | 4/4 (0.941) | 4/4 (0.937) | 24/24 | 0.024 (72) |
| rvq-v3 | 2 | observed_arrival | weighted | 4/4 (0.878) | 4/4 (0.878) | 4/4 (0.834) | 4/4 (0.839) | 4/4 (0.838) | 4/4 (0.832) | 24/24 | 0.031 (72) |
| rvq-v3 | 2 | observed_arrival | seat | 4/4 (0.988) | 4/4 (0.988) | 4/4 (0.940) | 4/4 (0.945) | 4/4 (0.944) | 4/4 (0.939) | 24/24 | 0.027 (72) |
| vq-v3-frozen-r | 0 | forecast | weighted | 4/4 (0.885) | 4/4 (0.884) | 4/4 (0.155) | 4/4 (0.680) | 4/4 (0.691) | 4/4 (0.246) | 24/24 | 0.049 (72) |
| vq-v3-frozen-r | 0 | forecast | seat | 4/4 (0.994) | 4/4 (0.993) | 4/4 (0.174) | 4/4 (0.764) | 4/4 (0.776) | 4/4 (0.277) | 24/24 | 0.050 (72) |
| vq-v3-frozen-r | 0 | observed_arrival | weighted | 4/4 (0.887) | 4/4 (0.887) | 4/4 (0.096) | 4/4 (0.693) | 4/4 (0.702) | 4/4 (0.664) | 24/24 | 0.061 (72) |
| vq-v3-frozen-r | 0 | observed_arrival | seat | 4/4 (0.996) | 4/4 (0.996) | 4/4 (0.108) | 4/4 (0.778) | 4/4 (0.789) | 4/4 (0.746) | 24/24 | 0.065 (72) |
| vq-v3-frozen-r | 1 | forecast | weighted | 4/4 (0.880) | 4/4 (0.880) | 4/4 (0.876) | 4/4 (0.724) | 4/4 (0.721) | 4/4 (0.730) | 24/24 | 0.032 (72) |
| vq-v3-frozen-r | 1 | forecast | seat | 4/4 (0.998) | 4/4 (0.998) | 4/4 (0.994) | 4/4 (0.822) | 4/4 (0.818) | 4/4 (0.830) | 24/24 | 0.028 (72) |
| vq-v3-frozen-r | 1 | observed_arrival | weighted | 4/4 (0.880) | 4/4 (0.880) | 4/4 (0.878) | 4/4 (0.720) | 4/4 (0.716) | 4/4 (0.722) | 24/24 | 0.033 (72) |
| vq-v3-frozen-r | 1 | observed_arrival | seat | 4/4 (0.998) | 4/4 (0.998) | 4/4 (0.996) | 4/4 (0.817) | 4/4 (0.813) | 4/4 (0.821) | 24/24 | 0.029 (72) |
| vq-v3-frozen-r | 2 | forecast | weighted | 4/4 (0.886) | 4/4 (0.886) | 4/4 (0.844) | 4/4 (0.810) | 4/4 (0.808) | 4/4 (0.832) | 24/24 | 0.031 (72) |
| vq-v3-frozen-r | 2 | forecast | seat | 4/4 (0.998) | 4/4 (0.998) | 4/4 (0.951) | 4/4 (0.912) | 4/4 (0.910) | 4/4 (0.939) | 24/24 | 0.027 (72) |
| vq-v3-frozen-r | 2 | observed_arrival | weighted | 4/4 (0.886) | 4/4 (0.886) | 4/4 (0.868) | 4/4 (0.813) | 4/4 (0.810) | 4/4 (0.826) | 24/24 | 0.031 (72) |
| vq-v3-frozen-r | 2 | observed_arrival | seat | 4/4 (0.998) | 4/4 (0.998) | 4/4 (0.978) | 4/4 (0.916) | 4/4 (0.913) | 4/4 (0.932) | 24/24 | 0.027 (72) |
| rvq-v2 | 0 | forecast | weighted | 4/4 (0.876) | 4/4 (0.876) | 4/4 (0.005) | 4/4 (0.840) | 4/4 (0.839) | 4/4 (0.002) | 24/24 | 0.104 (72) |
| rvq-v2 | 0 | forecast | seat | 4/4 (0.984) | 4/4 (0.984) | 4/4 (0.005) | 4/4 (0.944) | 4/4 (0.942) | 4/4 (0.003) | 24/24 | 0.107 (72) |
| rvq-v2 | 0 | observed_arrival | weighted | 4/4 (0.878) | 4/4 (0.878) | 4/4 (0.008) | 4/4 (0.850) | 4/4 (0.849) | 4/4 (0.107) | 24/24 | 0.093 (72) |
| rvq-v2 | 0 | observed_arrival | seat | 4/4 (0.987) | 4/4 (0.987) | 4/4 (0.008) | 4/4 (0.955) | 4/4 (0.954) | 4/4 (0.120) | 24/24 | 0.095 (72) |
| rvq-v2 | 1 | forecast | weighted | 4/4 (0.872) | 4/4 (0.872) | 4/4 (0.866) | 4/4 (0.849) | 4/4 (0.848) | 4/4 (0.849) | 24/24 | 0.033 (72) |
| rvq-v2 | 1 | forecast | seat | 4/4 (0.988) | 4/4 (0.988) | 4/4 (0.983) | 4/4 (0.963) | 4/4 (0.963) | 4/4 (0.965) | 24/24 | 0.027 (72) |
| rvq-v2 | 1 | observed_arrival | weighted | 4/4 (0.872) | 4/4 (0.872) | 4/4 (0.868) | 4/4 (0.850) | 4/4 (0.849) | 4/4 (0.846) | 24/24 | 0.033 (72) |
| rvq-v2 | 1 | observed_arrival | seat | 4/4 (0.988) | 4/4 (0.988) | 4/4 (0.985) | 4/4 (0.964) | 4/4 (0.964) | 4/4 (0.962) | 24/24 | 0.028 (72) |
| rvq-v2 | 2 | forecast | weighted | 4/4 (0.878) | 4/4 (0.877) | 4/4 (0.014) | 4/4 (0.874) | 4/4 (0.873) | 4/4 (0.837) | 24/24 | 0.051 (72) |
| rvq-v2 | 2 | forecast | seat | 4/4 (0.988) | 4/4 (0.988) | 4/4 (0.014) | 4/4 (0.984) | 4/4 (0.984) | 4/4 (0.945) | 24/24 | 0.054 (72) |
| rvq-v2 | 2 | observed_arrival | weighted | 4/4 (0.877) | 4/4 (0.877) | 3/4 (0.004) | 4/4 (0.875) | 4/4 (0.875) | 4/4 (0.829) | 23/24 | 0.052 (72) |
| rvq-v2 | 2 | observed_arrival | seat | 4/4 (0.988) | 4/4 (0.987) | 3/4 (0.004) | 4/4 (0.985) | 4/4 (0.985) | 4/4 (0.935) | 23/24 | 0.055 (72) |
| prev-vq | 0 | forecast | weighted | 4/4 (0.879) | 4/4 (0.879) | 0/4 (0.000) | 0/4 (0.000) | 0/4 (0.000) | 4/4 (0.040) | 12/24 | 0.227 (72) |
| prev-vq | 0 | forecast | seat | 4/4 (0.987) | 4/4 (0.987) | 0/4 (0.000) | 0/4 (0.000) | 0/4 (0.000) | 4/4 (0.045) | 12/24 | 0.263 (72) |
| prev-vq | 0 | observed_arrival | weighted | 4/4 (0.878) | 4/4 (0.878) | 4/4 (0.001) | 0/4 (0.000) | 0/4 (0.000) | 4/4 (0.607) | 16/24 | 0.180 (72) |
| prev-vq | 0 | observed_arrival | seat | 4/4 (0.986) | 4/4 (0.986) | 4/4 (0.001) | 0/4 (0.000) | 0/4 (0.000) | 4/4 (0.682) | 16/24 | 0.209 (72) |
| prev-vq | 1 | forecast | weighted | 4/4 (0.866) | 4/4 (0.866) | 0/4 (0.000) | 0/4 (0.000) | 0/4 (0.000) | 4/4 (0.844) | 12/24 | 0.159 (72) |
| prev-vq | 1 | forecast | seat | 4/4 (0.982) | 4/4 (0.982) | 4/4 (0.001) | 0/4 (0.000) | 0/4 (0.000) | 4/4 (0.959) | 16/24 | 0.189 (72) |
| prev-vq | 1 | observed_arrival | weighted | 4/4 (0.866) | 4/4 (0.866) | 4/4 (0.002) | 0/4 (0.000) | 0/4 (0.000) | 4/4 (0.848) | 16/24 | 0.159 (72) |
| prev-vq | 1 | observed_arrival | seat | 4/4 (0.982) | 4/4 (0.982) | 4/4 (0.003) | 0/4 (0.000) | 0/4 (0.000) | 4/4 (0.964) | 16/24 | 0.189 (72) |
| prev-vq | 2 | forecast | weighted | 4/4 (0.882) | 4/4 (0.882) | 0/4 (0.000) | 4/4 (0.723) | 4/4 (0.739) | 4/4 (0.843) | 20/24 | 0.076 (72) |
| prev-vq | 2 | forecast | seat | 4/4 (0.993) | 4/4 (0.993) | 0/4 (0.000) | 4/4 (0.814) | 4/4 (0.832) | 4/4 (0.951) | 20/24 | 0.083 (72) |
| prev-vq | 2 | observed_arrival | weighted | 4/4 (0.881) | 4/4 (0.881) | 0/4 (0.000) | 4/4 (0.614) | 4/4 (0.621) | 4/4 (0.853) | 20/24 | 0.092 (72) |
| prev-vq | 2 | observed_arrival | seat | 4/4 (0.992) | 4/4 (0.992) | 4/4 (0.000) | 4/4 (0.691) | 4/4 (0.699) | 4/4 (0.963) | 24/24 | 0.104 (72) |
| original | 0 | forecast | weighted | 4/4 (0.133) | 4/4 (0.154) | 0/4 (0.000) | 0/4 (0.000) | 0/4 (0.000) | 0/4 (0.000) | 8/24 | 0.315 (72) |
| original | 0 | forecast | seat | 4/4 (0.150) | 4/4 (0.173) | 0/4 (0.000) | 0/4 (0.000) | 0/4 (0.000) | 0/4 (0.000) | 8/24 | 0.386 (72) |
| original | 0 | observed_arrival | weighted | 4/4 (0.097) | 4/4 (0.094) | 4/4 (0.000) | 0/4 (0.000) | 0/4 (0.000) | 1/4 (0.000) | 13/24 | 0.322 (72) |
| original | 0 | observed_arrival | seat | 4/4 (0.108) | 4/4 (0.106) | 4/4 (0.000) | 0/4 (0.000) | 0/4 (0.000) | 1/4 (0.000) | 13/24 | 0.396 (72) |
| original | 1 | forecast | weighted | 4/4 (0.327) | 4/4 (0.324) | 0/4 (0.000) | 0/4 (0.000) | 0/4 (0.000) | 0/4 (0.000) | 8/24 | 0.316 (72) |
| original | 1 | forecast | seat | 4/4 (0.370) | 4/4 (0.367) | 4/4 (0.001) | 0/4 (0.000) | 0/4 (0.000) | 1/4 (0.000) | 13/24 | 0.380 (72) |
| original | 1 | observed_arrival | weighted | 4/4 (0.298) | 4/4 (0.308) | 4/4 (0.001) | 0/4 (0.000) | 0/4 (0.000) | 1/4 (0.000) | 13/24 | 0.315 (72) |
| original | 1 | observed_arrival | seat | 4/4 (0.337) | 4/4 (0.348) | 4/4 (0.002) | 0/4 (0.000) | 0/4 (0.000) | 1/4 (0.000) | 13/24 | 0.379 (72) |
| original | 2 | forecast | weighted | 4/4 (0.342) | 4/4 (0.423) | 0/4 (0.000) | 0/4 (0.000) | 0/4 (0.000) | 0/4 (0.000) | 8/24 | 0.294 (72) |
| original | 2 | forecast | seat | 4/4 (0.384) | 4/4 (0.476) | 0/4 (0.000) | 0/4 (0.000) | 0/4 (0.000) | 0/4 (0.000) | 8/24 | 0.356 (72) |
| original | 2 | observed_arrival | weighted | 4/4 (0.150) | 4/4 (0.125) | 0/4 (0.000) | 0/4 (0.000) | 0/4 (0.000) | 0/4 (0.000) | 8/24 | 0.309 (72) |
| original | 2 | observed_arrival | seat | 4/4 (0.168) | 4/4 (0.141) | 0/4 (0.000) | 0/4 (0.000) | 0/4 (0.000) | 0/4 (0.000) | 8/24 | 0.382 (72) |
| Fixed -12 mm | — | fixed | fixed | 4/4 (1.000) | 4/4 (1.000) | 0/4 (0.000) | 0/4 (0.000) | 0/4 (0.000) | 0/4 (0.000) | 8/24 | 0.472 (72) |
| Fixed +12 mm | — | fixed | fixed | 0/4 (0.000) | 0/4 (0.000) | 4/4 (1.000) | 4/4 (1.000) | 4/4 (1.000) | 1/4 (0.000) | 13/24 | 0.333 (72) |
| Fixed +32 mm | — | fixed | fixed | 0/4 (0.000) | 0/4 (0.000) | 1/4 (0.000) | 0/4 (0.000) | 0/4 (0.000) | 4/4 (1.000) | 5/24 | 0.556 (72) |

### Close-stop +32 mm diagnostic

Each method shows forecast seating probability, forecast weighted score, and observed-arrival seating probability in that order. The hold and depth values are RGB projection estimates.

| Setting | Reset | Seed | Outcome | Hold (mm) | Top (px) | Depth (mm) | rvq-v3 | vq-v3-frozen-r | rvq-v2 | prev-vq | original |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| IO | 1 | 0 | seated | 8.87 | 362 | -10.00 | 0.993 / 0.884 / 0.995 | 0.737 / 0.656 / 0.988 | 0.019 / 0.017 / 0.238 | 0.059 / 0.052 / 0.867 | 0.983 / 0.875 / 0.958 |
| IO | 1 | 1 | seated | 8.87 | 362 | -10.00 | 0.990 / 0.871 / 0.990 | 0.998 / 0.878 / 0.998 | 0.977 / 0.859 / 0.975 | 0.967 / 0.850 / 0.975 | 0.679 / 0.597 / 0.640 |
| IO | 1 | 2 | seated | 8.87 | 362 | -10.00 | 0.991 / 0.878 / 0.993 | 0.997 / 0.884 / 0.998 | 0.937 / 0.831 / 0.968 | 0.952 / 0.844 / 0.967 | 0.978 / 0.867 / 0.980 |
| IO | 2 | 0 | seated | 8.87 | 362 | -10.00 | 0.993 / 0.884 / 0.995 | 0.755 / 0.672 / 0.990 | 0.019 / 0.017 / 0.401 | 0.063 / 0.056 / 0.912 | 0.983 / 0.875 / 0.953 |
| IO | 2 | 1 | seated | 8.87 | 362 | -10.00 | 0.990 / 0.871 / 0.990 | 0.998 / 0.878 / 0.998 | 0.978 / 0.860 / 0.976 | 0.970 / 0.853 / 0.977 | 0.680 / 0.598 / 0.647 |
| IO | 2 | 2 | seated | 8.87 | 362 | -10.00 | 0.991 / 0.878 / 0.993 | 0.997 / 0.884 / 0.998 | 0.951 / 0.843 / 0.977 | 0.960 / 0.851 / 0.975 | 0.978 / 0.867 / 0.978 |
| IO | 3 | 0 | seated | 10.37 | 366 | -11.95 | 0.993 / 0.884 / 0.995 | 0.751 / 0.669 / 0.933 | 0.019 / 0.017 / 0.031 | 0.061 / 0.054 / 0.529 | 0.983 / 0.875 / 0.972 |
| IO | 3 | 1 | seated | 10.37 | 366 | -11.95 | 0.990 / 0.871 / 0.990 | 0.998 / 0.878 / 0.998 | 0.977 / 0.860 / 0.975 | 0.967 / 0.851 / 0.971 | 0.680 / 0.598 / 0.670 |
| IO | 3 | 2 | seated | 10.37 | 366 | -11.95 | 0.991 / 0.878 / 0.992 | 0.997 / 0.884 / 0.997 | 0.950 / 0.842 / 0.909 | 0.958 / 0.850 / 0.971 | 0.978 / 0.867 / 0.980 |
| IO | 4 | 0 | seated | 9.20 | 364 | -10.75 | 0.993 / 0.884 / 0.995 | 0.762 / 0.678 / 0.957 | 0.019 / 0.017 / 0.037 | 0.062 / 0.055 / 0.422 | 0.983 / 0.875 / 0.974 |
| IO | 4 | 1 | seated | 9.20 | 364 | -10.75 | 0.990 / 0.871 / 0.990 | 0.998 / 0.878 / 0.998 | 0.977 / 0.860 / 0.971 | 0.968 / 0.852 / 0.970 | 0.679 / 0.597 / 0.680 |
| IO | 4 | 2 | seated | 9.20 | 364 | -10.75 | 0.991 / 0.878 / 0.992 | 0.997 / 0.884 / 0.996 | 0.945 / 0.838 / 0.818 | 0.957 / 0.848 / 0.948 | 0.978 / 0.867 / 0.984 |
| OI | 1 | 0 | missed | 9.77 | 364 | -11.05 | 0.012 / 0.010 / 0.006 | 0.842 / 0.750 / 0.895 | 0.974 / 0.867 / 0.982 | 0.949 / 0.845 / 0.533 | 0.984 / 0.876 / 0.977 |
| OI | 1 | 1 | missed | 9.77 | 364 | -11.05 | 0.005 / 0.004 / 0.004 | 0.002 / 0.002 / 0.001 | 0.004 / 0.003 / 0.003 | 0.003 / 0.003 / 0.003 | 0.678 / 0.596 / 0.688 |
| OI | 1 | 2 | missed | 9.77 | 364 | -11.05 | 0.322 / 0.286 / 0.076 | 0.008 / 0.007 / 0.030 | 0.976 / 0.865 / 0.988 | 0.192 / 0.170 / 0.671 | 0.977 / 0.866 / 0.984 |
| OI | 2 | 0 | seated | 8.87 | 362 | -10.00 | 0.011 / 0.010 / 0.004 | 0.802 / 0.714 / 0.011 | 0.972 / 0.866 / 0.588 | 0.948 / 0.844 / 0.020 | 0.984 / 0.876 / 0.951 |
| OI | 2 | 1 | seated | 8.87 | 362 | -10.00 | 0.005 / 0.004 / 0.003 | 0.002 / 0.001 / 0.002 | 0.003 / 0.003 / 0.003 | 0.003 / 0.003 / 0.003 | 0.677 / 0.595 / 0.648 |
| OI | 2 | 2 | seated | 8.87 | 362 | -10.00 | 0.247 / 0.219 / 0.017 | 0.007 / 0.007 / 0.006 | 0.974 / 0.863 / 0.963 | 0.167 / 0.148 / 0.163 | 0.977 / 0.866 / 0.978 |
| OI | 3 | 0 | missed | 10.38 | 366 | -11.95 | 0.010 / 0.009 / 0.006 | 0.765 / 0.681 / 0.963 | 0.971 / 0.865 / 0.984 | 0.944 / 0.840 / 0.670 | 0.984 / 0.876 / 0.979 |
| OI | 3 | 1 | missed | 10.38 | 366 | -11.95 | 0.005 / 0.004 / 0.004 | 0.002 / 0.001 / 0.001 | 0.003 / 0.003 / 0.003 | 0.003 / 0.003 / 0.003 | 0.676 / 0.594 / 0.670 |
| OI | 3 | 2 | missed | 10.38 | 366 | -11.95 | 0.218 / 0.194 / 0.155 | 0.007 / 0.006 / 0.070 | 0.972 / 0.862 / 0.989 | 0.149 / 0.132 / 0.830 | 0.977 / 0.866 / 0.986 |
| OI | 4 | 0 | missed | 10.38 | 366 | -11.95 | 0.011 / 0.010 / 0.005 | 0.802 / 0.714 / 0.881 | 0.973 / 0.866 / 0.982 | 0.949 / 0.844 / 0.174 | 0.984 / 0.876 / 0.971 |
| OI | 4 | 1 | missed | 10.38 | 366 | -11.95 | 0.005 / 0.004 / 0.003 | 0.002 / 0.001 / 0.001 | 0.003 / 0.003 / 0.003 | 0.003 / 0.003 / 0.002 | 0.676 / 0.595 / 0.647 |
| OI | 4 | 2 | missed | 10.38 | 366 | -11.95 | 0.232 / 0.205 / 0.034 | 0.007 / 0.006 / 0.011 | 0.973 / 0.862 / 0.983 | 0.158 / 0.140 / 0.166 | 0.977 / 0.866 / 0.978 |

[Full branch scores](prepickup.json) · [Decision seal](../prepickup/decisions.sha256.json) · [Blind review receipt](../prepickup/scoring/review-receipt.json)

## Sensor boundary

The model inputs were RGB crops, joint and finger encoder features, and public commands. Prepared grasp height and fixture settings controlled acquisition. Measured depth, hold offset, and tab top were diagnostic. Retained grasp, carry and place skills executed the branches. Learning the low-level skills remains separate work.

## Verification

27 passed in 4.48s

[Test output](pytest.log) · [Checksums](verification.json)
