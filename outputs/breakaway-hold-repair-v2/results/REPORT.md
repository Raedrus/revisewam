# Four-hold breakaway repair v2

**Stage 5 completed.** **Gate failed.** The scope is simulated right-side Fixture A with the known 24/35 mm geometry and a 32 mm lip.

## Stage 1 · Evidence and splits

The archived v1 diagnosis and original seals verified. The reused smoke evidence showed that −34 and +32 mm were visible and missed with either guide arrangement. Prepared +4 and +8 mm both seated with either arrangement, so they are absent from this repair. Their projected tab position can overlap the lower-in-finger breakaway grasps described in the archived diagnosis.

The extra-training, four-hold development, and pre-pickup plans were committed before collection. Their identifiers and reset jitter were disjoint from prior collections, including the v1 smoke, the archived pre-pickup evaluation and all prior sealed tests. The inherited Pool B splits were hash-verified.

[v2 precommit](../precommit.json) · [Archived diagnosis](../../breakaway-hold-repair-v1/diagnosis/archived_diagnosis.json) · [Archived smoke](../../breakaway-hold-repair-v1/results/smoke.json)

## Stage 2 · Prepared holds

Extra training arrived 32/32 with 32/32 readable. Across the extra trials, 32/32 were visually classified as missed. Development arrived 32/32 with 32/32 readable. The physical pattern passed in 4/4 development blocks.

| Block | Comparable pairs | OI · −34/−12/+12/+32 | IO · −34/−12/+12/+32 | Support |
| --- | --- | --- | --- | --- |
| 1 | 4/4 | missed / seated / missed / missed | missed / missed / seated / missed | Pass |
| 2 | 4/4 | missed / seated / missed / missed | missed / missed / seated / missed | Pass |
| 3 | 4/4 | missed / seated / missed / missed | missed / missed / seated / missed | Pass |
| 4 | 4/4 | missed / seated / missed / missed | missed / missed / seated / missed | Pass |

[Extra training and review receipt](extra_train.json) · [Development and review receipt](dev_4hold.json)

## Stage 3 · R/V/Q training

Gate passed for 3/3 repaired seeds. Pool B comprised 192 training trials (96 original, 64 inherited 24/35 mm, 32 added extremes), 48 original development trials, and 32 fresh four-hold development trials. The three fitted arms used identical draws and frozen base-model tensors. RVQ used two wrist views for its augmentation loss. The controls used frozen codes from the unaugmented wrist and an augmented nest crop. The fitted nest-only arm had exact within-nest ties at each evaluation step.

| Arm | Seed | Step | Four holds | Two-hold reversal | Original Brier | New Brier | Mean Brier | Min R distance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rvq | 0 | 450 | 4/4 | 4/4 | 0.0019 | 0.0001 | 0.0010 | 2.651 |
| rvq | 1 | 550 | 4/4 | 4/4 | 0.0011 | 0.0001 | 0.0006 | 1.735 |
| rvq | 2 | 500 | 4/4 | 4/4 | 0.0023 | 0.0000 | 0.0012 | 1.535 |
| vq-expanded | 0 | 550 | 0/4 | 4/4 | 0.0027 | 0.0517 | 0.0272 | 0.073 |
| vq-expanded | 1 | 600 | 0/4 | 4/4 | 0.0117 | 0.0628 | 0.0373 | 0.052 |
| vq-expanded | 2 | 500 | 0/4 | 4/4 | 0.0013 | 0.0558 | 0.0286 | 0.007 |
| nest-only | 0 | 250 | 0/4 | 0/4 | 0.2072 | 0.1863 | 0.1967 | 0.073 |
| nest-only | 1 | 250 | 0/4 | 0/4 | 0.2089 | 0.1877 | 0.1983 | 0.052 |
| nest-only | 2 | 450 | 0/4 | 0/4 | 0.2046 | 0.1862 | 0.1954 | 0.007 |
| prev-vq | 0 | 0 | 0/4 | 4/4 | 0.0235 | 0.2460 | 0.1347 | 0.073 |
| prev-vq | 1 | 0 | 0/4 | 4/4 | 0.0490 | 0.2437 | 0.1463 | 0.052 |
| prev-vq | 2 | 0 | 0/4 | 4/4 | 0.0018 | 0.1338 | 0.0678 | 0.007 |

[Checkpoint selection and all four-hold margins](dev-downstream.json)

## Stage 4 · Rack-free G distillation

Gate passed for 3/3 repaired seeds on the 144/36 Pool A split. Close-stop separation compares −12 and +12 mm in four pairs matched by held-out session and side. The original Pool A command trials within a pair have different reset jitter.

| Seed | Arrival MSE | Arrival cosine | Lift-to-arrival cosine | Close predicted L2 | Close observed L2 |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.0267 | 0.9934 | 0.9979 | 1.742 | 2.264 |
| 1 | 0.0028 | 0.9989 | 0.9993 | 1.367 | 1.332 |
| 2 | 0.0056 | 0.9973 | 0.9995 | 1.112 | 1.259 |

| Condition | Command (mm) | Mean arrival L2 · seed 0 | Seed 1 | Seed 2 |
| --- | --- | --- | --- | --- |
| free | -12 | 0.302 | 0.058 | 0.043 |
| free | 12 | 0.246 | 0.085 | 0.176 |
| free | 32 | 0.248 | 0.091 | 0.090 |
| stop_close | -12 | 0.494 | 0.171 | 0.202 |
| stop_close | 12 | 0.412 | 0.100 | 0.081 |
| stop_close | 32 | 0.346 | 0.137 | 0.187 |
| stop_far | -12 | 0.284 | 0.054 | 0.050 |
| stop_far | 12 | 0.251 | 0.091 | 0.175 |
| stop_far | 32 | 0.247 | 0.092 | 0.101 |

[Pool A validation and per-pair details](adapter-val.json)

## Stage 5 · Paired pre-pickup evaluation

1/3 repaired seeds passed the primary gate. All 24 starts were captured before sealing decisions. The 72 branches then ran with 72/72 readable outcomes. Selecting any seated executed branch gives an oracle ceiling of 24/24.

All three RVQ seeds selected a seated branch in all 24 scenes, with 4/4 in each cell. The gate failed because only seed 1 cleared the 0.25 OI close median-margin threshold. The three margins were 0.0042, 0.8662 and 0.0120. The run stopped at the sealed cohort. IO free and IO far each reached 4/4 for all seeds, with pooled median margins above 0.83.

At OI close, +12 mm seated in 4/4, while −12 and +32 mm each missed in 4/4. All repaired seeds chose +12 mm. Seeds 0 and 2 still assigned forecast seating probabilities of 0.971–0.977 to the missed +32 mm branch. Using actual arrival RGB and encoders left the corresponding weighted OI close margins at 0.0075 and 0.0065. The near ties persisted with measured arrivals, identifying a residual error in the R/V/Q scoring path. At IO close, +32 mm seated in 4/4 and also won for every seed. Seed 0 assigned it a low probability of about 0.019.

The +32 mm close-stop branches had estimated holds of 9.77–10.66 mm, top rows of 364–366 px, and projected depths of −12.10 to −11.05 mm relative to the tool tip. The residual OI error is consistent with the prepared-to-breakaway depth shift described in v1. The evaluation did not vary depth at a fixed longitudinal hold, so the measurements leave its causal contribution unresolved. [Branch scores](prepickup.json) · [RGB depth estimates](arrival-depth.json)

All 72 branch replays lifted and arrived. The start joint readings matched the archived starts exactly. The largest RGB-derived tab-start localization difference was 1.30 mm. [Execution and review inputs](../prepickup/freeze.json)

The primary policy maximizes forecast P(lift) × P(arrival) × P(seat). The IO free/far margin gate uses the pooled median across those two cells. Greedy seat-only and rankings based on recorded arrival observations are diagnostics. Observed-arrival choices require an arrival observation for every command in the scene. The Brier rows show readable branch counts in the detailed table. Fixed-command Brier uses a deterministic 1 for the chosen command and 0 for the others.

| Policy | Seed | Weighted seats | Seat-only seats | Weighted Brier | Seat Brier | OI close margin | IO free/far margin |
| --- | --- | --- | --- | --- | --- | --- | --- |
| rvq | 0 | 24/24 | 24/24 | 0.168 | 0.173 | 0.004 | 0.840 |
| rvq | 1 | 24/24 | 24/24 | 0.074 | 0.068 | 0.866 | 0.849 |
| rvq | 2 | 24/24 | 24/24 | 0.116 | 0.122 | 0.012 | 0.874 |
| vq-expanded | 0 | 20/24 | 20/24 | 0.188 | 0.176 | 0.000 | 0.841 |
| vq-expanded | 1 | 24/24 | 24/24 | 0.187 | 0.176 | 0.005 | 0.777 |
| vq-expanded | 2 | 24/24 | 24/24 | 0.165 | 0.155 | 0.000 | 0.862 |
| prev-vq | 0 | 12/24 | 12/24 | 0.290 | 0.329 | 0.000 | 0.000 |
| prev-vq | 1 | 12/24 | 16/24 | 0.200 | 0.230 | 0.000 | 0.000 |
| prev-vq | 2 | 20/24 | 20/24 | 0.121 | 0.128 | 0.000 | 0.737 |
| original | 0 | 10/24 | 10/24 | 0.282 | 0.344 | 0.000 | 0.000 |
| original | 1 | 10/24 | 17/24 | 0.279 | 0.333 | 0.000 | 0.000 |
| original | 2 | 10/24 | 10/24 | 0.264 | 0.316 | 0.000 | 0.000 |
| Fixed -12 mm | — | 10/24 | — | 0.458 | — | 0.000 | 0.000 |
| Fixed +12 mm | — | 15/24 | — | 0.319 | — | 1.000 | 1.000 |
| Fixed +32 mm | — | 4/24 | — | 0.625 | — | 0.000 | 0.000 |

| Seed | ≥20 seats | Above fixed +12 | Above prev-vq | All 6 ≥3/4 | OI close ≥.25 | IO free/far ≥.25 | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Pass | Pass | Pass | Pass | Fail | Pass | Fail |
| 1 | Pass | Pass | Pass | Pass | Pass | Pass | Pass |
| 2 | Pass | Pass | Pass | Pass | Fail | Pass | Fail |

| Seed | RVQ comparator | Gains | Losses | Ties | Unresolved |
| --- | --- | --- | --- | --- | --- |
| 0 | prev-vq | 12 | 0 | 12 | 0 |
| 0 | vq-expanded | 4 | 0 | 20 | 0 |
| 0 | fixed_plus_12 | 9 | 0 | 15 | 0 |
| 1 | prev-vq | 12 | 0 | 12 | 0 |
| 1 | vq-expanded | 0 | 0 | 24 | 0 |
| 1 | fixed_plus_12 | 9 | 0 | 15 | 0 |
| 2 | prev-vq | 4 | 0 | 20 | 0 |
| 2 | vq-expanded | 0 | 0 | 24 | 0 |
| 2 | fixed_plus_12 | 9 | 0 | 15 | 0 |

### Six-cell breakdown

Each cell shows seats out of four and the median selected-branch score minus the highest-scored missed branch. A dash marks an undefined margin. If the selected branch missed, it is eligible as the highest-scored miss.

| Policy | Seed | Inputs | Score | OI/free | OI/far | OI/close | IO/free | IO/far | IO/close | All seats | Branch Brier (n) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rvq | 0 | forecast | weighted | 4/4 (0.876) | 4/4 (0.876) | 4/4 (0.004) | 4/4 (0.846) | 4/4 (0.836) | 4/4 (0.012) | 24/24 | 0.168 (72) |
| rvq | 0 | forecast | seat | 4/4 (0.984) | 4/4 (0.984) | 4/4 (0.004) | 4/4 (0.950) | 4/4 (0.939) | 4/4 (0.013) | 24/24 | 0.173 (72) |
| rvq | 0 | observed_arrival | weighted | 4/4 (0.879) | 4/4 (0.879) | 4/4 (0.007) | 4/4 (0.854) | 4/4 (0.847) | 4/4 (0.021) | 24/24 | 0.166 (72) |
| rvq | 0 | observed_arrival | seat | 4/4 (0.987) | 4/4 (0.987) | 4/4 (0.008) | 4/4 (0.960) | 4/4 (0.951) | 4/4 (0.024) | 24/24 | 0.172 (72) |
| rvq | 1 | forecast | weighted | 4/4 (0.872) | 4/4 (0.872) | 4/4 (0.866) | 4/4 (0.854) | 4/4 (0.847) | 4/4 (0.857) | 24/24 | 0.074 (72) |
| rvq | 1 | forecast | seat | 4/4 (0.988) | 4/4 (0.988) | 4/4 (0.983) | 4/4 (0.969) | 4/4 (0.961) | 4/4 (0.974) | 24/24 | 0.068 (72) |
| rvq | 1 | observed_arrival | weighted | 4/4 (0.872) | 4/4 (0.872) | 4/4 (0.868) | 4/4 (0.854) | 4/4 (0.848) | 4/4 (0.854) | 24/24 | 0.074 (72) |
| rvq | 1 | observed_arrival | seat | 4/4 (0.989) | 4/4 (0.989) | 4/4 (0.985) | 4/4 (0.970) | 4/4 (0.963) | 4/4 (0.971) | 24/24 | 0.068 (72) |
| rvq | 2 | forecast | weighted | 4/4 (0.878) | 4/4 (0.878) | 4/4 (0.012) | 4/4 (0.875) | 4/4 (0.873) | 4/4 (0.839) | 24/24 | 0.116 (72) |
| rvq | 2 | forecast | seat | 4/4 (0.988) | 4/4 (0.988) | 4/4 (0.012) | 4/4 (0.985) | 4/4 (0.984) | 4/4 (0.946) | 24/24 | 0.122 (72) |
| rvq | 2 | observed_arrival | weighted | 4/4 (0.878) | 4/4 (0.878) | 4/4 (0.007) | 4/4 (0.874) | 4/4 (0.873) | 4/4 (0.749) | 24/24 | 0.119 (72) |
| rvq | 2 | observed_arrival | seat | 4/4 (0.989) | 4/4 (0.989) | 4/4 (0.006) | 4/4 (0.985) | 4/4 (0.984) | 4/4 (0.846) | 24/24 | 0.124 (72) |
| vq-expanded | 0 | forecast | weighted | 4/4 (0.288) | 4/4 (0.292) | 0/4 (0.000) | 4/4 (0.848) | 4/4 (0.833) | 4/4 (0.280) | 20/24 | 0.188 (72) |
| vq-expanded | 0 | forecast | seat | 4/4 (0.324) | 4/4 (0.328) | 0/4 (0.000) | 4/4 (0.953) | 4/4 (0.936) | 4/4 (0.314) | 20/24 | 0.176 (72) |
| vq-expanded | 0 | observed_arrival | weighted | 4/4 (0.298) | 4/4 (0.301) | 4/4 (0.037) | 4/4 (0.850) | 4/4 (0.845) | 4/4 (0.828) | 24/24 | 0.155 (72) |
| vq-expanded | 0 | observed_arrival | seat | 4/4 (0.335) | 4/4 (0.338) | 4/4 (0.041) | 4/4 (0.955) | 4/4 (0.949) | 4/4 (0.930) | 24/24 | 0.144 (72) |
| vq-expanded | 1 | forecast | weighted | 4/4 (0.171) | 4/4 (0.170) | 4/4 (0.005) | 4/4 (0.778) | 4/4 (0.776) | 4/4 (0.838) | 24/24 | 0.187 (72) |
| vq-expanded | 1 | forecast | seat | 4/4 (0.194) | 4/4 (0.193) | 4/4 (0.006) | 4/4 (0.883) | 4/4 (0.881) | 4/4 (0.952) | 24/24 | 0.176 (72) |
| vq-expanded | 1 | observed_arrival | weighted | 4/4 (0.180) | 4/4 (0.180) | 4/4 (0.008) | 4/4 (0.777) | 4/4 (0.791) | 4/4 (0.838) | 24/24 | 0.184 (72) |
| vq-expanded | 1 | observed_arrival | seat | 4/4 (0.204) | 4/4 (0.204) | 4/4 (0.010) | 4/4 (0.881) | 4/4 (0.898) | 4/4 (0.953) | 24/24 | 0.174 (72) |
| vq-expanded | 2 | forecast | weighted | 4/4 (0.265) | 4/4 (0.263) | 4/4 (0.000) | 4/4 (0.865) | 4/4 (0.859) | 4/4 (0.871) | 24/24 | 0.165 (72) |
| vq-expanded | 2 | forecast | seat | 4/4 (0.298) | 4/4 (0.296) | 4/4 (0.001) | 4/4 (0.974) | 4/4 (0.967) | 4/4 (0.983) | 24/24 | 0.155 (72) |
| vq-expanded | 2 | observed_arrival | weighted | 4/4 (0.275) | 4/4 (0.272) | 0/4 (0.000) | 4/4 (0.871) | 4/4 (0.871) | 4/4 (0.873) | 20/24 | 0.163 (72) |
| vq-expanded | 2 | observed_arrival | seat | 4/4 (0.310) | 4/4 (0.307) | 0/4 (0.000) | 4/4 (0.982) | 4/4 (0.981) | 4/4 (0.984) | 20/24 | 0.153 (72) |
| prev-vq | 0 | forecast | weighted | 4/4 (0.879) | 4/4 (0.879) | 0/4 (0.000) | 0/4 (0.000) | 0/4 (0.000) | 4/4 (0.043) | 12/24 | 0.290 (72) |
| prev-vq | 0 | forecast | seat | 4/4 (0.987) | 4/4 (0.987) | 0/4 (0.000) | 0/4 (0.000) | 0/4 (0.000) | 4/4 (0.048) | 12/24 | 0.329 (72) |
| prev-vq | 0 | observed_arrival | weighted | 4/4 (0.878) | 4/4 (0.879) | 4/4 (0.001) | 0/4 (0.000) | 0/4 (0.000) | 4/4 (0.343) | 16/24 | 0.229 (72) |
| prev-vq | 0 | observed_arrival | seat | 4/4 (0.986) | 4/4 (0.987) | 4/4 (0.001) | 0/4 (0.000) | 0/4 (0.000) | 4/4 (0.385) | 16/24 | 0.257 (72) |
| prev-vq | 1 | forecast | weighted | 4/4 (0.866) | 4/4 (0.866) | 0/4 (0.000) | 0/4 (0.000) | 0/4 (0.000) | 4/4 (0.845) | 12/24 | 0.200 (72) |
| prev-vq | 1 | forecast | seat | 4/4 (0.982) | 4/4 (0.982) | 4/4 (0.001) | 0/4 (0.000) | 0/4 (0.000) | 4/4 (0.961) | 16/24 | 0.230 (72) |
| prev-vq | 1 | observed_arrival | weighted | 4/4 (0.866) | 4/4 (0.866) | 4/4 (0.002) | 0/4 (0.000) | 0/4 (0.000) | 4/4 (0.849) | 16/24 | 0.200 (72) |
| prev-vq | 1 | observed_arrival | seat | 4/4 (0.982) | 4/4 (0.981) | 4/4 (0.003) | 0/4 (0.000) | 0/4 (0.000) | 4/4 (0.965) | 16/24 | 0.230 (72) |
| prev-vq | 2 | forecast | weighted | 4/4 (0.882) | 4/4 (0.882) | 0/4 (0.000) | 4/4 (0.723) | 4/4 (0.750) | 4/4 (0.845) | 20/24 | 0.121 (72) |
| prev-vq | 2 | forecast | seat | 4/4 (0.993) | 4/4 (0.993) | 0/4 (0.000) | 4/4 (0.815) | 4/4 (0.844) | 4/4 (0.953) | 20/24 | 0.128 (72) |
| prev-vq | 2 | observed_arrival | weighted | 4/4 (0.882) | 4/4 (0.882) | 0/4 (0.000) | 4/4 (0.638) | 4/4 (0.659) | 4/4 (0.851) | 20/24 | 0.129 (72) |
| prev-vq | 2 | observed_arrival | seat | 4/4 (0.993) | 4/4 (0.992) | 3/4 (0.000) | 4/4 (0.719) | 4/4 (0.742) | 4/4 (0.960) | 23/24 | 0.138 (72) |
| original | 0 | forecast | weighted | 4/4 (0.132) | 4/4 (0.175) | 0/4 (0.000) | 2/4 (0.342) | 0/4 (0.000) | 0/4 (0.000) | 10/24 | 0.282 (72) |
| original | 0 | forecast | seat | 4/4 (0.148) | 4/4 (0.197) | 0/4 (0.000) | 2/4 (0.384) | 0/4 (0.000) | 0/4 (0.000) | 10/24 | 0.344 (72) |
| original | 0 | observed_arrival | weighted | 4/4 (0.105) | 4/4 (0.122) | 4/4 (0.000) | 2/4 (0.325) | 0/4 (0.000) | 3/4 (0.000) | 17/24 | 0.287 (72) |
| original | 0 | observed_arrival | seat | 4/4 (0.118) | 4/4 (0.137) | 4/4 (0.000) | 2/4 (0.365) | 0/4 (0.000) | 3/4 (0.000) | 17/24 | 0.352 (72) |
| original | 1 | forecast | weighted | 4/4 (0.327) | 4/4 (0.328) | 0/4 (0.000) | 2/4 (0.222) | 0/4 (0.000) | 0/4 (0.000) | 10/24 | 0.279 (72) |
| original | 1 | forecast | seat | 4/4 (0.370) | 4/4 (0.370) | 4/4 (0.001) | 2/4 (0.251) | 0/4 (0.000) | 3/4 (0.001) | 17/24 | 0.333 (72) |
| original | 1 | observed_arrival | weighted | 4/4 (0.318) | 4/4 (0.319) | 4/4 (0.001) | 2/4 (0.226) | 0/4 (0.000) | 3/4 (0.001) | 17/24 | 0.276 (72) |
| original | 1 | observed_arrival | seat | 4/4 (0.360) | 4/4 (0.361) | 4/4 (0.002) | 2/4 (0.255) | 0/4 (0.000) | 3/4 (0.002) | 17/24 | 0.330 (72) |
| original | 2 | forecast | weighted | 4/4 (0.338) | 4/4 (0.458) | 0/4 (0.000) | 2/4 (0.433) | 0/4 (0.000) | 0/4 (0.000) | 10/24 | 0.264 (72) |
| original | 2 | forecast | seat | 4/4 (0.380) | 4/4 (0.515) | 0/4 (0.000) | 2/4 (0.488) | 0/4 (0.000) | 0/4 (0.000) | 10/24 | 0.316 (72) |
| original | 2 | observed_arrival | weighted | 4/4 (0.269) | 4/4 (0.252) | 0/4 (0.000) | 2/4 (0.435) | 0/4 (0.000) | 0/4 (0.000) | 10/24 | 0.270 (72) |
| original | 2 | observed_arrival | seat | 4/4 (0.303) | 4/4 (0.284) | 1/4 (0.000) | 2/4 (0.490) | 0/4 (0.000) | 1/4 (0.000) | 12/24 | 0.326 (72) |
| Fixed -12 mm | — | fixed | fixed | 4/4 (1.000) | 4/4 (1.000) | 0/4 (0.000) | 2/4 (0.500) | 0/4 (0.000) | 0/4 (0.000) | 10/24 | 0.458 (72) |
| Fixed +12 mm | — | fixed | fixed | 0/4 (0.000) | 0/4 (0.000) | 4/4 (1.000) | 4/4 (1.000) | 4/4 (1.000) | 3/4 (1.000) | 15/24 | 0.319 (72) |
| Fixed +32 mm | — | fixed | fixed | 0/4 (0.000) | 0/4 (0.000) | 0/4 (0.000) | 0/4 (0.000) | 0/4 (0.000) | 4/4 (1.000) | 4/24 | 0.625 (72) |

### Close-stop +32 mm diagnostic

The RGB-derived holding-offset estimate and tab top row are measured after arrival. Depth is a two-edge RGB projection estimate relative to the tool tip. Crop position can vary with depth inside the fingers and longitudinal offset. All three fields are diagnostics.

| Setting | Reset | Seed | Result | Hold (mm) | Top (px) | Depth (mm) | RVQ forecast seat | VQ-expanded forecast seat | Prev-VQ forecast seat | Original forecast seat | RVQ forecast weighted | RVQ observed seat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| IO | 1 | 0 | seated | 9.810 | 366 | -11.65 | 0.019 | 0.333 | 0.064 | 0.983 | 0.017 | 0.031 |
| IO | 1 | 1 | seated | 9.810 | 366 | -11.65 | 0.978 | 0.967 | 0.969 | 0.679 | 0.860 | 0.973 |
| IO | 1 | 2 | seated | 9.810 | 366 | -11.65 | 0.949 | 0.988 | 0.959 | 0.978 | 0.841 | 0.927 |
| IO | 2 | 0 | seated | 10.076 | 365 | -11.50 | 0.019 | 0.320 | 0.062 | 0.983 | 0.017 | 0.034 |
| IO | 2 | 1 | seated | 10.076 | 365 | -11.50 | 0.978 | 0.967 | 0.970 | 0.679 | 0.860 | 0.974 |
| IO | 2 | 2 | seated | 10.076 | 365 | -11.50 | 0.952 | 0.988 | 0.959 | 0.978 | 0.844 | 0.965 |
| IO | 3 | 0 | seated | 10.378 | 366 | -11.95 | 0.019 | 0.330 | 0.062 | 0.983 | 0.017 | 0.030 |
| IO | 3 | 1 | seated | 10.378 | 366 | -11.95 | 0.978 | 0.969 | 0.970 | 0.679 | 0.860 | 0.974 |
| IO | 3 | 2 | seated | 10.378 | 366 | -11.95 | 0.945 | 0.987 | 0.957 | 0.978 | 0.838 | 0.767 |
| IO | 4 | 0 | seated | 10.379 | 366 | -11.95 | 0.019 | 0.351 | 0.065 | 0.983 | 0.017 | 0.027 |
| IO | 4 | 1 | seated | 10.379 | 366 | -11.95 | 0.978 | 0.968 | 0.970 | 0.681 | 0.860 | 0.976 |
| IO | 4 | 2 | seated | 10.379 | 366 | -11.95 | 0.947 | 0.988 | 0.958 | 0.978 | 0.839 | 0.728 |
| OI | 1 | 0 | missed | 10.377 | 366 | -11.95 | 0.975 | 0.065 | 0.952 | 0.984 | 0.868 | 0.983 |
| OI | 1 | 1 | missed | 10.377 | 366 | -11.95 | 0.004 | 0.013 | 0.003 | 0.676 | 0.003 | 0.003 |
| OI | 1 | 2 | missed | 10.377 | 366 | -11.95 | 0.976 | 0.013 | 0.190 | 0.977 | 0.865 | 0.988 |
| OI | 2 | 0 | missed | 9.773 | 364 | -11.05 | 0.972 | 0.057 | 0.947 | 0.984 | 0.866 | 0.952 |
| OI | 2 | 1 | missed | 9.773 | 364 | -11.05 | 0.003 | 0.012 | 0.003 | 0.678 | 0.003 | 0.002 |
| OI | 2 | 2 | missed | 9.773 | 364 | -11.05 | 0.971 | 0.013 | 0.136 | 0.977 | 0.860 | 0.968 |
| OI | 3 | 0 | missed | 10.662 | 366 | -12.10 | 0.972 | 0.058 | 0.946 | 0.984 | 0.866 | 0.984 |
| OI | 3 | 1 | missed | 10.662 | 366 | -12.10 | 0.003 | 0.012 | 0.003 | 0.676 | 0.003 | 0.003 |
| OI | 3 | 2 | missed | 10.662 | 366 | -12.10 | 0.971 | 0.013 | 0.146 | 0.977 | 0.861 | 0.984 |
| OI | 4 | 0 | missed | 9.812 | 366 | -11.65 | 0.974 | 0.064 | 0.951 | 0.984 | 0.867 | 0.982 |
| OI | 4 | 1 | missed | 9.812 | 366 | -11.65 | 0.004 | 0.013 | 0.003 | 0.677 | 0.003 | 0.003 |
| OI | 4 | 2 | missed | 9.812 | 366 | -11.65 | 0.977 | 0.014 | 0.211 | 0.977 | 0.866 | 0.983 |

[Per-scene scores and choices](prepickup.json) · [Choice seal](../prepickup/decisions.sha256.json) · [Blind review receipt](../prepickup/scoring/review-receipt.json)

## Sensor boundary and scope

The scoring models received RGB crops, encoder features and public commands. Terminal RGB was reserved for blind review and seating supervision. Ground-truth guide and stop settings and derived hold diagnostics were used for acquisition, pairing or analysis. Forecast choices were sealed before execution. The lower-level grasp and place execution used the existing sensor-driven skills. Learning those skills is separate follow-up work.

## Verification

18 passed in 1.85s

[Test log](pytest.log) · [v2 checksums](verification.json)
