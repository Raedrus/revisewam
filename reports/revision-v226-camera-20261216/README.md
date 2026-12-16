# ReviseWAM 2.2.6 · Camera response and decision sensitivity

16 December 2026 · [Inspect the actual inputs](../revision-v226-release-20261216/inspect.html) · [Release learning](../revision-v226-release-20261216/README.md) · [Implementation](../../training/revision_v226_camera/) · [Plan](../../REVISEWAM_2_2_6_IMPLEMENTATION_PLAN.md)

**The inherited placement scorer was highly sensitive to which station image it received and barely responded to changes in the measured grip.** On historical training records, swapping one station capture for another from the same nominal rack layout changed 472 of 1,176 binary release forecasts. Switching the hand alone changed zero. This finding narrows the interpretation of the old system's failures. It does not identify the cause of a particular placement miss or choose a repair.

## I-03 · Fresh stationary camera experiment

The [registration](../../plans/revision-v226-camera.json) and [allocation](v226-camera-allocation.json) cover six fresh reset positions in the expanded translation and yaw range, each with free and flat2 preparations without a pickup stop and both original racks. The host started four renderer sessions in IO, OI, OI, IO order. Each block of three positions saw both layouts in reversed order. Session effects can still contribute to an IO/OI difference. The host set up each scene at rest and captured three separate renderings without advancing physics, with two extra renders between captures. No learned task invocation, task command or physical evaluation occurred.

All 24 resets and 72 exposures are present. All 72 workspace images and 72 wrist images are distinct. Measured joints matched the final reset sample exactly. The allocation follows the 26 previous signed cohorts. The established RGB localization check resolved 230 similar-image flags. The [new ledger head](lineage.json) retires all six parents. The updated upper bound is **484** additional reset positions under the same spacing rules. This is a geometric ceiling. Independent sampling and sufficient M4 power remain open. Future registries must append this camera book and its rows after the old 26-book history.

The [source lock](v226-camera-sources.json) precedes the [predictor lock](predictor-lock.json) and all [predictions](predictions.json). The worker received a fixed-size workspace and wrist RGB packet, five encoder samples, the rest command and zero exposure age. It used the public camera calibration and frozen models. Setup identifiers, layout, preparation and simulator state stayed outside the wire. The unmodified simulator performed its normal setup integrity checks. No grade, contact, assessor output or hidden state supplied a decision or fitting target. The Python audit hook and typed process interface restrict I/O. They do not constitute a hostile-code sandbox.

### Results

All six arms preferred **−12 mm at 13 mm height on 72 of 72 captures**, including both preparations. Taking the mean of three forecasts never changed a choice. The six new positions are the units of replication. These are stationary forecasts with constant inherited transport probability 0.9 and a two-factor opening and withdrawal endpoint. There was no execution or seating test.

The [analysis](measurements.json) fixes the pickup law and changes only the station response in each order. For a pair of seven-action score vectors, subtract the mean action difference and compute the root mean square. Average the two directions before averaging comparisons. There are 72 recapture pairs and 36 matched pairs per changed condition. Comparisons share parents and photographs.

| Quantity | Recapture | Rack change | Preparation change |
|---|---:|---:|---:|
| Rectified station RGB, RMS in 8-bit units | 0.621 | 10.758 | 1.027 |
| Inherited relative score response | 0.0000781 | 0.0001607 | 0.0000846 |
| I-01 with first address retained | 0.0021511 | 0.0038095 | 0.0039962 |
| I-02 with first address retained | 0.0000781 | 0.0001607 | 0.0000846 |

The mean rack response exceeded recapture variation on all six parents for each arm. The initial I-02 migration reproduced the inherited logits exactly on these captures. Keeping the initial key did little to change subsequent behavior. I-01 also moved with preparation changes as much as with rack changes. The inherited median winning margin was only 0.000000594. Of 864 member-by-hold scores, 863 lay below 0.01 or above 0.99. No evidence here shows that the rack-dependent difference has the correct direction. The earlier [18 of 96](../revision-v226-20261216/README.md) fixture-only switches used different historical captures and simulated fixture geometry. The two studies answer different questions.

### Can the forecast alone reverse a choice?

The [exploratory audit](../../plans/revision-v226-factor-audit.json) followed inspection of I-03. For fixed survival and payoffs, [the bounds](../../training/revision_v226_camera/reach.py) allow each supported hold weight p to be multiplied by a factor z between 1 and ρ, then normalized. At a maximizing value t, increasing z helps exactly when the corresponding payoff exceeds t. Sorting the payoffs and evaluating all prefix cuts gives the exact optimum of this relaxation. A zero prior stays zero. Distinct action and member perturbations are independent here, so a shared trained neural network may attain substantially less. Response-only bounds instead enforce a single payoff per member and hold across all actions.

| Relative odds cap | Exposures allowing a different winner out of 72 | Median upper bound on improvement in the best score |
|---|---:|---:|
| 1 | 0 | 0 |
| 2 | 17 | 0.00000000327 |
| 4 | 30 | 0.00000000491 |
| 16 | 52 | 0.00000000647 |
| 256 | 72 | 0.00000001543 |
| Any mixture on current support | 72 | 0.000000516 |

Even under unrestricted redistribution, the highest integrated score over all 72 observations and actions was bounded by **0.005334** for the inherited arm. A changed winner can coexist with a tiny score increase. This bounds the model's output on its current four representatives. No bound on physical success follows. The [full results](reach.json) cover every arm.

## I-04 · What did the old scorer use?

The [worker](../../training/revision_v226_camera/cross_worker.py) evaluated all 56 measured hands from the historical Candidate B training role plus the four original representatives, against 56 archived and 72 new station exposures. It ran three frozen members of each of the combined, hand-only and fixture-only heads. The host [locked the predictions](cross-predictions.json) before grouping by layout or scoring sensor events. The 3,072 comparable four-code probabilities matched their original single-image calls within 0.00000018.

Each archived hand had 21 alternative same-layout station images from the other three reset groups. The reverse intervention held the station fixed and substituted the hand. The [measured effects](dependence.json) use the ensemble mean of each member's joint probability. Binary changes use 0.5 as a descriptive cut. The numbers below count dependent predictions. No fabricated outcome was assigned to a swapped pair.

| Head | Mean absolute change with a different station exposure | With a different hand | Binary changes, station / hand |
|---|---:|---:|---:|
| Combined | 0.39814 | 0.00124 | 472 / 0 |
| Station alone | 0.39914 | 0 | 472 / 0 |
| Hand alone | 0 | 0.39921 | 0 / 472 |

The station term accounted for 99.9976% of the combined model's within-layout variance in a balanced hand-by-image grid. The combined scorer put all 4,032 ensemble probabilities below 0.01 when the 56 measured hands were crossed with the 72 new station captures. Historical Candidate B included a center stop. The original racks used for I-03 lack that stop. These crossings isolate sensitivity to the observed station branch, leaving geometry, lighting, rendering and session effects intertwined. They do not establish leakage of a hidden variable, camera failure or a real release rate.

**Decision.** Keep the original controller unchanged. Score and fixture dependence warrant independent tests alongside forecast and other repairs. The audit has no authority to preselect a repair. The [next experiment](../revision-v226-release-20261216/README.md) compares simpler response models using only the historical training role. Both one-shot reviewer challenges, the D panels and Phase E remain untouched.
