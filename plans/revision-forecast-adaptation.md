# Phase 3B · Can pickup practice repair the grip forecast?

**ReviseWAM · 13 December 2026 · Proposed development protocol · Design only**

[Master §2.4](../REVISEWAM_ARCHITECTURE_MASTER.md#s2-4) · [Engineering contract](../REVISEWAM_ARCHITECTURE_MASTER.md#s14-1) · [Phase 3A](../reports/revision-panel-20261213/README.md) · [Reserved roles](../reports/revision-panel-20261213/roles-audit.json)

**Primary question.** Can a robot use its own arrival wrist images and finger readings from rack-free practice to improve first-choice seating on unseen resets of the same rack with both familiar guide layouts, while preserving the decisions it already gets right?

**Competing explanation.** The robot might only need to retrieve a previously experienced hold. Give retrieval the same practice data, image encoder, commands, reader and scorer as the primary adapter. A tie leaves the cheaper account sufficient for this panel. A second retrieval control must be able to reuse an old forecast without knowing the free/close label.

**Scope.** The human has nominated forecast repair. Phase 3B tests whether that repair works. Phase 3C must test whether the robot can choose the intervention, including choosing no change. No new grip coordinate, controller update or autonomous discovery claim is part of 3B.

## 1. Evidence and decision status

| Frozen evidence | Implication for this design |
|---|---|
| In 3A v3 seated 67/108, the best single constant seated 50/108 and some command seated on 92/108 menus. | The incumbent is the primary comparator. A gain over a constant alone is insufficient. |
| Observed-grip substitution seated 84/108. All 18 gains and one loss came from the two 16 mm regimes. | Test both guide layouts and report gains and regressions separately. The 84 is a diagnostic reference, neither a deployable score nor a mathematical upper bound. |
| IO 16 mm had one qualifying correction in six draws against two required. OI 16 mm had two corrections in the other direction. No strict paired reversal qualified. | **The Phase 3A core check remains failed.** Never pool the two directions to repair that result. |
| The later read-only check found that swapping in stored free-pickup forecasts also reproduced both desired choices on the 3A 16 mm cases. | Treat this as an exploratory shortcut hypothesis. Reproduce it only in a separate diagnostic. A privileged matched donor or a rule keyed by the setup is inadmissible. |
| On IO 16 mm, +32 stalled in all 18 attempts. +12 released in all 18, with 10 seats and eight misses. | A correct ranking cannot guarantee a seat. Report execution and coverage failures separately. No pose or contact target follows from this evidence. |

**Decision now.** This is a separate prospective design for panel-wide utility, with additional mechanism checks. It is not a completed registration or a waiver of the earlier gate. Before collection, issue a new run ID and immutable manifest stating the failed 3A criterion, why this broader question is being tested, the exact choices below and the frozen sources. No further 3A sampling or use of its traces for fitting, retrieval, calibration or model selection. The existing confirmation set stays sealed.

## 2. Data roles and physical budget

Use the exact existing role ledger at [roles.json](../outputs/revision-panel-20261213-v1/roles.json), SHA-256 `7bd57639eef281a9622f5c91fd9c43a3394976d6092601aa6466d637f810b0ba`. Verify it before use. Only a setup custodian may materialize the reserved jitters. Split by entire draw before any views, repeats, derived examples or crosses. Publish each role's digest and counts. A learner gets opaque packet handles, never the role ledger.

| Role | Eligible evidence | Budget | Permitted use |
|---|---|---:|---|
| Historical Pool A | Only the 72 right-station TRAIN pickups from the pinned 144, 24 per command | 0 new motions | Replay and retrieval. Exclude the 36 development pickups, left-station data and all seating labels. |
| Phase 3A | Six completed qualification draws, 36 starts, 324 trials | 0 | Historical rationale and independent audit only. No feature statistics, donors, fitted weights or thresholds computed from these records. |
| Adaptation | Six reserved draws, seed 478802, one supported rack-free preparation each | 6 starts, 54 GRASP + CARRY attempts, 0 PLACE | Frozen-reader targets and sensor-only donor bank. Three commands × three resets per draw. |
| Evaluation | Eight reserved draws, seed 478803, all six regimes per draw | 48 starts, 144 menus, 432 full branches | Locked pre-pickup decisions and one final analysis. Evaluation hands are unavailable until all choices are sealed. |
| Prior confirmation and all other archives | None | 0 | Remain closed to this study. |

**Total planned cost** is 486 new physical simulation attempts across two roles, including 432 placement branches. Every seed and method shares the same attempts. One initial camera pair per start is reused for localization across the nine resets. A repeat supplies a noisy target, not an independent layout. Do not append qualification records to either split.

**Adaptation environment.** Use the existing [rack-free geometry](../training/revision_isolation/collect.py), green stop at 16 mm, two level pads with exposed height 2 mm, the same tab, reset, camera calibration, light-close slide, clamp, lift correction and public right hover goal. Only this pickup preparation is practiced. The experimenter constructs it. No layout choice is inferred autonomously here. Keep both destination guide arrangements absent. This tests transfer from rack-free practice and makes a broad visual shortcut possible. IO 4 mm uses the same pads in evaluation and is a specific check on that shortcut.

**Implementation trap.** The [2C motor wrapper](../training/revision_isolation/motor.py) binds +12. The new wrapper must take the scheduled public command explicitly, call the same verified breakaway function and pass all three motion replays. Never change the 2C source or silently use +12 for the other commands. Capture arrival immediately after CARRY and end the episode. Do not invoke PLACE, load a seating checker, generate a reward or record simulated tab state on this path. Use the predeclared right destination as a public task command. There is no rack to localize in practice.

**Evaluation environment.** Use the [3A setup](../training/revision_panel/setup.py) unchanged with its right IO/OI guide geometry, stop and pad handling. Keep all six conditions equally weighted. Test IO free, OI free, IO 0.8 mm close, IO 16 mm level, OI 16 mm level and IO 4 mm level. The original sensor-only localization and actual shared RGB policy apply. After the start, use live joint feedback and the lift wrist correction. No transfer of an adaptation frame into an evaluation branch.

For both roles use the stored draw order and exactly three offsets in millimetres, ordered −12, +12, +32 for scoring. For scheduling use independent Python Random streams 478811 and 478812. Start with the regime list above, shuffle once for evaluation and rotate by zero-based draw index modulo six. For each start shuffle a fresh ascending command list once and cyclically rotate by round 0, 1 and 2. Each command occupies each ordinal position once. Lock the complete schedules before the first practice attempt. No stopping on apparent utility, draw replacement or retries of started motions. Use at most two concurrent Isaac sessions, as in 3A.

## 3. The sensor boundary

~~~text
Practice and old TRAIN records only
    initial RGB + measured joints + command → frozen G₀ → predicted code
    arrival wrist RGB + four finger ticks → frozen R → detached observed code
    prediction error → fit a separate residual or store an eligible retrieval entry
    seal adapter, bank, preprocessing and fingerprints

Unseen evaluation start only
    two RGB views + joints → calibrated start packet → Base and frozen G₀
    pickup crops + command → locked residual or retrieval → candidate grip code
    initial rack crop → frozen V ──────────────────────────→ frozen Q
    original transport weights × sigmoid(logit) → first maximum → seal choices

After all choices are sealed
    execute the complete menu → verify sensors and skill traces
    observed-code substitution for diagnosis → seal → independently grade seats
~~~

| Boundary | Allowed | Reject |
|---|---|---|
| Setup and bookkeeping | Authored layout, reset, camera and motion settings, immutable memberships, order, digests | Passing any setup variable, ID, file name, phase flag or order into a model, donor distance or action rule |
| Start packet | Original workspace and wrist RGB, nine measured joints, tip by forward kinematics, normalized public offset, public destination convention | Simulator pose, ground-truth stop distance, guide identity, masks, privileged crop, future views, measured lift or terminal values |
| Adaptation targets and bank values | Prior eligible arrival wrist crop plus last four measured finger ticks through the seed-matched frozen R | Placement outcomes, hand-labelled preferences, pose fits, contact, force, depth, pitch, timing warnings, post-release images, human review |
| Evaluation policy | Sealed sensor transforms, current start, fixed bank or weights, Base, G₀, V and Q | Current or past evaluation hands in the bank, evaluation normalization, online updates, scoring files, adaptation/evaluation IDs or regime routing |
| Retrospective checks | Sealed predictions and actual arrival hands for matched analysis | Feeding a diagnostic winner into a policy or treating a diagnostic intervention as a deployment result |
| Grading and fault isolation | Settled physical state, independent checker and integrity receipts after the relevant cutoff | Using privileged checks to select examples, tune features, fit residuals, change rankings or drop inconvenient failures |

Use [production crops](../training/world_model/dataset.py) and the [start packet builder](../training/revision_sliding/sensors.py). The original workspace crop spans x 260–620 and y 260–620 at 1280 × 960. Start wrist fractions are (0.15, 0.30, 0.85, 0.90). Hand crop fractions are (0.30, 0.32, 0.70, 0.56). Resize to 3 × 128 × 128, RGB float32 in [0,1]. Each finger tick is joint 7, joint 8 and their sum in metres. Keep the four ticks in chronological order.

At evaluation derive the station from calibrated RGB and rebuild the nest crop. Ignore the runner's stored goal-based crop and tip. On the bare practice table and in Pool A use the public station command for the compatible goal, the same crop functions and joint kinematics. Never apply rack localization to a rack-free frame. G₀ also takes predicted base latents and the public goal. It has no explicit nest tensor. Do not claim visual independence solely from that interface. The residual and retrieval keys use only pickup-view features. V alone takes the dedicated nest crop.

## 4. Frozen model and learning target

Load the [pinned v3 panel](../training/revision_stage2/predict.py) using seeds 0, 1 and 2. Use only the incumbent in the primary comparison. Match each reader, base, adapter and head within seed. Keep models in evaluation mode with gradients disabled. Preserve the [original scoring path](../training/revision_panel/decision.py). For seed s and candidate u, write

$$
 c^0_{s,u}=G^0_s(x,u,\hat z_L,g),\quad
 y_{s,u}=\operatorname{stopgrad}(R_s(h_A)),\quad
 w_{s,u}=p_{L,s,u}p_{A,s,u}.
$$

Here x includes the approved start sensors and base inputs. The normalized action is u/32. The lift state is predicted. The code has four components. For every grip-producing arm m, use the same evaluator

$$
 S^m_{s,u}=w_{s,u}\,\sigma\!\left(Q_s(c^m_{s,u},V_s(n))\right).
$$

Do not replace w with measured transport, modify the scorer or apply sigmoid twice. Every arm gets the same nest crop n and predicted transport vector. Use the first maximum in canonical order for exact ties. No abstention, confidence threshold, ranking override or step-90 input.

**Eligible records.** The [historical membership](../outputs/breakaway-hold-repair-v3/models/pool-a-membership.json) must match its pinned groups digest. Intersect TRAIN with the public right command (0.34, 0.115, 0). Check 72 records, 24 per command, and hashes for whitelisted sensors. Use the right subset for all archive arms. Do not assume a complete three-action menu in Pool A. There are 24 right-side session groups, each containing three records for one command. Never use stop metadata to identify a free donor.

For each new draw b and command u, record three independent arrival readings on the same start packet. Use their componentwise **mean** as one target for squared loss. Apply the identical reduction to the bank. Thus there are six new keys per command and 18 new training rows per seed. Keep historical rows individually because each has its own start. Never pool seed-specific codes. Verify eligibility from measured joint traces, the unchanged encoder lift/arrival checks, sensor integrity and finite tensors only. If any scheduled practice observation fails these requirements, preserve all receipts, report the shortfall and stop before fitting or evaluation. No selective subsampling, replacement or privileged imputation.

## 5. The cheaper explanation comes first

Define a deterministic DINOv2 key for each candidate start. Use the pinned ViT-S/14 [feature extractor](../training/revision_encoders/features.py), with the [2C pooling convention](../training/revision_isolation/forecast.py). Each production crop is resized internally to 224 × 224. Use the 16 × 16 normalized patch grid, average-pool nonoverlapping 4 × 4 tiles, flatten to 6,144 values per view. Normalize each view to unit Euclidean norm, concatenate and divide by √2. No test-batch centering, PCA, fine-tuning or learned metric. Reject zero or nonfinite norms. The resulting 12,288-value key is shared by retrieval and the primary adapter. The normalization is a proposed 3B choice.

**Retrieval rule.** Partition donors by the public command and compatible public goal only. For each command, compute squared Euclidean distance between the query key and every eligible key, in float64. Choose the three nearest entries. Average the four-value donor codes with equal weights. If distances tie at the boundary, spread the remaining neighbor weight equally over the tied set. No label, donor path, hidden geometry, frame index, seed score or downstream rank breaks a tie. Use the query's transport and fixture, never the donor's. All queries are independent. The bank is read-only.

| Arm | Sources per command | Value returned | Question |
|---|---:|---|---|
| Retrieve-archive | 24 old keys | Mean of the three nearest stored R codes | Can old experience alone suffice? |
| Retrieve-matched | 24 old + 6 practice keys | Same rule on the combined bank | Can example reuse match the learned adapter with the same evidence? |
| Reuse-forecast | Same 30 keys | Three-neighbor mean of old forecast values assigned as below | Can an existing v3 grip pattern explain the gain? |

For **Reuse-forecast**, give each archive key its own stored G₀ code. For each practice key, find the nearest historical R code to that key's mean observed R code within the same seed, command and goal, using squared Euclidean distance. Assign the associated historical G₀ code, averaging exact ties. Freeze this association before evaluation. The test-time lookup uses the start key alone. This makes it possible to recover an existing free-like forecast without a free/close tag or access to the evaluation hand. Log the donor provenance outside the model. The previous matched free-code substitution used experiment identities and is never a policy arm.

An audit must reconstruct all neighbor choices from an anonymized sensor-only bank. Permuting storage order and replacing every audit identifier must preserve each score. Adding a forbidden donor must fail bank construction. Do not quietly default to a fixed command on a missing key.

## 6. The proposed repair

**The proposed primary candidate is a linear residual on frozen DINOv2 pickup keys with Pool A replay.** Train only the new readout. Use the same four-dimensional code space and the original forecast as the starting point. Do not edit the v3 checkpoint or its LayerNorm. This is a bounded, offline self-supervised update after a practice batch. It does not learn at evaluation time.

For each seed and command, define the residual target $e_i=y_i-c^0_i$. Append a constant 1 to the normalized two-view key, giving row $f_i$. Fit independent four-output weights $W_{s,u}$.

$$
 \hat c_{s,u}=c^0_{s,u}+f(x)W_{s,u},
 \qquad
 \min_W \sum_i a_i\lVert f_iW-e_i\rVert_2^2+0.1\lVert W\rVert_F^2 .
$$

Practice rows have weight 1 each. The 24 archive rows have weight 1/4 each. Both sources therefore have total weight 6 per command. Replay uses the same frozen reader targets as new practice. In the no-replay arm omit the old rows and keep the new weights and penalty identical. In the archive-only arm omit the new rows, retaining the old weights and penalty. This tests the incremental effect of adding a source at fixed per-record weight. Report the change in total weight and effective regularization. The constant is regularized. No output renormalization, post hoc shrinkage or score fitting. Record code norms and drift because a four-value residual can leave the historical code distribution.

Use a float64 Cholesky solve. For the no-vision constant control, use $f_i=[1]$ and the same source weights. Its per-command correction is $\sum_i a_i e_i/(\sum_i a_i + 0.1)$. Given $X=\operatorname{diag}(\sqrt a)F$ and $Y=\operatorname{diag}(\sqrt a)E$, solve

$$
 (XX^\top+0.1I)B=Y,\qquad W=X^\top B .
$$

A combined solve has 30 rows, the archive-only solve 24 and the no-replay solve six. Save the linear map for inference, compute its residual in float64, then cast the residual to the frozen code dtype before addition. Validate primal predictions against the dual form and fail on nonfinite values or a failed factorization. No penalty sweep, checkpoint selection, manual editing or fallback fit. The penalty uses the numerical value from [the earlier ridge study](../training/revision_forecast/fit.py), with the feature map and weighting fully defined here.

### Arms to lock together

| Arm | Update | Role |
|---|---|---|
| Frozen v3 | None | Primary reference and rollback endpoint |
| Fixed −12, +12, +32 | None | One constant per arm across the entire panel |
| Three retrieval arms from §5 | No gradient or fitted decision rule | Old-data, matched-data and existing-forecast explanations |
| Constant residual | Same replay objective with only the constant feature per command | Tests whether a command-specific bias suffices without scene information |
| CoordConv residual + replay | Same solver using G₀'s frozen 48-value pickup and 32-value wrist embeddings, each normalized as above | Tests reuse of the original visual path |
| DINOv2 residual on archive alone | 24 old rows per command | Tests whether a readout change alone accounts for the gain |
| DINOv2 residual without replay | Six new rows per command | Measures the contribution of old practice |
| **DINOv2 residual + replay** | Six new and 24 old rows per command | **Only primary learned candidate** |
| Observed-grip substitution | Evaluation hands through frozen R after decision lock | Retrospective diagnostic only |
| Any executed winner | Maximum terminal outcome over the menu | Scoring reference only |

There are twelve deployable comparisons including the three constants, plus two diagnostic references. Five residual variants × three seeds × three commands require 45 small solves. The primary stores 3 × 12,289 × 4 = 147,468 coefficients per seed. All deployable comparisons must issue their choices on the same 48 evaluation starts. Fixed commands issue a choice directly and have no artificial probability score.

The two visual feature families share a solver and supervision, with different feature dimensions. Report dimensions, trainable coefficients, effective degrees of freedom $\mathrm{tr}[K(K+0.1I)^{-1}]$ for $K=XX^\top$, memory and latency. Avoid an equal-capacity claim. A no-replay win does not authorize switching the primary arm. Any follow-up needs a new independent test.

**Important negative control.** Every adaptation draw has the same physical pickup preparation. A within-command shuffle among these six targets alone is weak because the targets may be nearly interchangeable. The constant residual, IO 4 mm restraint and paired free/close comparisons test broader shortcuts. Record visual nearest-neighbor distances and changes to the actual grip codes. Do not claim a learned physical law from an action switch.

### One query, end to end

For one future right-station start, compute three G₀ forecasts, three transport weights, one pickup key and one nest representation per applicable seed. For each command, Retrieve-matched searches its own 30 entries. The primary instead adds the corresponding learned four-value residual. Both arms then score with the same query nest and transport vector. They must finish and write their choices without knowing whether the start was IO, OI, free, close or supported. There is no query-side switch that decides when to activate the adapter. It runs on every start, including old tasks. Only the reporter joins physical condition names after issuance.

## 7. Lock sequence and implementation map

Use a new package such as `training/revision_adaptation/` and a new exclusive output root. Names below are proposed deliverables. No Phase 3B runner exists by virtue of this document. Never run the earlier issue commands against a completed root.

| State | Implementation task | Receipt required to proceed |
|---|---|---|
| 0 · Register | Verify the 3A source ledger, role digest, Pool A membership, camera, controller, DINOv2 and v3 hashes. Pin this plan, all arms, software versions, schedules and thresholds. | Protocol hash, role-only manifests, immutable input allowlists, dependency index, counts and test log |
| 1 · Practice | Adapt the [rack-free collector](../training/revision_isolation/collect.py) to all public offsets. Verify unaltered skill commands from joint and RGB histories. | 6 initial packets and 54 complete attempt receipts, no placement or terminal files |
| 2 · Build | Export minimal start and hand packets, create seed-matched targets, construct banks, fit the five residual variants once. | Ordered input digests, source weights, frozen-module hashes before/after, feature transforms, diagnostics, bank hashes and coefficients |
| 3 · Lock | Independently replay parent and all arms on permitted practice fixtures. Freeze the entire comparison before any evaluation capture. | One immutable lock for every arm and seed, no tuning after lock |
| 4 · Issue | Capture the 48 evaluation starts. Compute all three scores and choices per arm and seed from detached sensor packets. Recompute in reverse order. | Full-precision scores, features, donor or readout digests, tie log, issuance time and independent readback seal before any evaluation motion |
| 5 · Execute | Run the [panel collection path](../training/revision_panel/collect.py) in an evaluation-only wrapper. Enforce 432 attempts, all choices already sealed. | Every attempt and failure, fresh feedback, paired skill targets, immutable attempt lineage and independent audit records |
| 6 · Diagnose | Reproduce all original and revised decisions, then seal actual-hand substitutions for complete arrival menus. | Replay hashes, coverage and diagnostic seal before any grade access |
| 7 · Grade and close | Independently verify settled outcomes and reconstruct aggregate results. Retain original v3 as default. | Per-menu, per-draw, per-regime, per-seed tables, costs, exceptions, decision and checksum ledger |

Use the [registry](../training/revision_study/registry.py), [start construction](../training/revision_sliding/sensors.py), [v3 decision](../training/revision_attribution/decision.py), [reader replay](../training/revision_attribution/boundary.py), [terminal checker](../training/fixture_seat_evaluation/terminal.py) and [receipt primitives](../training/revision_study/receipts.py). The old 3A role checker and population checks intentionally bind qualification. Implement new role-specific checks rather than changing them. The old ranking replay assumes incumbent outputs. Extend it to verify every locked arm independently.

Keep the setup custodian, training export, ranking process, sensor replay and grading in separate roots or isolated process views. The fit job may read only the pinned frozen sources, 72 historical sensor records and 54 practice records. The ranker gets sealed artifacts and current start packets only. Preload tensors and guard file reads in forward calls. Metadata needed to route and verify records stays outside feature functions. No saving trial IDs as numeric embeddings, no implicit path-derived features, no subjectively chosen examples and no normalization across held-out starts.

**Fault policy.** Publish atomically with exclusive creation. Verify hashes and chronology on restart. Quarantine a partial write. Resume only clearly unstarted scheduled work. Never retry a started action, repair a ledger in place, impute an arrival or replace a failed draw. Retain valid transport failures as failures under the original checker. For a missing branch, terminal grade or pre-pickup score, show counts and worst/best paired bounds and withhold a pass. Do not treat an unknown outcome as zero. If any evaluation view or outcome influences fitting or model selection, retire that evaluation as development evidence. A new locked comparison requires fresh independent data.

## 8. What will count as progress?

**Primary endpoint.** For each seed, pair the primary adapter with frozen v3 on the same executed alternatives. In draw b, sum over six conditions and three repeats. Each selected command is fixed by the single sealed start for that condition.

$$
 d_{b,s}=\frac{1}{18}\sum_{j=1}^{6}\sum_{r=1}^{3}
 [Y_{bjr}(u^*_{\mathrm{adapter},bjs})-Y_{bjr}(u^*_{\mathrm{v3},bjs})],
 \qquad \Delta_s=\frac18\sum_{b=1}^{8}d_{b,s}.
$$

Report all eight block contrasts, seat totals out of 144, gains, losses, ties, failures with no winner, conditional misses on solvable menus and each command's counts. Report seeds separately and average within draw first if showing a mean. Do not count 432 motions or three seeds as independent layout draws. This is a descriptive eight-draw study. Do not extrapolate the Phase 3A gain as a power calculation or promise.

**Proposed engineering thresholds.** Lock these before any future execution. They are design choices, separate from the Phase 3A rules.

| Question | Required evidence |
|---|---|
| Does the repair help in deployment conditions? | In every seed, at least 8 additional seats out of 144 over v3, positive paired totals on at least 5/8 draws, and strictly more seats than each global fixed action. Eight seats means one additional seat per draw on average. |
| Does it preserve old behavior? | In every seed retain every originally seated IO-free and OI-free choice, lose no net seats on IO close, and no net seats on IO 4 mm. Publish all individual regressions, including offsetting ones. |
| Does it repair both targeted decisions? | In each 16 mm layout and each seed, positive net gain over v3, and at least two distinct draws with a beneficial switch in the expected direction. IO requires +32 to +12 and OI requires +12 to −12. A beneficial draw means more of its three actual seats, not merely a code or rank change. |
| Is the mechanism supported? | For each seed on each 16 mm layout, lower pre-pickup arrival-code MSE than v3 on the common valid arrivals over all commands, and a lower mean absolute error in the weighted score difference for the targeted command pair relative to observed-grip replay. Report missing arrivals and score saturation. |
| Did new practice contribute? | The primary must beat the archive-only DINOv2 residual in total seats and reduce 16 mm grip-code MSE pooled equally over the two layouts, in every seed. Otherwise leave the value of new experience unresolved. |
| Is a learned adapter warranted? | In every seed exceed each retrieval arm and the constant residual on total seats. Require positive net advantage over Retrieve-matched on at least five draws in each seed. A tie or mixed seeds leave the stronger learning claim unresolved. |

The first three rows together define a useful sensor-only repair for further study. Require the mechanism row to attribute it to forecast improvement and the final two rows to credit the new practice and justify learned adaptation over simpler reuse. A failed mechanism test cannot be rescued by post hoc feature attribution. No automatic promotion follows. If the baseline already solves a target on fresh draws and leaves insufficient opportunities, report insufficient evidence. Never change the denominator or add draws to pass.

**Secondary endpoints.** Compare replay versus no replay with identical new rows, direct losses and gains on old tasks, and the 16 mm effect remaining. Compare the CoordConv and DINOv2 readouts without picking a winner on evaluation. For each regime show all three constants, every arm, estimated transport, withheld releases, partial seats, score margins, Brier error of weighted scores as a descriptive measure, observed-code ranking, any seated alternative and regret. Compute regret as the best executed binary outcome in a menu minus the outcome of the selected command. Use one sigmoid and the original transport weights for each scored arm. Report descriptive Brier error only for methods producing scores. A missing arrival prevents that menu's observed-code diagnostic and must be counted. Compute code MSE as the average of four squared component errors across common valid command executions. Use +12 minus +32 on IO and −12 minus +12 on OI for the score-difference diagnostic. Log paired strict reversals separately using 3/3 versus 0/3 for all alternatives. Do not equate the two ranking switches with opposite sole physical winners.

## 9. Acceptance tests and RQ3 handoff

Before collecting any reserved experience, run synthetic or already permitted non-reserved tests.

1. **Split contamination.** Duplicate a jitter, group, source hash lineage or derived packet across roles. Reject before fit. Change an audit filename while keeping sensor contents and valid joins identical. Numerical outputs must remain unchanged.
2. **Time cutoff.** Delete or poison future, setup and terminal files in a disposable start fixture. Rankings must reproduce exactly. Inject a hidden field into a packet and reject it. Confirm no simulator object state or evaluation hand enters training or retrieval.
3. **Seed identity.** Swap a reader, adapter, checkpoint or crop transform. Reject mismatches. Hash all frozen parameters and buffers before and after. No optimizer, dropout or batch-stat updates in the frozen path.
4. **Identity and order.** A zero residual must reproduce the three-command v3 scores exactly. Permute commands and restore by command, preserve deterministic ties and reject missing, duplicated or nonfinite inputs.
5. **Retrieval.** Test same-command and station filtering, mixed-source banks, exact ties, anonymized donor order, unavailable keys and equivalence with brute-force distances. Confirm that the selected neighbors are unchanged when all gallery metadata except allowed public commands and station is removed.
6. **Fit isolation.** Check the 6, 24 and 30 row systems, weight sums, the constant-only closed form, dual versus direct predictions, and the no-replay arm with all archive access removed after the parent model is loaded. Independent float64 reference predictions must agree within 1e−8 absolute and relative tolerance. Final sealed scores and choices must reproduce exactly in the pinned execution environment.
7. **Execution and rollback.** Check all three commanded offsets, identical shared start RGB, measured joint alignment, reader timing, full motor replay and the 45-tick settlement rule. Inject a missing branch and a changed seal. Both must block a pass. Verify a rejected candidate leaves v3 byte-identical and reloadable.

**Decision after 3B.** Record a separate conclusion for utility, retention, mechanism and retrieval. If retrieval matches the adapter, retain the cheaper explanation. If measured grips do not help, reopen fixture scoring, reader sufficiency or action coverage using [the master decision record](../REVISEWAM_ARCHITECTURE_MASTER.md#s16-1). If old tasks regress, retain v3. Even a successful 3B repair is human-directed. Phase 3C requires an independently tested selector choosing among no change, retrieval, forecast repair, fixture repair, representation investigation or insufficient action support. It needs separate fresh validation and must never reuse this evaluation cohort for choosing that selector.
