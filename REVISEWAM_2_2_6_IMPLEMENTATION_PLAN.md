# ReviseWAM 2.2.6 · Full implementation plan

**Can a robot discover which consequences matter, predict them before acting, and verify its own repair?**

15 December 2026 · Amended after the independent design review · Governing [2.2 architecture](REVISEWAM_2_2_ARCHITECTURE_DESIGN.md) and [Phase C requirements](REVISEWAM_2_2_2_PROTOCOL.md) · Simulation

**RQ3 is the destination.** While doing ordinary work, can the robot notice a discrepancy, decide which part of its world model to change, independently verify that choice and protect old wins? It also has to keep the current model when change would be harmful or the evidence is insufficient. No person or experiment schedule chooses its repair.

**Start with offline work.** Build the decision, information-boundary and revision tests in §1. Rehearse a complete monitor → repair → SELECT → VERIFY → commit or KEEP transaction on synthetic packets before collecting data. Motor learning stays frozen during the primary causal comparison. M2 remains open. No new motion, fitting, promotion or opening of Phase E is authorized by this plan.

[Decisions and tests](#evidence) · [Controller](#controller) · [Physical opportunity](#experiments) · [RQ2 planning](#rq2) · [RQ1 discovery](#revision) · [RQ3 operation](#rq3) · [Costs and release](#delivery)

### Amendment record

The reviewed draft had SHA-256 `3dd36f83f79fe288f5c1f9f1c9b8529c5560d19c93c4a266066962b04777c263`. Its 128-start, 13 mm-only veto is withdrawn. Section 3.2 now specifies the sequencing amendment to [master §9.4](REVISEWAM_2_2_ARCHITECTURE_DESIGN.md#L555). Preserve the historical contrast, both heights, every original action and all adverse outcomes. The [master's role boundaries](REVISEWAM_2_2_ARCHITECTURE_DESIGN.md#L538), family requirements and confirmation thresholds continue to apply. Version and hash the amended plan before the first new registration.

| Question | Necessary observation | What prevents a positive claim |
|---|---|---|
| Physical opportunity | A different supported action repeatedly rescues a miss on matched starts. | One action, one fixture rule or one preparation–fixture table covers the available wins. |
| Predictive opportunity | The proposed forecast change can cross a rival's margin with other factors fixed. | Even the most favorable legal distribution for each rival cannot change any winning decision. |
| RQ2 planning | Changed choices improve fresh first attempts over recognition, retrieval and simpler prediction. | Only a deliberately corrupted forecast loses, or the advantage comes from identical choices. |
| RQ1 discovery | Newly read information from sealed pickups improves a decision beyond recovering detail already present in the old code. | A matched old-code refinement or late access explains the gain. |
| RQ3 revision | Blind repair selection improves the full stream, including costs, failed probes, quiet periods and protected tasks. | A person picks the repair, a simpler fixed strategy matches it, or old wins are lost beyond the locked bound. |

### The decision for the next build

| If this happens | Recorded decision | Work that can continue |
|---|---|---|
| An undeclared input, action replacement, stale dependency or failed replay appears | Invalidate the affected comparison and quarantine its descendants | Fix the interface, rerun denial tests and register fresh evidence. Preserve the failed run. |
| The reviewer or handoff lacks independent evidence | Keep that family outside the seating claim | Complete the controller and sensor-only transition tests. Report release and withdrawal separately. |
| A constant choice or a simple condition table covers the opportunity screen | Close that task as a test of planning | Keep it for regression and test software controls. A new task needs its own scientific rationale and registration. |
| Matched direct or simpler prediction performs equally well | Withhold the corresponding world-model claim | Report the simpler result and the full comparison. A higher average on another task cannot reverse the verdict. |
| The model identifies a useful hidden distinction only after pickup | Limit the claim to the first time with a remaining useful choice | Test the registered later decision and report reset failure. |
| No repair clears independent verification | Keep the original bundle active | Audit the rejected candidates and report the unresolved shift. Never install the best-looking runner-up. |

Freeze a scope record before each stage. Include the task, preparation, fixtures, difficulty distribution, policy hashes, sensor access, metric, support, baselines, exclusions, timing, deadline and budget. A change creates a new comparison ID with the old verdict attached. The release checker must reject a favorable summary that drops a registered arm, family, seed, failed prerequisite or assigned attempt. A redesign can earn new evidence without rewriting its history.

<a id="evidence"></a>

## 1. Freeze the starting point and the claims

Keep every historical report, negative result, role, checkpoint and hash-bound file intact. The 2.2.6 identifier names a development plan. The prior protocols authorize no new fixture search, collection, fit, deployment or confirmation. New scopes require their own versioned registrations. In particular, a development exception cannot close M2 or admit a family to M5.

| What we know | Consequence for implementation |
|---|---|
| [M2](reports/revision-v22-m2-exit-20261215/README.md) lost two of nine protected OI credits. [Candidate A](reports/revision-v221-20261215/README.md) failed. [Candidate B](REVISEWAM_2_2_1B_PROTOCOL.md) used different actors, preparation and a visible center stop. | Keep all three decisions. Freeze BC05 GRASP and CARRY, P1 PLACE, original handoff, guards, cameras, physics, termination, settlement and clean reviewer for this development branch. The supported refit stays archived. Never count a change of testbed as a gain. |
| [Short prediction](reports/revision-v222-20261215/README.md) improved some commands. [Visual prediction](reports/revision-v223-20261215/README.md) lacked convincing action dependence. [Two-timescale forecasting](reports/revision-v224-20261215/README.md) missed coverage, rival, duration and height requirements. | Preserve the failed gates. Require a fresh comparison with simple predictors, action interventions and downstream decisions before attributing a benefit to either timescale. |
| [2.2.5 ordered only one grasp](reports/revision-v225-20261215/README.md) in its primary arm. Its [stream](reports/revision-v225-20261215/stream-result.json) accepted zero updates. | KEEP is a valid decision. One repeated action gives no measured outcome for untried alternatives. The revision mechanism still needs a successful blind repair. |
| [2.2.5B](reports/revision-v225-20261215/matched/README.md) seated 8/8 on four parents across two familiar fixtures. Direct vision seated 7/8. The single difference was on the same grasp. | Keep the exact working system as a retrieval baseline and replay fixture. No evidence of better action choice over direct vision, novel geometry transfer or autonomous discovery. |
| [The active scorer](training/revision_v225b/kernel.py#L60) changed initial values while keeping the later controller. It pools four examples of each identical command. | Preserve this baseline unchanged. The primary WAM must generate its own score through a single audited consequence calculation. Disable raw archive access in its inference process. |

### Five separate claims

1. **Execution** requires a full same-run observation, decision, actor and applied-command trace.
2. **RQ2 grasp** requires better first decisions than matched recognition, retrieval and simpler prediction, with independently verified intervention effects.
3. **RQ2 routing** requires better live decisions between viable skills, including interruptions. Report it separately from grasp choice.
4. **RQ1** requires new downstream evidence, retrospective use of pre-existing pickups and an earlier beneficial choice with no new upstream fitting.
5. **RQ3** requires the system to choose, verify and commit beneficial repairs across blind streams, preserve old wins and retain the parent when appropriate.

Every result names the population, endpoint, budget, versions, evidence and unmet gates. Use PASS, FAIL, INCONCLUSIVE, BLOCKED or NOT RUN per claim. A missing required result prevents a full-system claim. A tie or underpowered comparison is inconclusive for superiority, even when a simpler approach looks promising. Preserve ordinary, supported, free, interrupted, changed and novel conditions separately. No aggregate can rescue a failed required stratum.

### 1.1 Regression tests for known defects

Use the [historical comparison](reports/revision-v225-20261215/matched/evidence.json), sealed bank, native frames and [fixture preprocessing](training/revision_v21/views.py) in an audit-only process. Run the [full verifier](handoff/check_v225b.py) and reproduce all seven per-seed scores to within 0.000001 absolute error with exact winners. Never use these observations to fit, set thresholds, select a repair or choose a new fixture.

The review rescored 32 captures from four parents. Uniform pooling preserved all 32 modeled winners. RGB-only matching preserved 31 and the four-coordinate ensemble without wrist-pixel distances preserved 32. On the eight candidate images the latter's OI margins were just 0.0022–0.0043. The nearest raw wrist match recovered 28/28 preparation commands. These are reconstructed decisions. Only the original controllers have physical grades.

| Regression fixture | Required behavior in the new implementation |
|---|---|
| The 2.2.5B scorer and the circularly shifted bank | Reproduce the original choices. Flag the original panel as unable to identify within-action forecast value. Classify the shift as a support-breaking sensitivity check. |
| Constant action, fixture-only, four-row lookup, reversals on disjoint parents, and height-only success | Deny scene-specific credit to the first four. The last case must reach a test that includes both heights. |
| Two holds with old-only payoffs 0.2 and 0.8, weights reversed from (0.8, 0.2) to (0.2, 0.8), rival at 0.50 | Detect the real arithmetic reversal from 0.32 to 0.68. Assign zero incremental benefit to new payoff information in §5. |
| Hidden-field poisoning, station distractor, shuffled offers, cold starts, stale acknowledgement and decoder substitution | Verify locality, canonical ties, no silent restarts and no mismatched write. |
| Skipped PLACE, delayed error, unsupported repair, corrupt child, interrupted commit and clean stream | Show per-channel exposure and recovery or explicit insufficient evidence, legal role boundaries, atomic rollback and unchanged parent on KEEP. |

### 1.2 Test whether a forecast can change the winner

For action $a$ and seed $m$ keep its admitted support $I_{ma}$, nonnegative skill multiplier $g_{ma}$, survival $s_{ma}$ and conditional response $q_{mai}$ fixed. For the equal-weight $M$-member ensemble, any normalized mixture over its permissible holds lies in

$$
L_a=\frac1M\sum_m g_{ma}s_{ma}\min_{i\in I_{ma}}q_{mai},
\qquad
U_a=\frac1M\sum_m g_{ma}s_{ma}\max_{i\in I_{ma}}q_{mai}.
$$

This is a deterministic range. In 2.2.5B the historical preference is part of the replay, and survival was 0.9. In the new primary planner set $g=1$. For within-cell refinement with fixed coarse probabilities, take the minimum and maximum over **eligible subcells within each cell** and then average with the same coarse probabilities. Empty support is an unsupported option. Retain all fixed costs and tie rules. For observed winner $w$ report $L_w-\max_{a\ne w} U_a$. A positive gap certifies an unchanged winner. Equality requires the actual tie rule. Overlap only shows that a change may be possible.

On the 32 historical views the smallest gaps were **+0.16180 IO** and **+0.10358 OI**. Every possible reweighting on that support retained the winner. The review found the same outcome for each individual seed. This conclusion applies only to that initial comparison.

Before a decision-benefit study, freeze a development cohort and report the fraction with multiple legal options, possible flips, actual flips and independent directional intervention evidence. A zero possible-flip count closes that mechanism on this task. For nonzero counts, check attainable effect and power before further spending. Never select only favorable prefixes for the primary comparison. For varying support, survival, payoff, routing or continuation, recompute the entire backup under isolated interventions. The fixed-factor certificate does not extend to those changes.

<a id="controller"></a>

## 2. One model owns action and execution

### 2.1 Runtime boundaries

The model process receives a signed bundle, a fixed public station goal, synchronized native workspace and wrist RGB, five causal nine-joint measurements, previous applied nine-target command, freshness and validity, and its own memory. Public calibration, robot kinematics and the identical action envelope are available to all controllers. The host manages reset, physical limits, logging and independent grading. It has no next-skill or chosen-offset field in autonomous trials.

| Consumer | Permitted information | Test before use |
|---|---|---|
| Pickup forecast | Pickup-region workspace and wrist features, measured history, candidate goal, permitted predictions | Change the fixture pixels outside the pickup region with identical pickup evidence. Forecast and transport probabilities must agree. Verify that cropping or masking happens **before** any globally mixing encoder. |
| Hand reader | Hand-only wrist crop, hand features and five-sample finger history | Replace background, station labels and preparation metadata. Test sensitivity to real grip variation within command. Quantify nuisance and command decoding separately. |
| Placement response | Measured or predicted hand, observed fixture and compatible predicted PLACE effects | No preparation history, grasp ID, reset context or hidden action through the effect summary. Test all paths including cached features. |
| Task belief, support and routing | Both cameras, measured motion, public goal, candidate descriptions, causal invocation state | Reject schedule, progress label, hidden condition and future timing. A guard can veto an option. It cannot dispatch another one. |
| Reviewer and event reducer | Anonymous before/settled RGB for the frozen reviewer. Accepted actions and encoders separately for the reducer. | No terminal images in the planner. No inspector-trained reviewer or future signal in the model. |
| Independent scoring | External state only after decisions, predictions, sensor results and candidate disposition are locked | One-way process and credentials. Grades may invalidate a claim or rule out a cause. They cannot change cases, thresholds, fitting, choice, stopping, promotion or rollback. |

**Simulator truth is restricted to independent scoring and ruling out explanations after lock.** Prohibit its direct or derived use in demonstrations, supervision, normalization, model choice, calibration, early stopping, task design by outcomes, support, probes, monitoring, repair selection, promotion and rollback. This includes clearances, pose, contacts and checkpoints distilled from those signals. A separate host may construct physical conditions. It cannot transmit a condition-dependent instruction. Keep audit credentials and storage outside all learner and controller processes. Lock the whole comparison before revealing external scores.

**Localize before mixing views.** The [legacy localizer](training/revision_v2/sensors.py#L224) searches the entire frame. In the review an orange 100 × 100 fixture-region distractor rejected 32/32 localizations despite byte-identical pickup crops. A blue patch changed zero. Restrict the pickup mask before contour search, triangulation, auxiliary pixel features, normalization, encoding and entry checks. Keep native coordinate transforms. Use public calibration and causal joints for the wrist region. A station-only intervention must leave pickup localization, proposed goal conversion, pickup admission and the restricted A forecast unchanged. It may legitimately change fixture reasoning. Reject ambiguous in-region objects. Require legacy parity on unaffected cases and requalify any changed preprocessing for every matched arm.

Poison or remove hidden state, filenames, siblings, true poses, measured simulator clearances, contacts, stage and shift IDs, future frames and grades. For fixed legal packets require identical admissible training tensors, outputs, support, commands and repair decisions. Reject extra fields and unverified checkpoint ancestry. Exclude the step-90 trace from every learned and control path. Log denied access. Checkpoint integrity alone cannot establish lawful provenance.

### 2.2 Causal world model and planner

Follow [master §§4–5](REVISEWAM_2_2_ARCHITECTURE_DESIGN.md#live). Keep a single deployed bundle with typed internal paths. A learned direct head proposes candidates and supplies a matched baseline. In the primary arm its logits cannot multiply, replace or refine the predicted value. The [2.2.5 initial score override](training/revision_v225/inference.py#L133) and arm-selection field belong only in sealed baseline binaries. The experiment harness chooses a controller version before reset and never a decision within it.

| Component | First implementation | Required comparison or falsification |
|---|---|---|
| Perception and belief | Pinned DINOv2 ViT-S/14, separate legacy actor crops, native 384 × 256 station rectification, 192 × 128 CoordConv and 336 × 224 DINO fixture views, four spatial slots, 64-D recurrent belief. Preserve actor tensor parity. | Counterbalance background, illumination, pickup condition and fixture. Measure held-parent effects of removing or substituting each modality on concordant and discordant cases. Retain calibrated poses and causal exposure age. |
| Local transition | Copy each active actor and its own 40-D recurrent state. Decode a bounded nine-joint target. Predict nine joint increments, 24 exposure-feature changes and continuation, completion or failure. Derive tip and gap by FK. Advance the real frozen GRU on imagined inputs. | Compare command-blind, linear tracking, feature persistence and recurrent-state regression at 1, 2, 3, 6 and 9 ticks. Use only factual prefixes after agreement checks. Report actual survival of rollout comparisons at each horizon. |
| Long transition | Predict the next decision state, duration, branch, entry evidence and hold distribution. Predict two event windows including no-window states. Merge overlaps. Use six 56-D input knots between windows to advance actor memory. | Compare fast only, slow only, direct endpoint, command mean and a matched network with the short response removed. No measured end state, duration or event index can enter imagination. Test GRASP, CARRY and PLACE separately. |
| Hand and fixture | Freeze a 4-D hand code after old-task fit. Query fixture slots with the hand. Fuse attended slots, pooled station, scaled hand interaction and predicted PLACE effects. Fit conditional opening, withdrawal and qualified seat heads. | Compare width-matched old-code scorer, fixture only, hand only, concatenation, continuous point and empirical distributions. Audit saturation, calibration and within-command outcome contrast. |
| Routing | Learn entry support, option transitions, a remaining-value head and a direct comparator on executed alternative trajectories. Preserve belief through switches. | Test independent cold entries and real interruptions. A cut from an ordinary trajectory supplies no evidence for the unexecuted alternative. |

For each supported action, forecast a distribution over outcomes on copies of the same measured state. Use the same finite-horizon backup at reset and every later choice. Start with **two imagined option transitions** and a separately calibrated leaf for unresolved, nonterminal states. One transition advances to a predicted handoff, termination or earlier interruptible decision boundary under the candidate. Record the event, predicted duration, remaining ticks and uncertainty. Two camera intervals alone do not constitute two option transitions. Test actual horizon coverage for every claim. The live controller still reconsiders each fresh view. Evaluate alternatives under common remaining budgets. At an imagined successor, use only predicted information. Reject unsupported branches without renormalizing their omitted risk into success.

$$
U_n(b,a)=P_{\mathrm{place}}Q_{\mathrm{remaining}}+
P_{\mathrm{continue}}\,\mathbb{E}[V_{n-1}(\hat b')]
$$

Failure has zero value. Branches sum to one. At exhaustion value is zero. Use zero cost and uncertainty penalties in the primary test. At a terminal placement branch integrate the predicted hand distribution against the measured fixture. For a complete integrated grasp-to-placement forecast the corresponding value is

$$
J(a)=s_a\sum_j p_{aj}\sum_k r_{ajk} q_{ajk},
\qquad q=P(O)\,P(W\mid O)\,P(S\mid O,W).
$$

Here transport survival is $s$, coarse grip probability is $p$, and conditional refinement is $r$. At core width there is one refinement per cell. Count transport **once**, either inside the branch probability or in the fully integrated value. Never add $J$ as a second vote. Condition out factors already observed. Unqualified seat prediction blocks the seating objective. A separately named release-only diagnostic stops at $O,W$. It cannot silently become the planner for a seating claim.

**Check for bypasses.** Register the formula for each branch and independently rebuild every logit-to-value path from logged tensors. Require zero undeclared value terms, no action-index bias, identical results after a joint permutation of candidates with canonical tie handling, and no state mutation from imagining losing options. Clamp predicted responses to common values and hold calibration and support fixed. Any remaining differences must be explained by an explicitly retained factor. Compare with a fully matched model trained without the tested signal as well as a test-time deletion. This separates dependence on a broken input from incremental predictive value.

**Require a restricted comparison.** At reset the tested grasp can affect predicted transport and the conditional hand distribution. The response sees each hypothetical hold, fixture and lawful PLACE effects only. Compute those effects from the same hypothetical inputs or hold them fixed in a declared control. The [legacy integrator](training/revision_v22/placement.py#L23) broadcasts one summary over a dictionary. A summary derived from the realized future, preparation action or an unrestricted belief is forbidden here. Fix support, candidate proposals, reference continuation and leaf for attribution. Validate each predicted branch against measured outcomes, including duration and handoff. Perturb the predicted successor, leaf, option identity and direct preference separately. A classifier hidden in the [continuation path](training/revision_v22/planning.py#L84) can pass arithmetic replay. Require an equal-budget retrained ablation and live agreement with the predicted effects of changing actions.

### 2.3 Exactly one decision-to-command path

At entry, on new RGB, on a finish request or on a changed guard, compare eligible new skills and continuation. Refresh synchronously for a new invocation. At intervening 30 Hz ticks revalidate the current invocation with new measurements. Nominal cameras run at 10 Hz. No path may advance an ineligible option, regrasp, force a release or emit a fallback target.

1. Construct all [actor goals](training/revision_v2/control_data.py) once from the same locked RGB localization. Compare values and break exact ties by registered physical intent and skill identity, independent of submitted row order. The [existing chooser](training/revision_v22/decision.py#L22) selected −12 then 0 mm when a tied two-row input was reversed. Test both orders, duplicates and near ties.
2. Seal the observation, model and ledger hashes, support reasons, full forecasts, option values, winner and exact goal bytes **before** requesting live motion. Verify independent byte-exact goal reconstruction. Keep the original goal through continuation. No recapture, second reset or nearest-anchor substitution.
3. After acknowledgement, advance only the selected live actor. Persist its proposal, event logits, bounds, resulting target, readback and next measurement. All three PLACE members keep separate memories. Every accepted tick is physically executed.
4. STOP requires terminal evidence or a recorded forced termination. ABSTAIN emits no command. Charge refusals, guard failures, timeouts and unmatched writes. Inject wrong height, stale acknowledgement, goal substitution, lost write and abandoned-memory reuse in mock tests. All must fail closed.

**Continuous actions are a separate experiment.** First compare the seven exact [master arguments](REVISEWAM_2_2_ARCHITECTURE_DESIGN.md#L142). Then use a common 16-candidate set of seven anchors and nine registered interior samples over $x\in[-12,32]$ mm and $z\in[13,17]$ mm. Train on separately authorized interior actions and hold out disjoint continuous bands. Replace the [exact-action bank mask](training/revision_v225b/kernel.py#L20), seven-row assumptions and exact-key calibration lookup with continuous action features and independently validated support by region. Require rejection outside support. Compare the learned proposal separately with equal evaluation counts and shared proposals for matched rankers. Report proposed, selected and executed values and actual interior success. A finite search over real-valued parameters is distinct from unrestricted continuous control. GRASP, CARRY and PLACE remain discrete options with learned continuous motor outputs.

Version the [seven-row wire](training/revision_v224/worker.py#L21) and test continuous argument serialization, mask parity and candidate permutation before fitting. The [exact-command shuffle](training/revision_v22/retrospect.py#L23) fails with unique real-valued arguments. Reserve a crossed subset of identical interior arguments on disjoint parents to test correspondence. Run held-band interpolation separately. A nearest-band shuffle cannot earn exact-command credit. Report proposed, admitted, selected, executed and successful **interior** counts per band. Never route an interior winner to an anchor-only actor without independent support.

<a id="experiments"></a>

## 3. Establish the evidence before training the full model

### 3.1 Independent feedback and frozen-skill readiness

Use the [existing clean reviewer](training/revision_v22/reviewer.py) unchanged. In the [112](reports/revision-v221b-20261215/starts.csv), [64](reports/revision-v225-20261215/all-executions.csv) and [32](reports/revision-v225-20261215/matched/executions.csv) historical assignments, 80 scored withdrawals were clear. Among them the reviewer called 64 seats, 15 misses and one unknown. All 15 geometric misses were called misses. All 15 misses occurred at 0 mm across ten reset parents. Three historical false seat calls occurred outside clear withdrawal. No nonzero offset in those cohorts tested the reviewer's ability to flag a clear geometric miss. This is a retrospective audit only. Preserve the raw false calls.

- **One blind qualification per claimed family.** First secure independent, anonymous RGB-only references from approved blinded visual grading, with uncertainty and no access to actions, trial identity or grade. Predeclare a fixed panel of 24 independent parents per family with isolated and live pairs, both classes with at least three known examples each, similar gripper poses, clear geometric misses, withdrawal failures, empty racks, occlusion, lighting and fine-height challenges. Report isolated and live, raw and event-conditioned results separately. Apply [§6.2](REVISEWAM_2_2_ARCHITECTURE_DESIGN.md#L278), including at least 16 independent challenge parents, ≥80% jointly known, ≥90% agreement on accepted examples and zero observed false seats. A raw failure remains a failure under the current protocol. Never discard a difficult case because the conditional test looks better.
- **Instrument lock.** Require measured clear misses across multiple offsets and at least two distinguishable failure types for a broad claim. Include similar-pose seats and misses and test height ambiguity explicitly. A missing stratum stays unqualified. Report accepted counts, unknowns, negatives and uncertainty by stratum. Zero errors in three independent negatives still allows a one-sided 95% upper error bound of 63.2%. Two-class presence in [Evidence.qualified](training/revision_v21/fit_place.py#L34) is only fit support. Require a separate signed record of blind qualification, calibration, scope and model digest before [scoring](training/revision_v22/placement.py#L16), [reader export](training/revision_v22/discovery.py#L117) or use in revision. Never set an unavailable seat probability to one. Until blind references exist, seating-dependent work is blocked.
- **Frozen motor and handoff evidence.** Reuse only compatible pre-existing qualifications. For a newly claimed family lock all [§6.3](REVISEWAM_2_2_ARCHITECTURE_DESIGN.md#L287) requirements, including ≥8 independent measured references over ≥4 groups, ≥2 naturally invalid exits, ≥75% valid coverage, median error ≤3 mm, ≥90% blackout rejection and no accepted invalid or unresolved pose. Require ≥6 independent motor draws, ≥80% lift, ≥75% arrival per lift, ≥20 placements, ≥24% confirmed visual seats per assignment, ≥85% coverage, ≤20% aborts, zero assistance, individual controls and preservation of earlier wins. No repeat of the failed supported-family promotion.
- **Failure policy.** Without approved references or sufficient natural negatives, mark the affected claims BLOCKED. Continue independent offline engineering and separately labeled release diagnostics. No substitution of simulator labels, gripper gap as a seat, easier family, threshold tuning, repeated challenge or new M2 training loop. A separately qualified family retains its own scope.

### 3.2 Distinguish a decision problem from a lookup table

**Lock a distinct physical hypothesis.** The [earlier 128-start registration](plans/revision-v21-contrast.json) used the same BC05/P1 bundle hashes, free pickup without a stop, flat2 with a 16 mm **pickup** gap, and the original racks. The [earlier results](reports/revision-v21-20261214/CONTRAST.md#L5) showed a centered grasp covering every free menu and no supported rescue, with 29 supported handoffs unresolved. This historical panel stays closed.

For the new development test specify [preparation](sim/revisewam_v2/preparation.py#L9) as **(free, gap=None)** versus **(flat2, gap=None)**. Both lack the pickup stop. Only flat2 adds the two level 2 mm supports. Use unmodified IO and OI. Neither rack has the [Candidate B center obstruction](sim/revisewam_v221/candidate_b.py#L7). The question is whether support alone changes the executed grip and makes offset or height consequential under the same policies. The earlier study cannot answer this for no-stop flat2. Freeze the wider reset envelope of ±5 mm, ±6 mm and ±5.9° with inherited exclusions, original handoff, calibrated cameras and separate synchronized captures per execution. Lock match tolerances, geometry hashes and independent eligibility for both conditions before allocation. No family-specific actor, candidate or mask change. Keep Candidate B and the original no-headroom result as regression controls.

**Prospective change to master §9.4 sequencing only.** The old height-blind veto could terminate before testing either 17 mm alternative. The first panel now includes the entire historical four-offset analysis and the seven-intent analysis on the same parents. They are dependent summaries. Reserve a separate replication. No new geometry, post-result panel selection or extra starts follow a negative result.

| Panel | Budget and fixed arguments in mm | Purpose |
|---|---|---|
| D1 · Full menu | 4 parents × 2 preparations × 2 racks × 2 repeats × 7 = **224**. Use (−12,13), (0,13), (+12,13), (+12,17), (+22,13), (+32,13), (+32,17). | Randomize all seven before outcomes. Separately publish the 128 rows for −12, 0, +12 and +32 at 13 mm. Never stop on that subset's result. |
| D2 · Independent replication | 4 different parents × 2 preparations × 2 racks × 2 repeats × 4 = **128**. Fix (0,13), (+12,13), (+12,17), (+32,17) before D1. | Test only the four covered arguments, including the within-offset height contrast. Report every D1 pair outside this subset as unreplicated. A reduced menu cannot qualify the seven-intent controller. |

**Stop rule.** Run D2 only if a covered contrast survives the D1 gate below, with sufficient evidence, storage and a signed replication roster. Preserve every D1 result. If a consequential contrast occurs only outside D2, record a coverage limitation. Do not claim that no physical opportunity exists or substitute a new D2 menu. The maximum is **352 assigned interventions**. These are evaluation-only attempts. They earn no autonomous decision credit. A subsequent full-menu planning claim requires fresh full-menu execution.

**Score the opportunity consistently.** The independent host uses setup names only for prespecified allocation and analysis. No group label enters a learned feature, gate, exploration request or repair. Use qualified sensor outcomes and lock results before independent grading. Keep one equal weight per assigned parent–preparation–rack menu $m$.

1. An action is a confirmed repeatable winner $C_{ma}=1$ only for two matched, supported, confirmed wins. A confirmed loss pair needs two matched supported known failures. For the conservative rival bound $P_{ma}=1$ if no reliable observed failure rules out two wins. Missing, unsupported or unmatched evidence cannot manufacture a reversal or lower the rival's upper bound. Preserve all-failed menus and report ordinary attempt-level rates too.
2. For a fixed action pair and rack, each matched parent must show both directions. Action A wins twice and B fails twice under one preparation, then B wins twice and A fails twice under the other. Require this same reversal on at least two shared independent parents. Require a reproducible sensor-measured difference in the resulting hold under the same action. Report every pair, including unresolved ones. In D2 require the same pair, rack and direction on new parents.
3. Compute the confirmed hindsight envelope $E=\sum_m\max_a C_{ma}/N$ and the best potential table $T_g=\sum_b\max_a\sum_{m:g(m)=b}P_{ma}/N$, where $N$ is the total menu count. Report the constant, rack, preparation and rack × preparation partitions. This is a conservative development screen on observed menus, never a population value or training target. The [legacy calculation](training/revision_v22/opportunity.py#L32) alone cannot open the next stage.
4. Retain the proposed **15 percentage point** minimum $E-T_{\rm rack}$ and require positive $E-T_{\rm rack\times preparation}$ in both panels for this scene-sensitive route. A table covering all observed wins closes the instance-specific claim on this task. In the subsequent full decision test require independent within-condition variation and held-out combinations against actual RGB recognition and direct policies. Sparse or noisy data are inconclusive. A failed gate does not license a search for an easier fixture.
5. Keep physical, model and realized opportunity separate. The screen establishes possible physical leverage only. After fitting, use §1.2 on disjoint development cases. Then count actual decision changes, paired rescues and losses in §4. No allocation or eligibility decision may use external scores.

### 3.3 Separate acquisition from assessment

Seal the partition by independent physical parent **before** collection. A parent's repeats, paired conditions, controls, descendants, augmentations and related camera frames stay in that partition. Reject duplicated origins and image reuse. Match by pre-action observations only. Count all assigned starts, including failed preparations. Keep the [historical inventory](reports/revision-v225-20261215/INVENTORY.md) immutable.

| Data role | Permitted update | Hard separation |
|---|---|---|
| Old B fit, calibration and validation | Fit old hand reader, conditional response, fixture representation and PLACE effects. Calibrate and validate separately. | Begin the learner's packet at measured handoff with only approved fixture RGB. Hide preceding actions, preparation, sibling and origin. |
| Old A dictionary, fit, validation and timing access | Rack-free measured pickups. Seal old reader outputs, coarse support, dynamics and forecast. | Dictionary parents disjoint from forecast fit. No gradients, fixture features, B scores or terminal labels on A. A-access is evaluation only. |
| Route fit, calibration and challenge | Actual assigned safe alternatives and interruptions supply transition, support and continuation targets. | No alternative labels inferred from an ordinary fixed chain. Score only the executed branch. |
| New B fit and validation | Independent held-tab placements after the old bundle is sealed. Compare allowable response changes. | Zero new A fit for RQ1. Count preparations and hide upstream history. No candidate selection on final evaluation. |
| Monitor, repair fit, SELECT, VERIFY, alternative audit, confirmation | Each owns separate parents and a single named permission. | No assessment row becomes a training example, memory entry, threshold source or exploration target. |

The 42 historical A records and 28 subsequent A records are candidates only under their original fit roles and a successful lineage check. The 56 old B and 42 route-fit records cannot establish unseen motor alternatives or provide qualified seating supervision retroactively. Exclude all assessment trials, the 208 diagnostic assignments and all prior confirmation material from fitting.

**Break the preparation shortcut prospectively.** Cross visible pickup variation with fixture independently. Include overlapping measured hand distributions produced by different preparations, varied holds under identical commands and held-out preparation bands. Govern preparations by sensor-based admissibility, never by the hidden grip or outcome. Charge failed attempts. Compare within-command grip and response errors, unseen preparation transfer, nearest-command purity, nuisance sensitivity and calibration. A classifier's ability to recover the command is a diagnostic. Predicting the consequences of genuinely different holds is the target.

<a id="rq2"></a>

## 4. RQ2 · Train and falsify the old-task WAM

### 4.1 Build order and gates

1. **Reconstruct the training graph.** Verify source lineage through [actor demonstrations](training/revision_v22/roles.py), reader, sensor preprocessing, dynamics, features, normalizers and labels. Record immutable input digests for each optimizer. Report parent counts, missing outcomes and effective support for each skill, command and family before fitting. No evidence of failure is insufficient to estimate a calibrated survival function. A constant estimate earns no action-dependent credit.
2. **Fit physical transitions on actual bounded actions.** Use parent- and skill-balanced masked Huber losses on increments and exposure features, cross-entropy on branches and windows, command agreement and duration error. Between refreshes predict only quantities available at the simulated clock. Following the first mismatched applied action, event or exposure, mask every successor label whose history no longer matches. Report unsupported windows, exits and censoring with the errors.
3. **Fit old B before labeling old A.** Fit masked conditional binary likelihood on actual stages. Include a relational contrast only where sensor-matched holds on different fixtures yield discordant outcomes. Use joint probability or log joint probability for preference. Compare regularized low-capacity and neural heads. Check grouped Brier, log loss, calibration by outcome and confidence on all-failed groups. Keep the unobserved seat head inactive.
4. **Fit the restricted A model.** Freeze the reader. Seal a parent-separated four-cell dictionary of real measured hands. Fit transport and future hold distributions with separate masks and grouped cross-fitting. Audit the approximation against continuous measured codes, continuous point forecasts and direct mixtures of actual hands. Sparse support, merged consequences or saturated probabilities must be reported before reader expansion. No silent change of cell count.
5. **Fit belief and routing.** Train on independent mixed entries, pauses, measured regressions and genuinely executed alternatives. Use masked validity, observed transition, duration, progress and remaining task value under a fixed continuation policy. Calibrate capability on independent parents. Test both useful alternatives and unsafe entries. No elapsed-stage label in belief and no inferred failure for an unexecuted option.
6. **Seal the parent.** Use one ensemble of three prespecified seeds with equal weight. Log every seed. Use AdamW, parent-balanced minibatches, train-only normalization and one fixed checkpoint rule. Before fitting bind schedule, architecture, loss coefficients, optimizer parameter sets, support counts, data ceilings and a finite search budget per comparator. Perform any model selection inside grouped fit folds. Freeze before independent calibration, challenge and transfer. No selection by external scores.

Retain the [2.2.4 gate definitions](reports/revision-v224-20261215/README.md#decision-against-the-registered-gates) for a fresh like-for-like replication. Do not award a two-timescale result unless coverage, duration, offset, height and rival tests all pass and the combined forecast adds executed value beyond the simpler branch. For additional settings specify equivalent contrasts before acquisition. Test the effect of removing current action throughout the predictive path, including derivatives that reveal it. Keep the real actor goal in all executions. A 267-fold score ratio between different captures is a warning. Isolate it with identical-packet replay, then a separate recapture study at fixed context and goal. Report absolute error, saturation, margin and action flips.

### 4.2 Matched RQ2 trials

**Grasp attribution.** Freeze the downstream routing algorithm, state initialization and actors across arms. Change only pre-motion intent ranking. Compare against center, every fixed intent on the opportunity panel, training-best fixed, fixture recognition, pickup-plus-fixture classifier, full direct RGB and proprioception ranker, 2.2.5B retrieval, uniform same-action mixture, continuous point, action-blind, local-only, slow-only and direct endpoint forecasts. Give each access to the same lawful evidence budget. Where historical architectures differ, report exact frozen baselines and train fresh evidence-matched rivals separately. Compare unseen combinations and within-condition residuals, never only IO versus OI.

**Routing attribution.** Hold entry, selected grasp, candidate authority and execution limits fixed for the routing contrast. Sample ordinary, held-away, station, interrupted carry, backward slip, partial descent, terminal and invalid starts. Execute matched alternatives from independently reproduced sensor prefixes. No state cloning from a privileged snapshot in the policy. Require ≥40% of deliberately ambiguous starts with two eligible motor skills, replicated advantages in both directions, ≥90% correct refusal on registered corruptions, zero fallback dispatch and ordinary-task retention. Compare a fixed sequence, support-only gate, nearest entry, learned direct policy, clock-only, endpoint-only and shuffled successors. Report all starts and the fraction determined solely by a guard. Two offsets of GRASP count as one skill.

**When does the option actually exist?** Record the number of supported skills before and after each veto. Keep independent cold starts distinct from warm interruptions with authentic saved memory. The [ledger](training/revision_v22/planning.py#L31) forbids restarting an abandoned skill. The [reducer](training/revision_v22/events.py#L118) must score the appropriate suffix independently of what the router chose. A completed GRASP followed by only one legal CARRY is a forced handoff. Mark the benefit of a lift-time choice unidentified unless different permissible continuations are actually executed on matched prefixes. Do not count such a prefix as an opportunity merely because a forecast changed.

**Mechanism and end-to-end tests.** Freeze identical options, prior logits, support, timing, known goal, actor versions and attempt budget. Swap matched imagined successors on identical prefixes as a sensitivity check. Require the model to predict the direction of fresh supported alternative outcomes under actual interventions. Refit nested ablations with equal budgets. Finally release both WAM choices together on a separate set of starts. Log identical-action wins separately from rescues following a different decision. A gain from unrelated execution noise cannot support decision attribution.

For each claim require benefit over **every prespecified strong primary rival** under the statistical rule in §7. If direct recognition ties, report no demonstrated planning advantage. If uniform pooling ties, report no demonstrated value from scene-conditioned reweighting. If a model turns off a failed component, give that reduced system a new identity and leave the parent verdict unchanged. A successful smaller controller is a useful baseline.

<a id="revision"></a>

## 5. RQ1 · Discover a new prediction target

**Seal before reveal.** Lock old actors, WAM, reader, raw A archive, role manifest, baselines and analysis before exposing the model team to new B. An independent setup process reserves a genuinely new visible constraint, for example a different asymmetric guide profile with height-dependent interference. Exclude familiar stops and both original guide arrangements from novelty credit. Register one mechanism with fixed tolerances and no selection by realized performance. Check the scoring instrument independently. Test pickup interference on a separate non-fit cohort. If the earlier motion changes, classify the experiment as a mixed shift.

**Controlled retrospective experiment.** Acquire only authorized independent placement experience on the new constraint. Every physical preparation is charged. No upstream data from those preparations, including metadata, enters learning. Prior A has to contain potentially relevant variation. A new action or unsupported preparation cannot repair missing historical evidence.

| Link in the argument | Implementation | Evidence required |
|---|---|---|
| Old representation loses information | Compare a strong nonlinear SCORE refit on $c_0$, a FIXTURE refit and a nested reader. Freeze the original four coordinates. Give the extra four their own hand path and zero the final residual coefficient, keeping a nonconstant encoder. | Verify exact initial parity and later gradient flow. On independent B parents require lower signed joint Brier loss beyond old-code, equally wide old-code, generic wrist, fixture and shuffled-evidence controls. Report each eligible factor. |
| New information exists in old recordings | Export only the frozen hand reader and preprocessing. Reread pre-shift A once. Preserve source digests and original coordinates byte for byte. Keep real paired code representatives with up to two supported subdivisions per old cell. | Require independent parent support. Compare full measured-hand scoring, raw similarity, coarse representatives and empirical mixtures. A discretization artifact cannot count as representation discovery. |
| The information is predictable early | Fit a restricted grouped prior from old predictions and command. Fit a zero-initialized residual from legal earlier pickup evidence. Test reset, lift and carry separately on held-out A. | Require within-command out-of-parent forecast gains over command mean, restricted reread, point prediction, fixed-code FORECAST and within-command shuffled correspondence. A distinction first visible at arrival cannot improve a completed grasp. |
| The distinction changes useful actions | Hold transport, coarse probabilities, payoffs, proposal set, support and continuation fixed across restricted and extended forecasts. Compare the deployed parent, SCORE, FIXTURE, true no-reread with later measured access and the timing controls. | Require a predicted change in relative action value and fresh paired first-attempt benefit at the claimed time. Retain all unreachable later decisions. Verify old-task retention. |

Use the [master refinement](REVISEWAM_2_2_ARCHITECTURE_DESIGN.md#L350) within each supported cell.

$$
r^+_{ajk}=\frac{r^-_{ajk}\exp f_\theta(k,j,X_t,U_t,a)}
{\sum_l r^-_{ajl}\exp f_\theta(l,j,X_t,U_t,a)}.
$$

Unit-test zero tilt, common shifts, unsupported cells, permutation invariance and the [decision bound](REVISEWAM_2_2_ARCHITECTURE_DESIGN.md#L373). Report the modeled margin change for every rival. When all challenger margins exceed their possible changes, the forecast cannot change that winner. Diagnose which link failed before allocating an execution comparison. The bound cannot establish real benefit.

### 5.1 Isolate what was discovered

[Refinement](training/revision_v22/archive.py#L88) can move between actual representatives with different **old** coordinates. A gain with fixed coarse probabilities can therefore recover old detail. On identical paired representatives, keep survival, coarse distribution, eligibility, goal, fixture, predicted PLACE effect convention and continuation fixed. Evaluate every candidate and each predeclared rival at the same prefix.

| Payoff on the actual representative | Restricted reread weights | Revised scene-dependent weights |
|---|---|---|
| Strong old-code scorer evaluated on its original four coordinates | A | B |
| Expanded scorer evaluated on the paired eight coordinates | C | D |

A–D here denote four score calculations, independent of the experience pool names. For the **same candidate pair** use its signed margin in each cell. Report $B-A$, $D-C$ and

$$
\Delta_{\rm interaction}=(D-C)-(B-A).
$$

Compute the four scores before comparing each arm's winner. Repeat the table with the [extension residual](training/world_model/models_v21.py#L141) zeroed. Check the §1.1 positive control, where reweighting alone flips the decision and the interaction must be zero. Add a matched old-only refinement with equally fine support and an independently fitted forecast. Keep the true no-reread predictor separate from the restricted reread. A nonzero interaction can reflect scale or calibration. It earns no discovery credit on its own.

Require measurable overlap between old A and new B, different preparations yielding comparable holds and repeated within-command variation. Predeclare effective parent counts and distance limits from training only. Log unsupported mass and retain every assigned start. Lock the new-B signed loss advantage, old-A within-command forecast benefit, timing and all four rankings before external grading. Require a fresh behavioral advantage beyond the old-detail, no-reread and late-access controls. If an equally fine old-code predictor explains the gains, record recovery of old detail and withhold RQ1 discovery.

**Comparator fairness.** Give rival architectures the same allowed old A, old routing data, independent new B packets and compute ceilings. Include a nonparametric hand–fixture predictor and an equal-capacity late-fusion rival that can exploit B without using its forbidden preparation labels. Report a route-only direct policy separately when it cannot use anonymous B. Its lack of new route examples is an information asymmetry. Include a separately costed direct adaptation curve with new on-task examples outside the zero-new-A claim. A loss by the underinformed control alone settles nothing.

<a id="rq3"></a>

## 6. RQ3 · Autonomous repair decisions during ordinary work

**Acceptance requires a blind decision and an independently verified useful repair.** The robot starts from a sealed bundle, performs ordinary tasks, and learns only from permitted experience generated during work. No preparatory placement batch for a new fixture, no RQ1 new-B preload, no shift label or announcement, and no person choosing a repair. The operational archive and controlled discovery study have independent role graphs. The benchmark host may recreate comparable starts for separate controllers. That is a simulator-managed validation experiment. A single deployed robot has no automatic access to paired counterfactuals.

### 6.1 Measure the problem without revealing its cause

1. At reset seal transport and hold forecasts. On actual arrival, before PLACE, seal predictions of opening, conditional withdrawal, qualified conditional seating, execution and the nested comparator. Bind timestamps, model digest and causal packet to each prediction before its first eligible outcome. A measured arrival cannot rewrite an earlier forecast.
2. Monitor availability, transport or dynamics, hold forecast, response, representation and execution separately. Record factor-specific eligibility, conditional sample counts and missingness. For additional hand evidence use the signed parent-level difference in Brier losses of a strong old-code model and its nested comparator, fitted only on prior authorized data. Preserve negative values. Check absolute predictive adequacy as well as drift. Declare null assumptions, multiplicity, maximum delay, exposure floor, censoring, restarts and total error spend before use.
3. Distinguish an unattempted stage, a valid refusal or observed failure, an instrument outage and a measured response. Count missing opportunities in the full denominator. No missing response is a negative training label. The [current updater](training/revision_v22/staged_monitor.py#L117) can suspend response, representation and execution for the entire segment after one skipped placement. In the audit, an alarm on block 6 became no alarm after a skip and 15 observed severe errors.
4. Implement separate channel clocks. If the conditional null is justified for the actual admission and exploration policy, leave that statistic unchanged on ineligible observations and resume on the next eligible parent without resetting accumulated evidence. If it is unjustified, label the detector empirical, report missingness, exposure, false alarms and delay, and choose INSUFFICIENT with KEEP for an unobservable repair. Test a skip followed by persistent errors, a long gap, genuine recovery, selective missingness and a clean stream. Never promise a lifetime false-alarm probability from an average-run-length guarantee.

### 6.2 Open a competition and acquire lawful evidence

An alarm records the discrepancy and ranks hypotheses before fitting. It never picks a repair. Snapshot the model, support, normalizers, perception, reviewer, calibration, monitor references, archives, optimizer, RNG and spent ledger. Freeze eligibility rules, permitted requests, equal per-arm budgets and maximum family size. The host seals each parent's role before the first exposure.

When supported alternatives disagree and historical coverage is insufficient, the WAM may request a separately charged next task for exploration. Lock the sampling rule, positive probability floor on eligible alternatives, action probabilities, probe cap, stop rule and fallback to KEEP. Preserve ordinary work and every failed probe. No retries within an attempt, no access to unchosen outcomes, no learning from MONITOR, SELECT, VERIFY, audit or confirmation rows. Calibrate on independent, predeclared permitted sources only.

**Implement the missing data interface first.** The [registry](training/revision_v22/registry.py#L50) admits `repair_fit` by lane, while [legacy pool lineage](training/revision_v21/pools.py#L6) rejects it and the [controlled trainer](training/revision_v22/discovery.py#L124) expects independent B records. Add a versioned operational trainer that verifies the original parent, source digest, signed role, lane, sensor cutoff, executed action and allowed data projection. Keep the original role. Never disguise on-task pickup as rack-free A, a task suffix as independent B or a child as a new parent. No shared parent across conflicting roles. The prediction target may be observed later only within that record's authorized training window.

| C1 competitor | Authorized evidence and edit | Disqualifying shortcut |
|---|---|---|
| KEEP | Unchanged sealed parent | Resetting history, changing calibration or hiding an abstention |
| FORECAST | Pickup-only prefix, executed argument and observed frozen hand target. Change only the existing-code predictor or authorized residual memory. | Fixture, preparation ID, placement labels or downstream gradients entering the forecast |
| SCORE | Eligible measured entry hand code, observed fixture and masked sensor outcomes. Refit response with the reader fixed. | Adding raw hand evidence or refitting the actor |
| FIXTURE | Same response evidence and hand information as SCORE. Change fixture path and permitted response heads. | Routing by fixture identity, texture tag or hidden dimensions |
| EXTEND | Eligible operational placement suffixes under a separately signed placement lane. Learn the extra reader, export only its hand pathway, reread eligible historical A and rebuild refinement forecasts. | Passing new-B data into the blind stream, silently assuming independent preparation, or mixing post-shift pickups into the zero-new-A claim |
| DYNAMICS | Factual measured state, bounded command and measured successor under frozen actors. Update scoped transitions and rebuild affected consumers. | Actual future timing at inference, unmatched action supervision or a changed live skill |

Run [permission and dependency checks](training/revision_v22/compatibility.py#L77) for every child. Rebuild all affected caches, forecasts, calibration, references, support and qualification. A changed policy requires a new compatibility assessment. The 2.2.5B replacement changed several components and remains a comparator. Composite edits require separate, explicit registration. C2 later admits ROUTER and one POLICY repair under their own qualification and costs. They can never earn the fixed-actor RQ1 or RQ2 result.

**Unavailable arm rule.** [Competition.start](training/revision_v22/forks.py#L24) requires every registered child and every non-KEEP root must actually change. The full C1 transaction returns INSUFFICIENT with KEEP if a required arm lacks legal support or a valid rebuild. Record all reasons and costs. Test a missing EXTEND, a zero-change child and stale dependencies. Never fabricate a child or drop a losing arm. A smaller feasibility study must be independently versioned and declared before observing results. It cannot pass C1.

### 6.3 Select, verify and audit without human choice

| Stage | Immutable rule |
|---|---|
| FIT | Clone one pre-alarm parent per arm. Check every writable parameter and evidence hash. Freeze all arms before SELECT. |
| SELECT | The blinded host pairs all six C1 arms on fresh changed and protected parents. Apply §7 to qualified sensor outcomes. Record a single candidate or KEEP. No deployment here. |
| VERIFY | Compare that candidate once with KEEP on entirely independent changed and protected parents. A failed check, coverage shortfall or stale bundle retains the parent. No replacement, extra seed or threshold revision. |
| COMMIT | After verified acceptance atomically advance the active pointer. Inject interrupted writes, corrupted payloads and stale calibration. Restore the last complete parent on a transaction fault. Never restore spent trials, budget or alarm history. |
| AUDIT | Freeze diagnoses and dispositions first. On disjoint matched parents assess unchosen repairs, always-update, always-retrieve, predetermined repair and KEEP. Report sensor decisions and post-lock physical scoring separately. Audit may disprove a claim. It has no control channel. |

Blind independent streams must include clean tasks, pickup, downstream and execution changes, an old-code-sufficient case, mixed and unresolvable changes and a disturbance randomized **after** the early decision. No shift name or schedule enters the model. Test that future random disturbances cannot be predicted before onset. Keep the adaptation stream separate from all scoring rosters. Report diagnosis, repair utility, regret versus eligible rivals, appropriate KEEP, false commits, delay, protected losses, unsupported shifts, coverage, requests, interventions and cost per useful repair. Compare cumulative first-attempt performance from the start, including mistakes before detection, against matched baseline streams. A forced update, a human-written fix, always KEEP or one selected success earns no RQ3 result.

### 6.4 Distinguish engineering feasibility from evidence

- **Now, without motion.** Run synthetic blind packets through the real interfaces and transaction store. Require both a successful test commit to an isolated mock store and a valid KEEP. Check denial, exposure recovery, irreversible accounting and rollback. Report only software behavior.
- **After readiness and independent registration.** Run a finite, non-promoting, sensor-only blind pilot with a frozen active parent. Include clean, actionable and insufficient-evidence streams. Exercise legal fits, selection and independent verification in shadow mode. Log the real eligibility result, including no qualifying candidate. Never force a winner or relax §7. A pilot gives engineering evidence only.
- **Powered M4 and sealed M5.** Proceed only when qualified signal, useful competing repairs, independent matched starts and credible joint power are available. Require useful verified change, appropriate KEEP, retention and complete costs across blind replicates. Reserve Phase E once, after the adaptive algorithm itself is frozen.

<a id="delivery"></a>

## 7. Registration, costs and release

### 7.1 Analysis contract

**Proposed defaults, to be sealed before use.** Separate the engineering pilot, single-round acceptance and repeated-stream success criteria. One primary binary assignment per independent parent for the exact gate. For matched multistart panels use parent-clustered analysis and retain all children. Independent streams are the units for continual claims. Report assignment counts, jointly known and matched rates, gains, losses, adverse unknown bounds, old wins at risk, per-seed and deployed-ensemble results. The primary behavioral endpoint is first-attempt completion. No success credit for an unknown, refusal, interruption or omitted assignment. Unknown remains masked for supervision. Lock qualified sensor comparisons before external scoring. Publish independent physical contrasts separately. A contradiction can defeat a scientific claim.

- For M3 declare primary competition sets before acquisition. Require positive lower simultaneous confidence bounds on paired gain over the required rivals, protected loss within the registered risk and corroborating intervention evidence. Use 5% familywise error with Holm adjustment for the prespecified one-sided paired tests and simultaneous conservative bounds for reported gains. Use paired exact inference for independent binary pairs only. Predeclare cluster-level inference for repeated starts. Plan around a 15-point useful effect only where headroom permits. Direction alone is descriptive.
- For M4 follow [admission.py](training/revision_v21/admission.py). Proposed single-round defaults are family error 0.05, gain lower bound above zero, protected-loss upper bound ≤0.05 and joint coverage ≥90% on both populations. Use adverse completions. Among eligible challengers maximize lower gain, then prefer fewer changed parameters, lower cost and frozen order. With $K$ registered challengers use tails $\alpha/(6K)$ at SELECT and $\alpha/6$ at VERIFY. Allocate additional rounds, streams and families before starting. Never relax the bounds after a failed round.
- Run a prospective power and affordability calculation on permitted independent development estimates of discordance, old win rate, clustering, missingness and family count. Require planned power ≥80% at the declared alternative for a confirmatory test. Before opening any cohort lock exact role counts, match tolerances, accepted endpoint, review scope, independent-unit rule, finite model and compute budgets, recovery and stop rules. If these are missing, the stage is planning only.

### 7.2 Capacity ledger

| Stage | Planning envelope | What can be concluded |
|---|---|---|
| Source, replay, denial and mock integration | **0 new physical starts**, 0 fits on historical assessments | Software correctness only |
| Frozen optical challenge | 24 independent parents per claimed family, one scheduled live attempt per parent plus registered isolated RGB examples. Family-specific handoff and motor evidence separately charged. | Scope-specific qualification or blocker |
| D1 and D2 | 224 full-menu starts, then 128 independent starts on the fixed subset if D1 qualifies. **352 maximum**. The historical four-offset view of D1 adds no starts or independent parents. | Decision opportunity only |
| New model practice | Cost old A as parents × preparations × sampled actions × repeats. Charge B preparations, route interventions, calibration and protected cohorts on separate lines. Reserve all old A roles before new B. | Fit evidence only. Publish an exact feasible roster after the source and opportunity census, before training. |
| Decision contrasts | For each of grasp, routing, continuous arguments, retrospective timing and combined control, charge paired parents × scheduled conditions × methods × repetitions. Count all probes and disjoint alternative executions. | Development until separately powered and registered |
| One C1 competition | $(K+1)(n_\text{new}+n_\text{protected})$ SELECT attempts. If eligible, $2(m_\text{new}+m_\text{protected})$ VERIFY attempts. Add monitor, fit, probes, audits and no-shift controls. | Verification under its registered population only |

**Resource finding on 15 December.** The 32-start native comparison occupied 5,319,000,064 allocated bytes, about 159 MiB per start. At this empirical rate D1 and D2 alone use approximately 34.7 and 19.8 GiB respectively, 54.5 GiB combined. The project volume had about 34 GiB free. Recheck actual peak, additional reports, copies, safety margin and the existing disk floor before every lease. Reserve sufficient verified storage or defer collection. Preserve originals and failures. Retain the 14,000 MiB host-memory floor, live GPU checks and serial simulation first. Report p50, p95, p99 and missed 33.3 ms deadlines including imaging, IPC, simulation and journaling. The [previous integrated run](reports/revision-v225-20261215/README.md#L45) was simulation-paced.

### 7.3 Feasibility and the current M4 stop

**Do not schedule a powered M4 campaign under the present assumptions.** The [master illustration](REVISEWAM_2_2_ARCHITECTURE_DESIGN.md#L582) uses a paired sign test. The [implemented admission rule](training/revision_v21/admission.py#L54) instead subtracts separate exact bounds. Power for the first test cannot be used for the second.

The following design calculation uses one genuinely useful fixed challenger among five, complete independent identically distributed binary pairs, 25% rescues, 10% lost wins, 65% ties, no competing winner and the zero gain threshold. These are illustrative assumptions. With $n$ new-condition pairs, sum over $G\sim\mathrm{Binomial}(n,0.25)$ and $L\mid G=g\sim\mathrm{Binomial}(n-g,0.10/0.75)$. Count only outcomes for which the exact lower rescue bound exceeds the upper loss bound. The audit checked the calculation by direct enumeration at 24 pairs.

| Requirement | SELECT | VERIFY |
|---|---:|---:|
| One-sided error per bound | 0.05/30 | 0.05/6 |
| Gain pass probability at 160 changed-condition pairs | 25.49% | 52.03% |
| First count reaching 80% **marginal** gain power | 331 | 242 |
| Minimum protected KEEP wins with zero adverse losses | 125 | 94 |
| Optimistic distinct parents per stage | 456 | 336 |

The total of **792 parents** is necessary under these assumptions for both marginal tests to reach 80%. It does not give 80% joint power. It assumes a KEEP win on every protected parent and zero lost wins. At those counts, one full round reaching VERIFY uses $6(331+125)+2(242+94)=3{,}408$ executions, about 528 GiB at the historical rate, before monitor, practice and audit.

The original nominal reset envelope is exhausted. In the [wider sampler](training/revision_v225/practice.py#L23), partition each scaled axis into integer bins of width [14,000](training/revision_v22/parent_space.py#L12). The three axis lengths 100001, 120001 and 118001 admit at most $8\times9\times9=648$ boxes. Two points in one box cannot both pass the spacing rule. Through 2.2.5B, 83 boxes were occupied, leaving **at most 565 additional triples**. The earlier greedy draw of 179 positions was a lower bound on separated positions. Neither calculation proves independence. Even giving all 565 to one round and reserving only 219 protected wins, the best fixed split of the remaining 346 for this one useful challenger gives about 18.7% joint gain pass probability under independent stages.

Before committing to a real campaign, rerun the capacity census through every later roster. Estimate ordinary lost wins from same-controller repetitions without subtracting them post hoc. Recalculate **joint** power through monitoring, selection, verification, retention, coverage and the intended stream analysis on lawfully obtained development estimates. Require ≥80% planned power for the registered confirmatory objective. Budget all arms, independent reference data, failed starts and storage first. A genuinely new supported sampling population must have its own qualification and explicit target claim. Never relax the risk bound, choose a statistical method after seeing outcomes, shrink exclusions, reuse parents or count crops, frames or seeds as new draws. An alternative test is a new protocol requiring its own calibrated effect bound.

### 7.4 Build sequence and acceptance artifacts

Create new versioned modules under **training/revision_v226/** with separate simulation wrappers, plans, signed records, outputs and handoff checker. Names below are planned. Import pinned parent interfaces read-only. Any necessary interface change gets a versioned adapter and parity tests.

| Work package | Deliverables | Exit before dependent work |
|---|---|---|
| 0 · Audit | provenance.py, shortcut_replay.py, role_budget.py, tests for denial, archive identity and missing rows | Exact reconstruction, support-range certificate, positive control, synthetic lookup and coverage tests, signed dependency graph and stage-by-stage capacity ledger |
| 1 · Runtime | contracts.py, boundary.py, bundle.py, dispatch.py, journal.py, replay.py | Isolated actor parity, camera locality, deterministic readback, ties and continuous goal tests, no stage input or unlogged dispatch |
| 2 · Evidence | reviewer_check.py, handoff_check.py, opportunity.py, interventions.py | Signed family verdicts, full-menu D1 and independent D2 coverage, matched-parent reversals and simple table controls |
| 3 · World model | features.py, dynamics.py, bridge.py, response.py, routing.py, planner.py, fit.py | Held-parent forecasts, fixed-factor attainable margins, timing, branch conservation, cold entries and matched ablations |
| 4 · Decisions | compare_grasp.py, compare_route.py, continuous.py, live.py | Separate RQ2 grasp and routing verdicts, interior action evidence, same-run full control and ordinary retention |
| 5 · Discovery | Repurpose verified [archive](training/revision_v22/archive.py), [discovery](training/revision_v22/discovery.py), [retrospect](training/revision_v22/retrospect.py) and [revision arithmetic](training/revision_v22/revision.py) through typed adapters | Old-task seal, held B and A evidence, crossed payoff tests, timing, no-reread controls and separate RQ1 verdict |
| 6 · Autonomous operation | Connect [staged monitor](training/revision_v22/staged_monitor.py), [alarm rounds](training/revision_v22/alarm_round.py) and [snapshot store](training/revision_v22/backend.py) to real fit and execution adapters | Lane-preserving trainers, missing-arm and exposure recovery tests, shadow pilot, powered blind C1 then separate C2, independent alternative audit and RQ3 verdict |
| 7 · Phase E | run.py, audit.py, media.py and handoff/check_v226.py with portable and full verification | Freeze the qualified claim set, parent bundle, allowed updates, controls and reserved rosters. Open each once. Preserve negative outcomes. |

Build the no-motion parts of work packages 0–1 and the synthetic transaction tests in package 6 first. Capacity failure blocks the affected live stage only. Develop independent components while gates are pending. Before the first integrated autonomous trial prove that each scored option can reach its compatible decoder without an assigned choice. Keep the first scheduled execution even if it fails. Release a synchronized video of the first scheduled run, first failure or abstention if present, and first verified blind repair if achieved. Include native images, model crops, predicted alternatives, decisions, exact target, bounded command, readback, sensor outcome and separately marked post-lock grade.

**Definition of complete.** A release must show which code actually ran, which learned prediction changed the decision, which alternative lost on fresh assignments, which old wins were preserved and who selected any repair. Every claim must resolve to signed records. Missing answers remain explicit blockers. The final report leads with the weakest unresolved link in the main claim alongside the strongest supported result.
