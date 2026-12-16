# ReviseWAM 2.2.6 · Offline implementation and evidence

16 December 2026 · [Amended plan](../../REVISEWAM_2_2_6_IMPLEMENTATION_PLAN.md) · [Registered scope](../../plans/revision-v226-offline.json) · [Inspect every grasp decision](replay.html)

**Autonomous repair remains unproven.** The strongest new finding concerns the model's ability to tell what went wrong. The inherited neural scorer changed its preferred grasp across camera captures of three of eight identical nominal setups. In a controlled replay, changing only the fixture response changed 18 of 96 choices. Changing only the pickup forecast changed two. A failure at the end of the task would give the system little basis to blame the grip forecast alone.

The offline build preserved BC05 GRASP and CARRY, P1 PLACE, the original handoff and the frozen visual reviewer. There were **zero new executions, zero fits on robot data, zero promotions and no opening of Phase E**. The only gradient updates used generated software fixtures. The historical physical verifier ran separately. No simulator measurements or grades entered the training, replay decisions, diagnostics of candidate choice, repair selection or admission calculations.

## What ran

| Claim | Verdict | Evidence and limit |
|---|---|---|
| Execution | NOT RUN | From 32 recorded initial observations, the restricted neural forecaster chose a grasp, supplied its exact offset and height to the isolated learned GRASP actor and received a verified first-command **mock** readback. No actuator, motion or downstream task was observed in this test. |
| RQ2 grasp | INCONCLUSIVE | A different forecast can change the neural winner. The strongest observed instability came through the fixture response. None of the alternative selections has a fresh physical outcome. |
| RQ2 routing | INCONCLUSIVE | The two original early switches in the historical matched arm survived both the preference-only control and replacement of both option-specific branch and leaf values. There is no interrupted-start or cold-entry comparison here. |
| RQ1 discovery | BLOCKED | The old-code control recovered the same gain on the synthetic fixture. No new downstream task was opened. |
| RQ3 autonomous revision | BLOCKED | The software chose different repairs on synthetic streams, withheld unsupported updates and rolled back corrupt or interrupted commits. No blind operational repair or retention result exists. |
| M2, M4 and Phase E | OPEN / BLOCKED / SEALED | No new skill qualification, powered blind campaign or confirmation. Earlier failed gates stand. |

### Historical comparison and exact inputs

The [provenance audit](provenance.json) authenticated 26 linked allocation and source records for 1,936 assignments and 129 parent IDs. That verifies the checked identities and roles. It leaves general training lineage unestablished. The 2.2.5 bank has 28 rack-free pickups from four parents, 56 measured-entry opening/withdrawal records from four parents and 42 factual route examples from three parents. A separate 42-pickup archive is limited to three staged free parents. Measured alternative outcomes cannot be inferred from route examples. Historical assessment rows remain unavailable for fitting, calibration and model choice.

The [2.2.5B comparison](../revision-v225-20261215/matched/README.md) remains a retrieval baseline. The separate historical verifier confirmed 8/8 matched, 7/8 direct, 4/8 parent and 0/8 circular shift. The single direct loss shared the same selected grasp. These grades belong only to those original executions.

[Reconstruction](shortcut_replay.json) matched all archived winners with a maximum absolute score discrepancy of 5.97 × 10⁻⁸ or less. Across 32 views, equal weights within command retained 32 choices, RGB-only matching retained 31 and the four-dimensional reader without wrist-pixel matching retained 32. Raw wrist matching recovered 28/28 exact preparation commands. The three readers recovered 19, 20 and 21. With support, survival, preference and payoff held fixed, the smallest certified winner margins over **all** within-command mixtures were +0.16180 for IO and +0.10358 for OI. The old panel could not establish the value of that forecast. The circular shift puts mass outside admitted support.

### Sensor path, learned actor and decision stability

- [Camera and controller replay](control_replay.json) preserved localization on 32/32 initial captures and all 224 historical goal encodings. A 100 × 100 orange station patch broke the old localizer on 32/32. Restricting localization before mixing pixels preserved all 32 probe dispatches. The camera probe uses a deterministic software ranker. CARRY and PLACE were checked separately on synthetic decoder inputs.
- [Frozen micro and macro predictions](effect_probe.json) reproduced all seven anchors for three seeds and six prediction variants on one archived exposure. Nine interior proposals, ordering, masking and single-candidate dispatch inputs were tested. The inherited timing estimator still uses a frozen kernel over A-fit features. No continuous region was authorized for execution.
- [Neural reset replay](reset.json) uses that restricted pickup path, frozen neural hold distributions and measured-image fixture encoder. Each member computes transport × expected opening × conditional withdrawal, multiplying the two conditional factors **inside** the hold expectation. The three member values are averaged. Transport was constant at 0.9 for the seven anchors. There is no raw wrist lookup, alternate ranking head or seat estimate in this calculation. It is a diagnostic assembled from frozen components with no qualified continuation.
- The neural choice was (−12, 13) mm on 29/32 captures. It chose (0, 13), (+12, 13) and (+32, 13) once each. On 26 views the largest predicted release score was below 0.004. The median top-two margin was 1.05 × 10⁻⁶. Uniform probabilities tie all actions in this model and change three choices under the canonical tie rule. Substituting only the first 12 prediction features changed zero choices for direct, blind and fast, and one each for slow and hidden. Remaining features still contain action and visual information. These are partial substitutions.
- [Routing replay](route_probe.json) found 117 CARRY versus PLACE decisions in the historical 32 attempts. Among the eight matched attempts there were 26 such decisions, 24 continuations and two early switches. Replacing both branch and leaf values changed zero of those 26 winners. A component can be read without determining a particular decision. [Two-option backup tests](planner.json) exercise a true CARRY to PLACE choice reversal in software.

### Fixture sensitivity

The [paired analysis](stability.json) and [feature analysis](fixture_probe.json) are exploratory diagnostics run after locking the reset predictions. Four parents × two original Candidate B layouts × four archived observations give 32 inputs and eight setups. For each observation we held the pickup forecast fixed and substituted the other three captures' response inputs. We also exchanged only the pickup path. All 32 nominal conditional payoff tensors and final scores were reconstructed exactly. The 96 directed comparisons share parents. They are not independent trials.

| Input replaced | Same setup, 96 directed comparisons | Opposite layout on same parent, 128 directed comparisons |
|---|---:|---:|
| Pickup forecast only | 2 | 6 |
| Whole fixture response only | 18 | 20 |
| Local fixture RGB only | 0 | 0 |
| Fixture DINOv2 tokens only | 17 | 20 |

Within the same setup the top release score differed by as much as 0.895 between captures. Matching the nominal reset does not guarantee identical rendered pixels or physical state. Mixing branches can leave their joint data distribution. The result localizes sensitivity in **this fitted scorer** and cannot establish a defect in DINOv2 generally. The system never used these comparisons to pick a model, adjust a threshold or choose a new task.

## Revision mechanisms tested separately

**Exposure and action choice.** [Ten synthetic streams and twelve round outcomes](rehearsal.json) exercise separate clocks for availability, transport, forecast, opening, withdrawal, seating, representation and execution. Six eligible severe seating errors crossed the synthetic threshold on assignment 6, 7 with an initial skip, and 18 with a twelve-assignment gap. On selective missingness only availability crossed, with two eligible seating observations on 23 assignments. Eight draws made after prediction locks produced one lock and two observed losses on one synthetic parent. These tests establish clock behavior only. They provide no real false-alarm rate or latency guarantee.

The [exploration rule](probes.json) compares the expected best supported next action after observing a binary sensor event with the present best action. It subtracts a regret cost. It requires an alarm, declared coverage gap, signed future pickup allocation and a positive probability floor on every jointly supported alternative. The unit tests retain charges after interruption and reject altered sampling rules, unsupported attempts, unresolved prior attempts and reused parents. This rule has no live request path in the offline release.

**Scoped training.** [Five neural fits](repair_fit.json) use signed artificial operational packets, with eight assignments per arm, without changing the frozen parent. FORECAST changes the existing-code distribution. SCORE updates the response. FIXTURE can also update the fixture encoder. EXTEND trains the extra reader and residual coefficients. DYNAMICS fits the scoped command transition. These tests preserve each original lane, masked outcomes and frozen weights. The release-only EXTEND fit could not export its hand reader. No fit is an admitted child.

**Retrospective test.** A separate [synthetic discovery rehearsal](discovery_probe.json) used disposable test keys and artificial blind calls to exercise the export gate and reread. It kept 64 basis, 48 training and 24 held-out assignments separate. Of 24 held-out rows on 12 parents, 21 had usable measured and supported targets. The old-detail control matched all 21 labels and the same 0.005884 conditional improvement. [Crossed-payoff controls](attribution.json) distinguish a choice reversal explained entirely by reweighting original payoffs from an additional effect of a new payoff. Discovery receives no credit for the first case.

**Transactions.** The round rehearsal uses scalar synthetic predictors and disposable stores. It tests the actual budget, competition, selection, verification and atomic storage logic **separately** from the neural fits. SCORE and DYNAMICS won different toy streams. Each completed demonstration charged 7 monitoring, 120 practice, 1,344 SELECT and 360 VERIFY assignments. Missing EXTEND, an unchanged child, stale dependencies and inadequate exposure retained the parent. Lost protected wins, missing coverage or no useful gain also retained it. Corruption and interruption triggered rollback. No real bundle was written. A production connection from neural fits through dependency rebuilds and calibration to qualified physical panels is still required.

## Gates for the next experiment

1. **Obtain independent measurements.** The [readiness check](readiness.json) verified the frozen reviewer identity. Neither free nor flat2 with no pickup stop has the required blind certificate for this setup. Before either challenge, secure an independent anonymous RGB grading service, lock distinct credentials and predeclare 24 disjoint parents per family with paired isolated and live images. Preserve unknowns, raw false calls, clear geometric misses at multiple offsets, similar gripper poses and fine-height contrasts. Lock reviewer calls before revealing references. The host validates each family, original handoff, all seven intents, both racks, protected wins and skill controls separately. Historical scores cannot substitute for these references.
2. **Reserve storage and sign the role books.** The [resource calculation](role_budget.json) estimates 34.68 GiB for D1 and 19.81 GiB for D2, before 15 GB of required free space, isolated references, peaks, reports or copies. The project volume had about 33 GiB free on 16 December. An alternate volume would need verified durability, space, access controls and a registered output root. No reservation has been issued.
3. **Establish a physical choice.** Run D1 only after the preceding eligibility checks. The 224 assignments compare free and flat2 without a pickup stop on unmodified IO/OI racks and all seven intents. Run the independent 128-assignment D2 only for the preregistered covered contrast. The [synthetic screen](opportunity.json) rejected constant, fixture-only, four-cell, disjoint-parent and height-only table explanations. Only the matched positive fixture passed both panels. No physical screen has run. There is no permission to search fixtures on an adverse result.
4. **Advance only on independent evidence.** For a supported task, train with the correct acquisition roles. Measure same-condition stability and meaningful between-condition discrimination on new development observations, including matched RGB and token-path controls. Keep all arms and families. Then compare the WAM against direct, retrieval, simpler forecasts and routing controls on fresh assignments. Test retrospective revision with old-detail and no-reread controls. Do not open M4 until the full repair study is powered.

### What 85% would require

[The geometry audit](capacity_witness.json) constructed 343 mutually separated positions and checked all 58,653 pairs against the spacing rule, with 1,256 historical exclusions. The stronger packing argument leaves at most 495 additional positions under the current sampler. Separation does not imply independent evidence. No positions were claimed.

Under the plan's illustrative 25% rescue, 10% loss and 65% tie assumption, the fixed admission rule needs at least 944 parents to reach 85% joint **gain-test power**. This comprises 408 changed and 125 protected in SELECT, then 317 changed and 94 protected in VERIFY. That is 4,020 executions and about 622 GiB before supporting work. Even a 5% loss assumption requires 557 parents. With 495 parents and 10% losses the best fixed allocation gives 8.26%. Reserving just 48 optical and eight D-panel parents leaves at most 439, for 3.27% under the same assumptions. With 439 and 25% rescues, losses would have to be approximately 2.20% or less to reach 85% in this optimistic calculation.

This concerns a single useful fixed challenger, complete independent pairs, no competing winner, every protected KEEP assignment a win and no protected losses. It excludes selection competition, monitor performance, ordinary execution variability, support, missingness and successful deployment. It supplies no probability of discovery, task reliability or publication. Keep the admission rule intact. Revisit power with legitimate development estimates and a separately qualified population if necessary.

## Reproduction

[The code](../../training/revision_v226/) and [independent checker](../../handoff/check_v226.py) preserve the historical packages. From the project root run the following checks in the lab environment.

```bash
python -B handoff/check_v226.py
python -B handoff/check_v226.py --full
python -B -m pytest -q -p no:cacheprovider --import-mode=importlib \
  training/revision_v226/tests \
  training/revision_v22/tests/test_{competition,discovery,monitor,monitor_lock,opportunity,planning,qualification,registry,retrospect,revision,staged_monitor}.py \
  training/revision_v225/tests training/revision_v225b/tests
```

The combined test selection passed 187 tests. The default checker verifies the [offline integrity manifest](manifest.json), authority pins, inventory, all 96 journal chains, goal bytes, raw-command digests, mock register targets and neural score arithmetic. The manifest uses a dedicated offline integrity key. It grants no trial, grading or deployment authority. Retain the original checker or independently pin its hash.

The full check additionally replays the 18 reports in isolated fresh processes and compares canonical bytes. Monotonic journal timestamps vary and each journal is independently validated. It requires the original ignored native captures, signed assignment histories, actors, frozen weights and local DINOv2 cache. A replay without these assets cannot verify the underlying sensors. The earlier post-lock historical check is separate and runs with `python -B handoff/check_v225b.py --full`. No new simulation video exists.
