# ReviseWAM 2.2.6 · Integrated development evidence

16 December 2026 · [Integration plan](../../REVISEWAM_2_2_6_INTEGRATION_PLAN.md) · [Amended plan](../../REVISEWAM_2_2_6_IMPLEMENTATION_PLAN.md) · [Implementation](../../training/revision_v226_integration/) · [Original evidence](../revision-v226-20261216/README.md)

**The prototype connects the three changes in a software rehearsal. It has no verified autonomous repair.** The strongest practical finding is that changing spatial pooling disturbed the existing release scores much more than changing the keys used by attention. The separate I-02 candidate preserves the inherited model's output at initialization on generated inputs. Its stability on fresh camera captures remains unknown.

| Evidence | What ran | What it can establish |
|---|---|---|
| Frozen B sensors | 56 old fit-role station images, four parents, three frozen model members, four hold representatives | Sensitivity of an inherited conditional release path to one pixel transformation |
| Frozen route sensors | 42 old fit-role initial views on three parents, seven supported grasps, 42 isolated actor proposals and mock writes | Exact goal and command plumbing. No new motion, seating outcome or gain over a baseline |
| Artificial action study | 24 matched fits with three seeds, four penalty settings and two action conditions | Code paths for causal prediction and removal of current action information |
| Artificial repair study | One injected discrepancy, five neural repair fits, archived hand rereading and 12 two-option comparisons | Masking, dependency invalidation, location of the revision in the calculation and reasons to withhold an update |
| Physical RQ1, RQ2 and RQ3 | No new executions or task-data optimization | All behavioral claims remain open. The sealed Phase E data remain untouched. |

The [registration](../../plans/revision-v226-integration-offline.json) binds the original actors, preprocessing dependencies, roles and budgets. An [additional record](../../plans/revision-v226-integration-audit.json) covers the post-hoc decomposition and the synthetic leaf. No simulator state, score, inspector-trained feedback, hidden condition or unexecuted outcome entered a fit, policy, stopping rule or repair. Only host-side checks see source identities. No role change, checkpoint selection, motor change or threshold update was made from these comparisons.

## 1 · Fixture tracking and the adverse result

The [addressable encoder](../../training/revision_v226_integration/fixture.py) extracts four learned regions, freezes an initial set of attention keys and updates visible contents. It keeps the native camera rectification and the inherited local RGB and DINOv2 branches. The old four-coordinate hand reader is frozen. A hand query reads the current contents through the cached keys. These are latent regions. A stable tensor address does not demonstrate correspondence with a physical rail or lip.

Each [original RGB observation](station.json) was compared to its own rectified image with four intensity units added to every channel, clipped to 255. Both visual paths were recomputed. Results below average absolute changes in predicted opening times conditional withdrawal over the same three members and four representatives. The 672 terms share four parents. There was no outcome target.

| Frozen computation | Mean absolute change |
|---|---:|
| Inherited keys and global patch pool | 0.000491499 |
| Replace only the keys | 0.000491569 |
| Replace only the global pool with a slot average | 0.006320689 |
| Both changes, locked keys | 0.006320888 |

The [crossed replay](diagnosis.json) reconstructed the original conditional outputs exactly. The converted path was about 12.9 times as sensitive in this test. Recomputing its keys gave 0.006320889. The large effect here is the input distribution of the pooled features. This result cannot identify the physical cause of any previous failed placement. Small changes can also reflect a saturated model. Useful discrimination on matched geometric changes is still required.

**Separate engineering correction.** [I-02](../../plans/revision-v226-integration-pooling.json) preserves the original global patch mean at initialization. Each patch is assigned soft weights across four regions, summing to one. A shared learnable scalar map gives each region a relative importance. With equal importance the weighted average reduces exactly to the old mean. The first address is the original slot value, while later values can change independently. The [candidate](../../training/revision_v226_integration/pooling.py) produced bit-identical first-view logits on 48/48 generated inputs across three frozen heads and retained the first keys across 24 generated pairs. Each regional weight path received a nonzero gradient. [No optimizer step or task capture](pooling.json) was used for I-02. The I-01 measurements above remain the original adverse result.

## 2 · Action prediction and dispatch

[The JEPA predictor](../../training/revision_v226_integration/belief.py) advances a 64-dimensional recurrent state. It separates uncentered station context from the dynamic regularization path. Predictions use the current state, public candidate description and predicted effects. The detached next observation is a target only. The blind control removes the current argument, skill and derived effects before prediction. Training sees one factual candidate per row. In the artificial experiment the two alternatives have paired generated descendants. No labels were imputed for unexecuted actions on the robot.

| Generated comparison | Mean directional cosine | Effective rank |
|---|---:|---:|
| Plain | 0.47836 | 13.784 |
| Temporally centered sliced penalty | 0.47869 | 13.786 |
| Supply penalty | 0.47843 | 13.785 |
| Both | 0.47868 | 13.787 |

[All 24 fits](learning.json) retained identical batches within seed. The blind variants produced identical predictions for paired actions. The numbers above use generated tensors and differently learned latent coordinates. They establish no comparative task benefit. The plain predictor was fixed in advance for the wiring test.

The [42 sensor replays](reset.json) use the restricted 2.2.6 pickup forecast and the converted addressable release scorer. They selected (−12, 13) mm 35 times, (0, 13) three times and (+12, 17) four times. The learned BC05 actor received the selected argument and produced the first command. Independent reconstruction checked the exact argument, input bytes, raw proposal, bounded target and mock register. Every [journal](journals/) retains the pre-command decision. The new JEPA runs [in shadow](stream.json) on the first four causal exposures. Its generated-data weights have no dispatch authority. There is no live CARRY or PLACE comparison in this experiment.

An initial seven-candidate calculation changed some predicted coordinates by 3.58 × 10⁻⁷ under row reversal. Evaluation now runs each candidate through an identical numerical path. The first implementation also had a 1.40 × 10⁻⁶ difference between streamed and batched history evaluation. Sequential frame updates now yield identical final states and exact reversal parity on all 42 histories and three frozen observation encoders. This is an offline check. End-to-end latency remains unqualified.

## 3 · Why no revision was applied

The [integration rehearsal](revision.json) used generated sensor records, disposable test credentials and the original artificial archive. A scripted sequence of misses opened the sensor monitor after six assigned exposures. This exercises the alarm interface. It gives no estimate of detection delay in operation.

FORECAST, SCORE, FIXTURE, EXTEND and DYNAMICS were fitted separately from the same sealed parent. The three placement candidates used exactly the same permitted suffixes. There were eight assignments per lane and 24 distinct practice charges, including three interruptions. This is a software-sized exercise. Each fit logged the parameters it changed and all invalidated dependencies. The [admission bridge](../../training/revision_v226_integration/admission.py) found incomplete rebuilds for all five arms before revealing held-out hand labels. The disposition was **INSUFFICIENT, KEEP**. The neural candidates never reached SELECT or VERIFY. This is distinct from the earlier [transaction-only rehearsal](../revision-v226-20261216/rehearsal.json) with scalar predictors.

A temporary test certificate let the isolated EXTEND diagnostic pass only a frozen hand mapping from placement practice to the pre-existing pickup archive. Old coordinates had to match byte for byte. The controls retained the original coarse forecast, no reread, restricted reread, within-command shuffling, equally fine old detail and the zero-residual scorer. The full scene-dependent update and the old-detail control gave identical labels on all 21 eligible rows out of 24 assigned and the same conditional gain of 0.005884. No added hand information was established.

The [two-transition calculation](../../training/revision_v226_integration/tree.py) uses hypothetical availability of CARRY and PLACE, a predicted successor as the next effect proxy and a leaf fitted on 32 separate generated groups. It uses the same hold distribution throughout each root's terminal branches. Real skill-specific successor effects and physical support calibration remain requirements. No actor was dispatched by this generated graph.

**A stronger check than observing zero switches.** The [range calculation](../../training/revision_v226_integration/leverage.py) tests the best possible reweighting of each supported hold subdivision. At fixed transition probabilities, timing, admission and continuation values, each child value is nondecreasing in the common terminal utility. Taking a maximum preserves that ordering. Therefore the per-cell minima and maxima remain attainable extrema through this particular two-step tree. If different descendants have different payoff laws or if a repair changes the transition model, a fresh analysis is required.

Two generated cases offered only one supported option. In the other ten, the original winner's minimum value remained above the rival's maximum. With these fixed factors even perfect reweighting could not reverse a choice. This finding applies only to the rehearsal. It provides no reason to drop any real repair competitor.

## Next permitted milestones

1. Secure disjoint, approved anonymous RGB references and the original handoff, frozen-policy, retention and calibration evidence on both no-stop families. The [previous readiness record](../revision-v226-20261216/readiness.json) remains valid. The fixed 24-parent challenge per family is separate from any training or tuning.
2. Obtain the signed rosters, storage and sensor qualification for the 224 D1 interventions on unmodified racks. D2 has 128 independent assignments conditional on the covered D1 contrast. No automatic transfer from Candidate B or reduction to a smaller winning subset is permitted.
3. Only after genuine decision opportunities exist, fit and test the model on its permitted roles. Compare equal-budget key and pool alternatives on fresh nuisance and geometry contrasts. Require action-sensitive physical interventions, full same-run command evidence, interrupted routing and old-win retention. Keep the continuous-band study distinct.
4. Preserve separate controlled RQ1 and operational RQ3 streams. RQ3 receives no new-fixture placement preload. Retain bilateral comparison, protected wins and blind assessment. The [capacity analysis](../revision-v226-20261216/role_budget.json) still puts the illustrative 85% joint gain requirement above the current reset budget. There is no publication-probability estimate.

## Verification

The [independent checker](../../handoff/check_v226_integration.py) verifies the signed artifact lists, original 2.2.6 seal, enrollment boundaries, score arithmetic, command chains, control inventory, negative results and missing-authority decisions. Its offline key certifies file integrity only. Keep a trusted copy of the checker. The full check requires the original ignored task sensor archives, pinned weights, DINOv2 cache and lab environment. Timestamped journals have different heads on rerun. Their decisions and receipts must reproduce independently.

The combined regression selection passed 204 tests. From the repository root in the lab environment use the following commands.

```bash
python -B handoff/check_v226_integration.py
python -B handoff/check_v226_integration.py --full
python -B -m pytest -q -p no:cacheprovider --import-mode=importlib \
  training/revision_v226_integration/tests training/revision_v226/tests \
  training/revision_v22/tests/test_{competition,discovery,monitor,monitor_lock,opportunity,planning,qualification,registry,retrospect,revision,staged_monitor}.py \
  training/revision_v225/tests training/revision_v225b/tests
```
