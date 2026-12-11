# Implementation handoff — learn when a guide changes the winning hold

**First deliverable:** produce a physical reversal on the right side of adjustable Fixture A. Use two prepared holds, −12 mm and +12 mm. Keep the lip fixed while comparing guide settings. Confirm from terminal RGB that one setting seats only the negative hold and the other seats only the positive hold. Stop after qualification if the physical result cannot be reproduced.

**Second deliverable, conditional on the first:** determine whether the existing seating model learns that reversal from additional placement practice. Start with the observed arrival grip. Test pre-pickup grasp selection only after observed-grip ranking works.

All counts, seeds, geometry grids and acceptance thresholds below are proposed engineering choices for this experiment. Freeze them before looking at the new outcomes. The document is an implementation plan. The new experiments have not been run.

## 1. Start here

Run from `/media/rae/Fuwei/TheOneWAM`. Use `/home/rae/miniconda3/envs/lab/bin/python`. Set `PYTHONPATH` to the project root, `OMP_NUM_THREADS=1`, and `OPENBLAS_NUM_THREADS=1`. Use at most two Isaac Sim processes. Give concurrent processes separate sessions and log files.

| Existing source, relative to the project root | Use |
|---|---|
| `outputs/full-pool-collection-v2/adjustable.py` | Guide, lip and collider setup. Its current `move(lip_mm, guide_mm)` moves both ends symmetrically. |
| `outputs/full-pool-collection-v2/collect.py` | Fixture A prepared-hold, carry, place, withdraw and capture loop. |
| `outputs/full-pool-collection-v2/{plan,verify,startup_verify,review}.py` | Manifest format, sensor checks, shuffled RGB review and label publication. The planner and verifier contain fixed v1 grids, paths and counts. Adapt these explicitly. |
| `outputs/pool-b-fixture-a-v1/{manifest.json,groups.json,verification.json}` | Frozen skill hashes, camera settings, original downstream practice data and published split. |
| `outputs/wm-full-v1/seed_{0,1,2}/bundle.pt` | Three original checkpoints. Check hashes against `checkpoint_verification.json`. |
| `training/world_model/{dataset,models,train,eval_transfer}.py` | Exact image preprocessing, module definitions, original losses and frozen inference. |
| `outputs/mini-pilot-v2/grip_ranking_check/run_check.py` | Example of holding wrist inputs fixed while changing the nest image. Its fold selection and hard-coded mini-pilot counts are specific to the old data. |
| `outputs/sealed-transfer-v1/REPORT.md` | Historical result. C already informed this design. Reserve a new fixture for any future unseen-transfer claim. |

Put new code in `training/guide_reversal/` and new outputs in `outputs/guide-reversal-v1/`. Use distinct subdirectories `qualification/`, `confirmation/`, `practice/`, `models/`, and `results/`. Read the listed collection sources as references. Keep prior datasets, seals, skill files and checkpoints intact. Check relative path resolution after moving code; the current collectors derive paths from their own location.

## 2. Implement and test the fixture adapter

1. Add a development adapter with the interface `move(lip_x_mm, negative_guide_abs_mm, positive_guide_abs_mm)`. Inputs are millimetres. Convert to metres once at the scene boundary.
2. Place **both** `GuideFarL/R` pieces at local x = **minus** the negative-end magnitude. Place **both** `GuideNearL/R` pieces at local x = **plus** the positive-end magnitude. The L/R suffix identifies the flank within an end. It does not identify the end to move.
3. Apply the identical commanded transform to each collider and its visible geometry. Preserve y, z, guide size, lip dimensions, steel finish, key, seat, tab, camera calibration and motor parameters from Fixture A. Use the right rack and the original rack preparation routine throughout this experiment.
4. Use the rack's preparation command to create each hold. The only measured inputs to control and learning are RGB and joint/finger encoders, plus public commands for control. Numeric preparation offset, guide coordinates, session ID and condition names belong in bookkeeping. Never substitute a preparation command for an observed grip.
5. Build a dry-run manifest before launching Isaac. Include every job, its opaque trial ID, geometry, hold recipe, reset jitter, session, split, randomized order and source hashes. Hash the manifest. A session never spans two splits. Give every trial a unique ID. Resume a completed trial by validating its receipt; preserve any partial attempt and record a linked retry.
6. Run a capture smoke check at the four guide settings in step 3 below, at one fixed lip. Use the production warm-up of 6 startup physics ticks, 30 startup renders and 8 reset renders. Inspect the **actual 128 × 128 nest input** and a marked copy for review. When changing one end, verify the requested end moves, its opposite end and the lip stay put, and the guide remains visible. Compare endpoint positions against repeat-capture variation. Save both original images. Verify fresh-process startup and a subsequent reset. Also check that equal magnitudes reproduce the existing symmetric layout. A failed smoke check is a collector fault; fix it before counting any qualification attempts.

**Minimum automated checks:** signed coordinates for an asymmetric example; symmetric compatibility; image/physical pose commands share one transform; exact count and unique IDs per manifest; identical jitter across each matched block; no train/dev/test overlap; strict loader allowlist; a toy reversal score of one for the correct ordering and zero for a tie or an unchanged ordering.

## 3. Qualification — 32 placements

Use `(n,p)` to denote absolute guide magnitudes at the negative and positive ends. For this stage use the following grid.

| Setting | n (mm) | p (mm) | Purpose |
|---|---:|---:|---|
| OO | 35 | 35 | Both ends outward |
| IO | 24 | 35 | Move the negative end inward |
| OI | 35 | 24 | Move the positive end inward |
| II | 24 | 24 | Both ends inward |

Cross **2 lip centers** (+32, +24 mm) × **4 settings** × **2 hold recipes** (−12, +12 mm) × **2 fresh reset blocks** = **32 attempts**. Use seed 421701. Generate a fresh pickup jitter per reset block within the previous rack bounds (x ±1 mm, y ±1.5 mm, yaw ±2.5°). Reuse that same jitter across all cells in its block. Shuffle execution order. Use a new simulator session per reset block.

For every attempt:

1. Capture the empty requested-nest crop before moving the arm. Execute preparation and carry. Record actual arrival wrist RGB and four consecutive encoder ticks. Store all attempted transports, including failures.
2. Execute the frozen PLACE routine on arrivals. After withdrawal and **45 settle ticks**, save the far-end and workspace RGB in the scoring directory. Use the established review rubric: flush within guides and stops is seated; retained, dropped, backwards or perched is missed; an unreadable outcome is unknown. Review shuffled terminal images with method, command and geometry labels hidden. Publish labels before joining with the job manifest. Retain all failures and unknowns. Log transport failures separately from placement failures.
3. Review same-recipe arrival wrist images across settings to confirm comparable jaw/tab placement. Show them side by side with the finger history. Use the existing RGB-derived hold estimate as an audit aid only. For the two settings being compared, require the same recipe’s estimates to differ by at most 3 mm. Mark a visibly shifted or unreadable hold, a missing estimate, or a failed arrival as ineligible to demonstrate a guide-induced reversal. It still appears in the totals. Make the comparability decision without the seating label.

For each reset and geometry, write the ordered label pair **(−12 outcome, +12 outcome)**. A physical reversal needs exactly **(seated, missed)** at one geometry and **(missed, seated)** at the other, at the same lip and reset with comparable arrivals. Both-seated, both-missed and unknown-containing pairs cannot establish a strict reversal.

**Select the confirmation pair deterministically.** Require the same direction on both qualification resets. Prefer a one-end change in this order: OO–IO, OO–OI, IO–II, OI–II. If none qualify, allow IO–OI, and explicitly call this a **two-end redistribution**; OO and II are its controls. Within the same comparison type/order, prefer the +32 mm lip, then +24 mm. Record all 32 outcomes, the chosen lip, both setting names, which hold wins at each, and the selection rule. If no pair qualifies, publish the full grid and stop before training. Do not keep shifting the fixture until an example passes.

## 4. Independent physical confirmation — 16 placements

Freeze the selected pair and predicted direction. Use seed 421702 and **four fresh reset blocks** × **two selected settings** × **two holds**. Apply the same matching and blind review. Pass if at least **three of four complete blocks** reproduce the strict physical reversal in the prespecified direction. Report all four in the denominator. If it fails, stop and identify the observed cause where possible (unmatched arrival, unreadable seating, both grasp choices failing, or failure to reproduce the reversal).

Run all three original frozen checkpoints on these observations using the ranking procedure in step 6. Record this baseline before fitting anything. Qualification and confirmation trials are excluded from every optimizer and checkpoint-selection set.

## 5. Collect downstream practice — 192 placements, conditional on confirmation

Keep the confirmed lip fixed. For each row below, instantiate **all four** named settings by replacing I and O with the listed magnitudes. For example, with I=26 and O=33, IO means `(26,33)`. Both holds and all settings occur in each reset block. Generate each split's manifests before collecting any labels.

| Split | (I,O) magnitude sets in mm | Fresh reset blocks | Attempts |
|---|---|---:|---:|
| Train, seed 421703 | (24,35) and (26,33) | 8 | 128 |
| Development, seed 421704 | (25,34) | 4 | 32 |
| Locked Fixture A geometry check, seed 421705 | (27,32) | 4 | 32 |

Use new sessions, jitters and trial IDs throughout. Verify exact geometry tuples in development and the locked check are disjoint from each other and from **all** original and new training geometry tuples at the chosen lip. Verify session, group and trial disjointness separately. Keep the locked A check sealed through checkpoint selection. This is a held-out combination on a known fixture family. A future unseen fixture is a separate test.

Keep the production Pool B public schema. Store guide settings/recipe and rank-pair indexes in a separate manifest for splitting, pairing and scoring. The model sees only the nest crop, hand-focused wrist RGB and measured finger history. Terminal views are used for blind labels. Report intended and observed counts, readable labels, comparable holds, geometry visibility and failures per cell. Never replace a failed physical trial with a passing one. An absence of physical reversals on held-out combinations is itself a result.

## 6. Implement the primary metric before fitting

A scoring unit is **one reset block at one lip**, using the two setting names selected in qualification. Let X be the setting in which qualification favored −12, and Y the one that favored +12. For a checkpoint, compute the following twice: once using both hold observations from X and once using both from Y.

1. Encode the two arrival observations with `R`: one code for each hold. Keep those same two codes when scoring X and Y.
2. At X, score each code against the **same** empty nest crop. Repeat for Y. If there are two nest captures per setting, use each for both codes and average the two probabilities per hold.
3. Compute `margin_X = P(seat | negative hold, X) − P(seat | positive hold, X)` and `margin_Y = P(seat | positive hold, Y) − P(seat | negative hold, Y)`. The checkpoint reproduces the specified reversal if both margins exceed 1e−7 for **both wrist-source settings**. Count one result per reset. Ties fail. This observed-hold diagnostic uses seating scores alone.
4. Publish raw margins, the actual four physical labels, and matching/arrival status. For the primary count a block must show both the prescribed physical reversal and the model reversal. Report that count over **all scheduled blocks**, plus the number of physical reversals and accuracy conditional on eligible physical reversals. Also report per-branch AUROC, balanced accuracy, class counts and model ordering for all four geometry settings. Handle single-class AUROC as undefined.

## 7. Train the smallest repair first

1. Use seed-matched original bundles for seeds 0, 1 and 2. For each seed **freeze E, both F transitions, R, and G**. Start V and Q from that seed's checkpoint. Keep the default `Q(c,v)` with the base-latent input disabled. This preserves the grip-code coordinates that the existing G predicts. Reinitializing or retraining R would require training a matching G again.
2. Train only V and Q with seating BCE on the **original published Pool B train split plus the new train split**. Use ordinary blind seat labels. Skip unknown labels in BCE and report how many. Use the original wrist/nest preprocessing. Keep the frozen reader in evaluation mode, under no-grad. New split handling must preserve the original `groups.json` membership. The stock full-training CLI creates fresh modules and is unsuitable for this warm start.
3. For a reproducible first arm, use AdamW, learning rate 0.0003, weight decay 0.0001, batch size 16, 300 updates. Each batch samples 8 original and 8 new training placements uniformly with replacement from their readable labels. Keep the existing nest photometric augmentation; apply it once. Validate unaugmented at steps 0, 50, 100, 150, 200, 250 and 300. Save the best by new-development block reversal count, then lower mean Brier score across the original and new development sets (equal weight per set), then earlier step. Use the same rule and draws for matched trainable controls.
4. Evaluate three controls: the unchanged original checkpoint; a separately trained nest-only scorer with the grip input fixed to zero and the same V/Q initialization and budget; and the same V/Q warm start on original Pool B train only (16 original draws per update). The last control distinguishes additional training time from exposure to guide reversals.
5. Before opening the locked check, inspect the four development blocks. If fewer than three actually exhibit the prescribed physical reversal, report **insufficient physical support** and stop. Otherwise advance the existing V/Q repair if at least two of three seeds correctly reverse on at least three of four blocks. Report original Pool B development scores alongside the new scores to expose loss of earlier capabilities. If the original checkpoint already passes, record that fact and compare the gain directly. Never describe a tie as a repair.
6. If physical support passes but the V/Q repair fails, try **one** spatial readout on the same splits. Keep R frozen. Reuse the spatial feature map from the existing nest CNN; retain a 4 × 4 grid of features, project each cell to 32 features, append its normalized x/y coordinates and the 4-D grip code, then use a shared cell MLP (38→32→16, SiLU between layers). Flatten the 16 ordered cell outputs and apply a 256→64→1 seating head with SiLU. Initialize reusable CNN layers from the original seed and new layers from that seed's RNG. Train the fixture CNN and new head with the same data, optimizer and validation rule. Report parameter count. This comparison tests whether retaining local position helps; a gain alone does not establish that a particular guide caused a prediction. If this arm also fails on development, stop before the locked check.
7. Select the architecture on development, keep all three seeds, seal weights and score the locked A combinations once. Use the same physical-support and model thresholds as development. Publish all counts even if the gate fails. Keep a failed locked check as a finished result.

## 8. Only after a locked A pass

The result to this point concerns **observed arrival holds**. To test actual pre-pickup decisions, precommit a fresh matched end-to-end A run with all three commands (−12, +12, +32 mm), free/close/far pickup on the right, both selected setting names instantiated with the locked A magnitudes (27,32) at the fixed lip, and two new jittered resets: **12 scenes, 36 branches**. Freeze the successful V/Q, its original seed-matched R/G and transport model. Seal all choices from the common start before executing branches. Reuse the published decision score `P(lift) × P(arrival) × P(seat)`. Blind-score first-pass seats against the original model, best constant grasp and best executed branch. For each failed scene, compare observed arrival, observed lift plus imagined carry, and pre-pickup prediction. Reopen G development only if observed grip ranks correctly and the forecast loses that ordering. For a new transfer claim, precommit a fresh fixture after development and evaluate the matched direct ranker and joint-fine-tuning controls with the same available training data.

## 9. Required handback and stopping rules

Write `results/REPORT.md`, trial-level scores, anonymous label-review receipts, manifests/splits, code/checkpoint hashes, and the exact commands used. Report the last completed stage, scheduled/attempted/arrived/readable counts, physical reversals, and model reversals per seed. Give denominators in **independent reset blocks**; repeated crops, wrist sources and model seeds do not add physical evidence. For a stopped run, include its full table and the specific failed gate. A valid negative result completes that stage.

**Implementation order** adapter and manifest tests → smoke captures → 32 qualification placements and blind labels → 16 confirmation placements → unchanged-checkpoint baseline → conditional practice, training and locked A check → conditional pre-pickup evaluation. Do not launch later stages in parallel with an unresolved gate.
