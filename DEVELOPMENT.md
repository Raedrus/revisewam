# TheOneWAM — Development Context & Research Ledger

This file is the single living context document for the world-model grasp-selection project in `/media/rae/Fuwei/TheOneWAM`. Read this before designing, editing, or running any new experiment, and update the ledger after each completed milestone.

---

## 1. Core Research Story & Thesis

A robot learns manipulation skills on an easy open tabletop (a **tray**), where fine grip details do not affect lift or transport. When deployed onto a tight receiving **rack**, placement begins to fail because of interactions between the held tab's pose in the fingers, pickup-induced slip, and fixture obstructions. Rather than re-learning pickup from scratch on the rack, the robot revises its world model from downstream placement failures and propagates what matters back to pre-pickup planning:

1. **Phase 1 — Tray (`Pool A`, rack-free):** Learn base 2-step `GRASP -> CARRY` dynamics (`E, F_grasp, F_carry`) on an open tabletop where all grasp candidates lift and arrive (`180/180`).
2. **Phase 2 — Rack (`Pool B`, pickup-free prepared holds):** Encounter placement misses on Fixture A; learn a compact arrival grip representation (`R`) and a fixture-conditioned seating scorer (`V, Q`) solely from blind terminal RGB outcomes and arrival wrist/finger observations.
3. **Phase 3 — Retroactive upstream revision (`Pool A` -> `G`):** Freeze `R` and retroactively relabel the old rack-free `Pool A` arrivals to train a 2-step pre-pickup grip forecaster `G`, allowing the robot to anticipate breakaway slip (e.g., against a close pickup stop) and choose a seating grasp **before touching the tab**.

### Current Scope & Status

- **Proven:** On simulated right-side **Fixture A** (`24/35 mm` `OI`/`IO` guide redistribution at `+32 mm` lip, plus original Fixture A lip configurations), the 3-phase `rvq-v3` repair (`R + V + Q` with extreme holds and prepared grasp-depth coverage, plus re-distilled `G`) clears every precommitted gate across **3/3 seeds**: **24/24** fresh sealed scenes (`4/4` in every `(setting, pickup_condition)` cell), `0.683–0.878` `OI close` margin, `0.772–0.835` `IO free/far` margin, and `0.024–0.027` 72-branch seat Brier (vs. `8/24` for original checkpoints and `13/24` for fixed `+12 mm`).
- **Not yet proven:**
  - Zero-shot generalization across unseen in-family fixture geometries (e.g., held-out guide spacings or Fixture B).
  - Failure-driven downstream revision on an out-of-family novel fixture (e.g., Fixture C) without touching `Pool A`.
  - Learned low-level `GRASP`, `CARRY`, and `PLACE` motor policies (currently scripted sensor-driven skills).
  - Transport-failure regimes (`Pool A` currently has 100% lift and arrival, so `p_lift * p_arr` is near-constant).
  - Real-robot / sim-to-real transfer.

---

## 2. Architecture & Strict Contracts

Neural modules are defined in [models.py](file:///media/rae/Fuwei/TheOneWAM/training/world_model/models.py) and preprocessing/dataset rules in [dataset.py](file:///media/rae/Fuwei/TheOneWAM/training/world_model/dataset.py) and [train.py](file:///media/rae/Fuwei/TheOneWAM/training/world_model/train.py).

### Modules
- **`BaseWorldModel` (`E, F_grasp, F_carry`):** `z_dim = 64` (SimNorm), `hidden_dim = 128`, `ws_enc`/`wr_enc` (`CoordConvStem`, `out_dim=48`). Predicts `z_lift`, `z_arr`, `logit_lift`, `logit_arr`, `tip_arr`, `gap_arr`. Trained strictly on `Pool A`.
- **`GripReader` (`R`):** `R(wr_hand_crop, finger_hist) -> c` (`c_dim = 4`), fusing `CoordConvStem(3, 48)` on the arrival hand-focused wrist crop with a `12 -> 24` MLP on the 4-tick finger history `[q_7, q_8, q_7 + q_8]`.
- **`FixtureEncoder` (`V`):** `V(nest_crop) -> v` (`v_dim = 32`), `CoordConvStem(3, 32)` + `LayerNorm` on the pre-pickup requested-nest RGB crop.
- **`SeatingScorer` (`Q`):** `Q(c, v) -> seating logit` (`use_base_z = False` in the published bundle config), combining `[c, v, c_p * v_p]` with a bilinear residual `sum(c_p * v_p) / sqrt(v_dim)`.
- **`GripTransitionAdapter` (`G`):** `G(ws_pickup, wr_start, q_start, z_0, z_lift, grasp_cmd, carry_goal) -> c_arr_hat`, trained strictly on `Pool A` by distilling `frozen R` targets (`arr_cos`, `mse`, plus `carry_from_obs_lift`).

### Inputs, Crops & Task Constants
- **Image size:** `IMG_SIZE = 128`.
- **Crops (`WRIST_HAND_CROP_FRAC`, `WRIST_START_CROP_FRAC`, `PICKUP_WS_CROP_FRAC`):**
  - `WRIST_HAND_CROP_FRAC = (0.30, 0.32, 0.70, 0.56)` (excludes rack/lip below `y = 0.58`).
  - `WRIST_START_CROP_FRAC = (0.15, 0.30, 0.85, 0.90)`.
  - `PICKUP_WS_CROP_FRAC = (260/1280, 260/960, 620/1280, 620/960)`.
- **Public commands & task constants:** `GRASP_SCALE_MM = 32.0`, `GOAL = [0.340, 0.115, 0.0]`, candidate commands `(-12, 12, 32)` mm, pickup stop gaps `{"free": None, "close": 0.8, "far": 40.0}` mm, breakaway slide `stroke_mm = 28.0`.
- **Primary pre-pickup policy score:** `P(lift) * P(arrival) * P(seat)` over candidate commands `(-12, 12, 32)` mm using the identical archived pre-pickup observation per scene.

### Zero-Leakage, Pool-Disjointness & Sealing Contracts
1. **Sensor-only inputs:** Models may ONLY read RGB crops (`start-workspace.png`, `start-wrist.png`, `prepickup-nest-crop.png`, `arrival-wrist.png`, `lift-wrist.png`), joint/finger encoders (`encoders.npz`), and public commands (`grasp_offset_mm / 32.0`, `carry_goal_pose`). NEVER pass `held_offset`, `top_y`, `depth_mm`, `grasp_z_m`, `stop_gap_mm`, `setting`, `guide_magnitudes_mm`, `audit_meta.json`, or terminal images to any neural network.
2. **Strict pool separation:**
   - `Pool A` is 100% fixture/rack-free (`E, F, G` only).
   - `Pool B` is 100% pickup/stop-free (`R, V, Q` only).
3. **Seal before execution:** Pre-pickup decisions (`decisions.json`) must be SHA-256 sealed (`decisions.sha256.json`) before any branch is simulated. Terminal outcomes must be scored strictly post-execution (never fed to models or controllers) using either the PhysX ground-truth evaluator ([terminal.py](file:///media/rae/Fuwei/TheOneWAM/training/fixture_seat_evaluation/terminal.py)) or blind RGB panel review ([review.py](file:///media/rae/Fuwei/TheOneWAM/outputs/full-pool-collection-v2/review.py)).

---

## 3. Experiment Ledger (Immutable Completed Runs)

| Run / Dataset | Scope & Data | Key Outcome | Artifact |
|---|---|---|---|
| **Original `Pool A` & `Pool B` + `wm-full-v1`** | `Pool A`: 180 trials (`144` train / `36` val). `Pool B`: 144 trials (`96` train / `48` dev; holds `-12/+12/+32`, lips `-12/8/16/24/32`). 3 seeds. | `Pool A`: **180/180** lifts & arrivals. `Pool B` dev AUROC `0.967–1.000`, Brier `0.015–0.076`. | [pool-a-v1/groups.json](file:///media/rae/Fuwei/TheOneWAM/outputs/pool-a-v1/groups.json) · [pool-b-fixture-a-v1/groups.json](file:///media/rae/Fuwei/TheOneWAM/outputs/pool-b-fixture-a-v1/groups.json) · [checkpoint_verification.json](file:///media/rae/Fuwei/TheOneWAM/outputs/wm-full-v1/checkpoint_verification.json) |
| **Sealed Fixture B & C transfer (`sealed-transfer-v1`)** | Zero-shot pre-pickup eval on unseen Fixtures B (`16` scenes) and C (`6` scenes). | Fixture B: **6, 7, 9 / 16** (AUROC `0.81–0.91`, oracle `11/16`). Fixture C: **0/6, 0/6, 0/6** (chosen `-12`, `+12` seated `6/6`; observed-grip AUROC `0.48–0.55`). Historical sealed baseline. | [sealed-transfer-v1/REPORT.md](file:///media/rae/Fuwei/TheOneWAM/outputs/sealed-transfer-v1/REPORT.md) |
| **Guide reversal (`guide-reversal-v1`)** | Fixture A right-side guide redistribution (`24/35` qual/confirm/train; `26/33` train; `25/34` dev; `27/32` locked). | `24/35 mm` at `+32 mm` lip confirmed (`3/4` confirm, `8/8` practice). Stopped at dev gate (`0/4` physical reversals at `25/34 mm`; `27/32` remains unopened). | [guide-reversal-v1/results/REPORT.md](file:///media/rae/Fuwei/TheOneWAM/outputs/guide-reversal-v1/results/REPORT.md) |
| **Known-geometry `V/Q` repair (`known-geometry-vq-v1`)** | Known `24/35 mm` `OI/IO`. Froze `R, G`; warm-started `V, Q` on `96` original + `64` `24/35` `-12/+12` trials. | Observed-hold locked reversals: **7/7, 7/7, 7/7** (vs `0/7` original). Pre-pickup: **6/12, 6/12, 10/12** (vs `8/12` fixed `+12 mm`, `5/12` original). | [known-geometry-vq-v1/results/REPORT.md](file:///media/rae/Fuwei/TheOneWAM/outputs/known-geometry-vq-v1/results/REPORT.md) |
| **Breakaway hold repair v1 (`breakaway-hold-repair-v1`)** | Stage 0 archived diagnosis (`36` branches) + Stage 1 8-trial smoke (`-34, +4, +8, +32 mm`). | **Stage 0 passed:** found missing `+32` in `24/35` `IO`, `R` collapsing `-25 mm` onto `-12 mm` on `OI close`, and `180/180` positive `Pool A` transport labels. **Stage 1 stopped:** `-34` & `+32` missed both `OI/IO`, while `+4/+8` seated both `OI/IO`, exposing the `dz ≈ -11.5 mm` close-stop depth shift. | [breakaway-hold-repair-v1/results/REPORT.md](file:///media/rae/Fuwei/TheOneWAM/outputs/breakaway-hold-repair-v1/results/REPORT.md) |
| **Breakaway hold repair v2 (`breakaway-hold-repair-v2`)** | 4-hold repair (`-34, -12, +12, +32`; `192` Pool B train). Joint `R+V+Q` + VICReg + re-distilled `G`; 24-scene sealed eval. | Reached **24/24, 24/24, 24/24** seats (vs `12/24, 12/24, 20/24` `prev-vq`, `15/24` `+12 mm`, `20/24, 24/24, 24/24` `vq-expanded`). **Failed Stage 5 margin gate:** `OI close` median margins `0.004, 0.866, 0.012` due to `close +32 mm` (`top_y ≈ 365 px`, `dz ≈ -11.5 mm`). | [breakaway-hold-repair-v2/results/REPORT.md](file:///media/rae/Fuwei/TheOneWAM/outputs/breakaway-hold-repair-v2/results/REPORT.md) |
| **Breakaway hold repair v3 (`breakaway-hold-repair-v3`)** | Added prepared grasp-depth coverage (`z = 17.5 mm`, mean `dz = -11.11 mm`; `224` Pool B train). Joint `R+V+Q` + re-distilled `G`; 24-scene sealed eval. | **Passed all gates (3/3 seeds):** **24/24, 24/24, 24/24** (`4/4` all 6 cells); `OI close` margins **0.878, 0.870, 0.683**; `IO free/far` margins `0.772–0.835`; 72-branch seat Brier **0.024–0.027**; `old_dev_brier = 0.0003–0.0088`; `Pool A` `G` `arr_cos = 0.9980–0.9986`; `vq-v3-frozen-r` failed Seed 0 (`0.155`); **27 tests passed**. | [breakaway-hold-repair-v3/results/REPORT.md](file:///media/rae/Fuwei/TheOneWAM/outputs/breakaway-hold-repair-v3/results/REPORT.md) |
| **v3 Decision Replay (`breakaway-hold-repair-v3-replay`)** | 3-chapter video replay & interactive viewer of `rvq-v3` Seed 0 (`OI close +12`, `OI close +32`, `IO close +32`). | Rendered 88 s replay video + viewer; caught a rare stochastic `partial_seat` perch on the third replay (`IO close +32`, arrived at `hold = 9.77 mm, dz = -11.05 mm`), exposing that `execute_place`'s release predicate (`min_tip_z <= 24 mm`) has no flush-tab check. | [TROUBLESHOOTING.md](file:///media/rae/Fuwei/TheOneWAM/outputs/breakaway-hold-repair-v3-replay/TROUBLESHOOTING.md) · [decision-replay.mp4](file:///media/rae/Fuwei/TheOneWAM/outputs/breakaway-hold-repair-v3-replay/decision-replay.mp4) |
| **PhysX Terminal GT Audit (`fixture-a-terminal-gt-audit`)** | Objective PhysX 8-vertex bottom-clearance evaluator (`terminal.py`) tested on 18 matched Fixture A executions (`sparse`, `sampled`, `video-1`, `video-2`). | `IO close +32` seated **4/4** (`0.000 mm` max vertex clearance) and `OI close +12` seated **2/2** (`0.000 mm`); catches `partial_seat` perches automatically; **7 regression tests passed**. Adopted as the standard terminal evaluator for new experiments (evaluator-only, never a model input). | [REPORT.md](file:///media/rae/Fuwei/TheOneWAM/outputs/fixture-a-terminal-gt-audit/REPORT.md) · [terminal.py](file:///media/rae/Fuwei/TheOneWAM/training/fixture_seat_evaluation/terminal.py) |

---

## 4. Operational Rules, Immutable Paths & Known Codebase Pitfalls

### Execution Environment
- **Interpreter:** `/home/rae/miniconda3/envs/lab/bin/python`
- **Required env vars:**
  ```bash
  PYTHONPATH=/media/rae/Fuwei/TheOneWAM OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
  ```
- **Isaac Sim concurrency:** Run at most **2 Isaac processes simultaneously**, guarded by `.isaac-0.lock` and `.isaac-1.lock` inside the active experiment's output directory. Worker subprocesses must flush `stdout`/`stderr` and exit via `os._exit(0)` (or `os._exit(1)` on exception).

### Immutable Directories & Files (Never Edit or Overwrite)
- Sealed datasets, checkpoints, and reports: `outputs/pool-a-v1/`, `outputs/pool-b-fixture-a-v1/`, `outputs/wm-full-v1/`, `outputs/sealed-transfer-v1/`, `outputs/guide-reversal-v1/`, `outputs/known-geometry-vq-v1/`, `outputs/breakaway-hold-repair-v1/`, `outputs/breakaway-hold-repair-v2/`, `outputs/breakaway-hold-repair-v3/`, `outputs/breakaway-hold-repair-v3-replay/`, `outputs/fixture-a-terminal-gt-audit/`.
- Hash-verified core code & plans: [rack_skills.py](file:///media/rae/Fuwei/TheOneWAM/training/rack_skills.py), [breakaway.py](file:///media/rae/Fuwei/TheOneWAM/outputs/mini-pilot-v2/breakaway.py), `training/world_model/`, `training/guide_reversal/`, `training/known_geometry_vq/`, `training/breakaway_hold_repair*/`, [fixture-guide-reversal.md](file:///media/rae/Fuwei/TheOneWAM/plans/fixture-guide-reversal.md), and [known-geometry-vq-repair.md](file:///media/rae/Fuwei/TheOneWAM/plans/known-geometry-vq-repair.md).
- Always put new experiment code in a fresh `training/<experiment>/` package and new outputs in `outputs/<experiment>/` (subclass/wrap existing runners instead of editing shared files in place).

### Known Codebase Pitfalls
1. **Wrong `review.py` import order:** Importing `prepickup_scene.py` adds `outputs/mini-pilot-v2/` to `sys.path`, shadowing the production reviewer in [outputs/full-pool-collection-v2/review.py](file:///media/rae/Fuwei/TheOneWAM/outputs/full-pool-collection-v2/review.py) with [outputs/mini-pilot-v2/review.py](file:///media/rae/Fuwei/TheOneWAM/outputs/mini-pilot-v2/review.py) (which lacks `.stage()`). Never import `prepickup_scene` in the same process that stages/publishes reviews; follow [pickup_review.py](file:///media/rae/Fuwei/TheOneWAM/training/known_geometry_vq/pickup_review.py) and assert `hasattr(pool_review, "stage")`.
2. **`collector.run()` hardcoded directory check:** [collector.py](file:///media/rae/Fuwei/TheOneWAM/training/guide_reversal/collector.py) rejects any directory not under `guide-reversal-v1`. Import `RackRunner`, `begin_attempt`, `check_start`, and `finish_attempt` directly instead of calling `collector.run()`.
3. **Never cache `R` codes when `R` is trainable:** When fitting `R` jointly with `V, Q`, call `reader(wr, fingers)` inside every training step (with fresh augmented crops).
4. **Always re-distill `G` on `Pool A` whenever `R` updates:** Changing `R` rotates/rescales the 4D hold latent space; pairing a new `R` with an old `G` silently breaks forecasts.
5. **`audit.py:read_seat` prim-path trap:** [audit.py](file:///media/rae/Fuwei/TheOneWAM/training/fixture_seat_evaluation/audit.py) reads `/World/AdjustableAVisual/Guide{end}L/Box`, which only exists on `AdjustableA`. On standard `RackScene` (Fixture B and Fixture C), read `/World/Fixture/Guide{end}L` and `/World/Fixture/Guide{end}R` instead.
6. **Maintain this ledger:** Keep `DEVELOPMENT.md` updated whenever a milestone completes or stops.

---

## 5. Roadmap (Ordered Next Steps)

1. **Milestone 0 — Visualization & GT evaluator (DONE):**
   - `rvq-v3` decision replay ([decision-replay.mp4](file:///media/rae/Fuwei/TheOneWAM/outputs/breakaway-hold-repair-v3-replay/decision-replay.mp4)) and PhysX GT terminal evaluator ([terminal.py](file:///media/rae/Fuwei/TheOneWAM/training/fixture_seat_evaluation/terminal.py)) are complete and verified.
2. **Milestone 1 — In-family zero-shot transfer (Option A — NEXT):**
   - **Step 1 (Fixture B zero-shot probe):** Run a zero-Isaac read-only diagnostic of `rvq-v3` on archived `sealed-transfer-v1/B` and `C`, followed by a fresh sealed 32-scene (`96`-branch) Fixture B evaluation scored with `terminal.py`.
   - **Step 2 (conditional on Step 1):** If `rvq-v3` does not clear the Fixture B zero-shot gate directly, expand `Pool B` across a multi-geometry Fixture A sweep (using the v3 4-hold + deep-grasp recipe), retrain `R+V+Q` + re-distill `G`, and re-evaluate zero-shot on fresh held-out Fixture A geometries + fresh Fixture B.
3. **Milestone 2 — Out-of-family failure-driven revision (Option B):**
   - Deploy the Milestone 1 model onto a genuinely novel obstruction (e.g., Fixture C), record the initial zero-shot failure ("before revision" baseline alongside zero-shot comparators), collect a small `Pool B` placement set on the new fixture (**zero new `Pool A` pickup data**), revise `V/Q` (keeping `E, F, R, G` frozen first; unfreezing `R` + re-distilling `G` on existing `Pool A` only if diagnostics implicate a new grip dimension), and verify both immediate recovery on the new fixture and retention on Fixtures A/B.
4. **Milestone 3 — Learned low-level skills (after Milestones 1–2):**
   - Replace the scripted skills in [rack_skills.py](file:///media/rae/Fuwei/TheOneWAM/training/rack_skills.py) and [breakaway.py](file:///media/rae/Fuwei/TheOneWAM/outputs/mini-pilot-v2/breakaway.py) **one skill at a time** while keeping the world-model public-command interface unchanged:
     1. `CARRY` (open-space transit from lift to pre-place hover),
     2. `GRASP` (command-conditioned breakaway pickup, followed by fresh `Pool A` collection and `G` re-distillation on the learned pickup skill),
     3. `PLACE` (closed-loop contact insertion and release, verified with `terminal.py` to avoid partial-seat perches).
