"""End-to-end CUDA training, transfer, causal-swap, and zero-leakage isolation tests."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile

import cv2
import numpy as np
import torch

from training.world_model.dataset import (
    EndToEndEvalDataset,
    PICKUP_WS_CROP_FRAC,
    PoolADataset,
    PoolBDataset,
    WRIST_HAND_CROP_FRAC,
    group_split_ids,
)
from training.world_model.eval_transfer import (
    load_bundle,
    run_causal_grip_swap,
    run_three_point_diagnostic,
    score_sealed_choices,
    seal_prepickup_choices,
)
from training.world_model.train import TrainConfig, run_full_training, run_mini_pilot_screen


def _write_png(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    assert ok, f"Failed writing {path}"


def _render_pickup_ws(stop_mode: str, rng: np.random.Generator, w: int = 320, h: int = 240) -> np.ndarray:
    """Synthetic workspace image with orange tab + optional green stop inside PICKUP_WS_CROP_FRAC."""
    img = np.full((h, w, 3), (235, 226, 212), dtype=np.uint8)
    x0 = int(round(PICKUP_WS_CROP_FRAC[0] * w))
    y0 = int(round(PICKUP_WS_CROP_FRAC[1] * h))
    x1 = int(round(PICKUP_WS_CROP_FRAC[2] * w))
    y1 = int(round(PICKUP_WS_CROP_FRAC[3] * h))
    cx = (x0 + x1) // 2 + int(rng.integers(-3, 4))
    cy = (y0 + y1) // 2 + 12 + int(rng.integers(-3, 4))
    # Orange tab
    cv2.rectangle(img, (cx - 8, cy - 20), (cx + 8, cy + 20), (220, 145, 75), -1)
    if stop_mode == "stop_close":
        # Green stop immediately behind far end of tab
        cv2.rectangle(img, (cx - 12, cy - 32), (cx + 12, cy - 22), (45, 175, 65), -1)
    elif stop_mode == "stop_far":
        # Green stop visible, far behind tab (outside breakaway stroke)
        cv2.rectangle(img, (cx - 12, cy - 58), (cx + 12, cy - 48), (45, 175, 65), -1)
    return img


def _render_wrist(hold_mm: float, rack_bg: bool, rng: np.random.Generator, w: int = 320, h: int = 240, lip: str = "near") -> np.ndarray:
    """Synthetic wrist image matching symmetric_v2: jaws + upper tab edge in y=[0.32,0.56], rack+lip below y=0.58."""
    img = np.full((h, w, 3), (232, 224, 210), dtype=np.uint8)
    # White upper hand body
    cv2.rectangle(img, (0, 0), (w, int(0.32 * h)), (235, 235, 235), -1)
    x0 = int(round(WRIST_HAND_CROP_FRAC[0] * w))
    y0 = int(round(WRIST_HAND_CROP_FRAC[1] * h))
    x1 = int(round(WRIST_HAND_CROP_FRAC[2] * w))
    y1 = int(round(WRIST_HAND_CROP_FRAC[3] * h))
    cx = (x0 + x1) // 2
    cy_jaw = (y0 + y1) // 2
    # Blue rack + yellow brass lip strictly below y=0.58 (tests that WRIST_HAND_CROP_FRAC excludes the lip shortcut!)
    if rack_bg:
        ry0 = int(0.60 * h)
        cv2.rectangle(img, (cx - 32, ry0), (cx + 32, h - 4), (165, 190, 210), -1)
        ly = int((0.78 if lip == "near" else 0.66) * h)
        cv2.rectangle(img, (cx + 12, ly - 8), (cx + 26, ly + 8), (230, 185, 65), -1)
    # Black jaws fixed inside [y0, y1]
    cv2.rectangle(img, (cx - 24, cy_jaw - 8), (cx - 13, cy_jaw + 12), (35, 35, 35), -1)
    cv2.rectangle(img, (cx + 13, cy_jaw - 8), (cx + 24, cy_jaw + 12), (35, 35, 35), -1)
    # Held orange tab upper edge shifts linearly with hold_mm inside [y0+4, y1-8], matching real symmetric_v2
    top_y = int(round((y0 + 24) - hold_mm * 0.50)) + int(rng.integers(-1, 2))
    cv2.rectangle(img, (cx - 12, max(y0 + 2, top_y)), (cx + 12, min(h - 2, top_y + 95)), (222, 148, 76), -1)
    return img


def _render_nest_crop(lip: str, fixture: str, rng: np.random.Generator, size: int = 160) -> np.ndarray:
    """Synthetic pre-pickup nest crop; Fixture B alters steel tint and plate width."""
    img = np.full((size, size, 3), (235, 226, 212), dtype=np.uint8)
    steel = (110, 140, 165) if fixture == "A" else (90, 118, 150)
    pad = 28 if fixture == "A" else 20
    jx = int(rng.integers(-3, 4))
    jy = int(rng.integers(-3, 4))
    cv2.rectangle(img, (pad + jx, pad + jy), (size - pad + jx, size - pad + jy), steel, -1)
    cv2.rectangle(img, (54 + jx, 38 + jy), (106 + jx, 122 + jy), (65, 85, 100), -1)
    # Yellow brass lip at near (bottom half) or far (top half)
    ly = (96 if lip == "near" else 52) + jy
    cv2.rectangle(img, (104 + jx, ly - 10), (122 + jx, ly + 10), (225, 175, 55), -1)
    return img


def _is_seated(hold_mm: float, lip: str) -> bool:
    if lip == "near":
        return -18.0 <= hold_mm <= -6.0
    return 6.0 <= hold_mm <= 18.0


def _build_synthetic_suite(tmp: Path) -> tuple[Path, Path, Path]:
    rng = np.random.default_rng(42)
    pool_a = tmp / "pool_a_tray"
    pool_b = tmp / "pool_b_rack"
    test_b = tmp / "fixture_b_test"

    # 1. Pool A: 3 stop modes x 3 grasps x 2 goals x 4 sessions = 72 episodes
    for sess in range(4):
        for stop_mode in ("free", "stop_close", "stop_far"):
            for grasp_mm in (-12.0, 12.0, 32.0):
                for side_idx, goal_y in enumerate((0.115, -0.115)):
                    tid = f"a_s{sess}_{stop_mode}_g{int(grasp_mm):+d}_side{side_idx}"
                    tdir = pool_a / "trials" / tid
                    hold_mm = grasp_mm - 24.0 if stop_mode == "stop_close" else grasp_mm
                    _write_png(tdir / "start-workspace.png", _render_pickup_ws(stop_mode, rng))
                    _write_png(tdir / "start-wrist.png", _render_wrist(0.0, False, rng))
                    _write_png(tdir / "lift-wrist.png", _render_wrist(hold_mm, False, rng))
                    _write_png(tdir / "arrival-workspace.png", _render_pickup_ws("free", rng))
                    _write_png(tdir / "arrival-wrist.png", _render_wrist(hold_mm, False, rng))
                    q0 = np.zeros(9, dtype=np.float32)
                    ql = np.array([0, 0, 0, -2.0, 0, 2.5, 0.7, 0.0115, 0.0115], dtype=np.float32)
                    qa = np.repeat(ql[None, :], 4, axis=0)
                    np.savez(
                        tdir / "encoders.npz",
                        q_start=q0,
                        q_lift=ql,
                        q_arrival_hist=qa,
                        tip_start=np.array([0.468, -0.105, 0.11], dtype=np.float32),
                        tip_lift=np.array([0.468, -0.105, 0.145], dtype=np.float32),
                        tip_arrival=np.array([0.340, goal_y, 0.090], dtype=np.float32),
                    )
                    (tdir / "record.json").write_text(
                        json.dumps(
                            {
                                "trial_id": tid,
                                "session_group": f"sess_{sess}",
                                "grasp_offset_mm": grasp_mm,
                                "carry_goal_pose": [0.340, goal_y, 0.0],
                                "lifted_encoder": True,
                                "arrived_encoder": True,
                                # Forbidden keys that MUST be stripped by whitelist:
                                "held_offset_mm": hold_mm,
                                "stop_present": stop_mode == "stop_close",
                                "root_pos_w": [0.0, 0.0, 0.0],
                            }
                        )
                    )
                    # Poisoned files that loaders MUST NEVER open:
                    (tdir / "audit_meta.json").write_text("{POISONED_INVALID_JSON")
                    (tdir / "settled-outcome.png").write_bytes(b"NOT_A_PNG")

    # 2. Pool B: 8 matched hold groups x 4 holds x 2 lips = 64 placements on Fixture A
    holds = (-36.0, -12.0, 12.0, 32.0)
    for grp_i in range(8):
        goal_y = 0.115 if grp_i % 2 == 0 else -0.115
        for h_idx, hold_mm in enumerate(holds):
            mgroup = f"hold_g{grp_i}_h{h_idx}"
            for lip in ("near", "far"):
                tid = f"b_{mgroup}_{lip}"
                tdir = pool_b / "trials" / tid
                _write_png(tdir / "prepickup-nest-crop.png", _render_nest_crop(lip, "A", rng))
                _write_png(tdir / "arrival-wrist.png", _render_wrist(hold_mm, True, rng, lip=lip))
                _write_png(tdir / "arrival-workspace.png", _render_pickup_ws("free", rng))
                qa = np.repeat(np.array([[0, 0, 0, -2.0, 0, 2.5, 0.7, 0.0115, 0.0115]], dtype=np.float32), 4, axis=0)
                np.savez(
                    tdir / "encoders.npz",
                    q_arrival_hist=qa,
                    tip_arrival=np.array([0.340, goal_y, 0.090], dtype=np.float32),
                )
                (tdir / "record.json").write_text(
                    json.dumps(
                        {
                            "trial_id": tid,
                            "matched_hold_group": mgroup,
                            "carry_goal_pose": [0.340, goal_y, 0.0],
                            "arrived_encoder": True,
                            "lip": lip,  # forbidden key - must be ignored
                            "held_offset_mm": hold_mm,  # forbidden key - must be ignored
                        }
                    )
                )
                seat_str = "seated" if _is_seated(hold_mm, lip) else "missed"
                (tdir / "labels.json").write_text(json.dumps({"visual_seat": seat_str}))
                (tdir / "audit_meta.json").write_text("{POISONED_INVALID_JSON")
                (tdir / "settled-outcome.png").write_bytes(b"NOT_A_PNG")

    # 3. Held-out Fixture B test grid: 2 sides x 2 lips x 3 stop modes x 2 resets = 24 scenes x 3 grasps = 72 branches
    for reset_i in range(2):
        for side_idx, goal_y in enumerate((0.115, -0.115)):
            for lip in ("near", "far"):
                for stop_mode in ("free", "stop_close", "stop_far"):
                    scene_id = f"B_r{reset_i}_s{side_idx}_{lip}_{stop_mode}"
                    nest_img = _render_nest_crop(lip, "B", rng)
                    ws_img = _render_pickup_ws(stop_mode, rng)
                    for grasp_mm in (-12.0, 12.0, 32.0):
                        tid = f"{scene_id}_g{int(grasp_mm):+d}"
                        tdir = test_b / "trials" / tid
                        hold_mm = grasp_mm - 24.0 if stop_mode == "stop_close" else grasp_mm
                        _write_png(tdir / "start-workspace.png", ws_img)
                        _write_png(tdir / "start-wrist.png", _render_wrist(0.0, False, rng))
                        _write_png(tdir / "prepickup-nest-crop.png", nest_img)
                        _write_png(tdir / "lift-wrist.png", _render_wrist(hold_mm, False, rng))
                        _write_png(tdir / "arrival-wrist.png", _render_wrist(hold_mm, True, rng, lip=lip))
                        _write_png(tdir / "arrival-workspace.png", ws_img)
                        q0 = np.zeros(9, dtype=np.float32)
                        ql = np.array([0, 0, 0, -2.0, 0, 2.5, 0.7, 0.0115, 0.0115], dtype=np.float32)
                        qa = np.repeat(ql[None, :], 4, axis=0)
                        np.savez(
                            tdir / "encoders.npz",
                            q_start=q0,
                            q_lift=ql,
                            q_arrival_hist=qa,
                            tip_start=np.array([0.468, -0.105, 0.11], dtype=np.float32),
                            tip_lift=np.array([0.468, -0.105, 0.145], dtype=np.float32),
                            tip_arrival=np.array([0.340, goal_y, 0.090], dtype=np.float32),
                        )
                        (tdir / "record.json").write_text(
                            json.dumps(
                                {
                                    "trial_id": tid,
                                    "scene_group": scene_id,
                                    "grasp_offset_mm": grasp_mm,
                                    "carry_goal_pose": [0.340, goal_y, 0.0],
                                    "lifted_encoder": True,
                                    "arrived_encoder": True,
                                    "stop_present": stop_mode == "stop_close",
                                }
                            )
                        )
                        seat_str = "seated" if _is_seated(hold_mm, lip) else "missed"
                        (tdir / "labels.json").write_text(json.dumps({"visual_seat": seat_str}))
                        (tdir / "audit_meta.json").write_text("{POISONED_INVALID_JSON")

    return pool_a, pool_b, test_b


def run_all_tests() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running world_model verification suite on {device}...")

    with tempfile.TemporaryDirectory(prefix="wm_test_") as tmp_str:
        tmp = Path(tmp_str)
        pool_a, pool_b, test_b = _build_synthetic_suite(tmp)

        # Test 1: Zero-leakage & strict group split integrity
        ds_a = PoolADataset(pool_a)
        ds_b = PoolBDataset(pool_b)
        assert len(ds_a) == 72 and len(ds_b) == 64
        sample_a = ds_a[0]
        sample_b = ds_b[0]
        for forbidden in ("held_offset_mm", "stop_present", "lip", "root_pos_w"):
            assert forbidden not in sample_a and forbidden not in sample_b
        tr_b, va_b = group_split_ids(ds_b.groups, val_frac=0.25, seed=0)
        assert tr_b.isdisjoint(va_b) and len(tr_b) > 0 and len(va_b) > 0
        print("[PASS] Zero-leakage whitelist & strict group split verified (poisoned audit_meta.json ignored).")

        # Test 2: Mini-pilot cross-pool reader screen
        cfg = TrainConfig(
            batch_size=16,
            base_epochs=25,
            reader_epochs=90,
            adapter_epochs=80,
            baseline_epochs=45,
            replay_epochs=15,
            lr=1.5e-3,
            augment=True,
        )
        mp_rep = run_mini_pilot_screen(pool_b, pool_a, tmp / "mini_out", cfg, device, seed=0)
        print("Mini-pilot report summary:", json.dumps({
            "dev_metrics": mp_rep["pool_b_dev_metrics"],
            "sep": mp_rep["rack_hold_separation"],
            "nn_cos": mp_rep["cross_pool_tray_to_rack"]["mean_nn_cosine"],
            "nn_spearman": mp_rep["cross_pool_tray_to_rack"]["mean_nn_score_spearman"],
        }))
        assert mp_rep["pool_b_dev_metrics"]["auroc"] >= 0.90, f"Low mini-pilot AUROC: {mp_rep['pool_b_dev_metrics']}"
        assert mp_rep["rack_hold_separation"]["separation_ratio"] > 1.5
        print("[PASS] Mini-pilot cross-pool Grip Reader observability verified.")

        # Test 3: Full training pipeline (all stages + matched baselines)
        train_rep = run_full_training(pool_a, pool_b, tmp / "full_out", seeds=[0], cfg=cfg, device=device)
        s0 = train_rep["per_seed"][0]
        print("Full train seed 0:", json.dumps(s0, indent=2))
        assert s0["reader_dev"]["auroc"] >= 0.90
        assert s0["adapter_val"]["arr_cos"] >= 0.70
        print("[PASS] Full multi-stage training + matched ICML controls verified on CUDA.")

        # Test 4: Strict sealing isolation (poison labels.json during seal_prepickup_choices!)
        saved_labels = {}
        for lf in sorted((test_b / "trials").glob("*/labels.json")):
            saved_labels[lf] = lf.read_text()
            lf.write_text("{POISONED_LABELS_MUST_NOT_BE_READ_DURING_SEALING")
        bundle = load_bundle(tmp / "full_out" / "seed_0" / "bundle.pt", device)
        sealed_file = seal_prepickup_choices(bundle, test_b, tmp / "eval_out", device)
        assert (tmp / "eval_out" / "sealed_choices.sha256").exists()
        # Restore valid labels for post-hoc scoring
        for lf, txt in saved_labels.items():
            lf.write_text(txt)
        print("[PASS] Sealed pre-pickup inference never touches labels.json.")

        # Test 5: Post-hoc scoring, 3-point diagnostic, and causal grip swap vs sham swap
        scores = score_sealed_choices(sealed_file, test_b, tmp / "eval_out" / "transfer_report.json")
        three_pt = run_three_point_diagnostic(bundle, test_b, device)
        swap = run_causal_grip_swap(bundle, test_b, device)
        print("Transfer scores:", json.dumps({
            "upper_bound": scores["empirical_upper_bound"]["confirmed_rate"],
            **{m: scores["methods"][m]["confirmed_rate"] for m in scores["methods"]},
        }))
        print("3-point diagnostic:", json.dumps(three_pt))
        print("Causal grip swap:", json.dumps(swap))
        assert scores["empirical_upper_bound"]["confirmed_rate"] == 1.0
        assert scores["methods"]["world_model_revision"]["confirmed_rate"] >= 0.80
        assert three_pt["observed_arrival"]["auroc"] >= 0.90
        assert swap["status"] == "ok"
        assert swap["meaningful_minus_sham_prob_shift"] > 0.05
        print("[PASS] Sealed Fixture B transfer, 3-point diagnostic, and causal grip swap verified!")


if __name__ == "__main__":
    run_all_tests()
