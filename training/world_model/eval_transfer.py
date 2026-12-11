"""Sealed pre-pickup inference, 3-point rollout diagnostic, and causal grip-swap evaluator."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from .baselines import DirectRGBRanker
from .dataset import EndToEndEvalDataset
from .metrics import auroc, balanced_accuracy, brier_score, mcnemar_exact_p, paired_bootstrap_diff, unknown_bounds
from .models import (
    BaseWorldModel,
    FixtureEncoder,
    GripReader,
    GripTransitionAdapter,
    NoGripSeatingScorer,
    SeatingScorer,
)

METHODS = (
    "world_model_revision",
    "no_grip_ablation",
    "frozen_base_head",
    "fixed_latent_replay",
    "joint_finetune",
    "direct_rgb_ranker",
)


def load_bundle(ckpt_path: str | Path, device: torch.device) -> Dict[str, object]:
    """Load and freeze all models from a seed bundle checkpoint."""
    raw = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = raw["config"]
    z_dim = int(cfg["z_dim"])
    c_dim = int(cfg["c_dim"])
    v_dim = int(cfg["v_dim"])
    use_base_z = bool(cfg["use_base_z"])

    def _build(mod, key):
        mod = mod.to(device)
        mod.load_state_dict(raw[key])
        mod.requires_grad_(False).eval()
        return mod

    return {
        "config": cfg,
        "seed": int(raw["seed"]),
        "base_model": _build(BaseWorldModel(z_dim=z_dim), "base_model"),
        "reader": _build(GripReader(c_dim=c_dim), "reader"),
        "fixture_enc": _build(FixtureEncoder(v_dim=v_dim), "fixture_enc"),
        "scorer": _build(SeatingScorer(c_dim=c_dim, v_dim=v_dim, z_dim=z_dim, use_base_z=use_base_z), "scorer"),
        "adapter": _build(GripTransitionAdapter(c_dim=c_dim, z_dim=z_dim), "adapter"),
        "no_grip_v": _build(FixtureEncoder(v_dim=v_dim), "no_grip_v"),
        "no_grip_q": _build(NoGripSeatingScorer(v_dim=v_dim, z_dim=z_dim), "no_grip_q"),
        "frozen_base_v": _build(FixtureEncoder(v_dim=v_dim), "frozen_base_v"),
        "frozen_base_q": _build(NoGripSeatingScorer(v_dim=v_dim, z_dim=z_dim), "frozen_base_q"),
        "replay_base": _build(BaseWorldModel(z_dim=z_dim), "replay_base"),
        "replay_v": _build(FixtureEncoder(v_dim=v_dim), "replay_v"),
        "replay_q": _build(NoGripSeatingScorer(v_dim=v_dim, z_dim=z_dim), "replay_q"),
        "joint_base": _build(BaseWorldModel(z_dim=z_dim), "joint_base"),
        "joint_v": _build(FixtureEncoder(v_dim=v_dim), "joint_v"),
        "joint_q": _build(NoGripSeatingScorer(v_dim=v_dim, z_dim=z_dim), "joint_q"),
        "direct_ranker": _build(DirectRGBRanker(), "direct_ranker"),
    }


@torch.no_grad()
def _score_prepickup_methods(
    bundle: Dict[str, object], batch: Dict[str, torch.Tensor], device: torch.device
) -> Dict[str, Dict[str, np.ndarray]]:
    ws_p = batch["ws_pickup"].to(device)
    wr_s = batch["wr_start"].to(device)
    nest = batch["nest_crop"].to(device)
    q_s = batch["q_start"].to(device)
    t_s = batch["tip_start"].to(device)
    g_cmd = batch["grasp_cmd"].to(device)
    goal = batch["carry_goal"].to(device)

    results: Dict[str, Dict[str, np.ndarray]] = {}

    # 1. Our World-Model Revision
    base = bundle["base_model"]
    z0 = base.encode_start(ws_p, wr_s, q_s, t_s)
    roll = base.rollout(z0, g_cmd, goal)
    g_out = bundle["adapter"].rollout(ws_p, wr_s, q_s, z0, roll["z_lift"], g_cmd, goal)
    v = bundle["fixture_enc"](nest)
    p_seat = torch.sigmoid(bundle["scorer"](g_out["c_arr_hat"], v, roll["z_arr"])).squeeze(-1)
    p_trans = (torch.sigmoid(roll["logit_lift"]) * torch.sigmoid(roll["logit_arr"])).squeeze(-1)
    results["world_model_revision"] = {
        "seat_prob": p_seat.cpu().numpy(),
        "joint_prob": (p_trans * p_seat).cpu().numpy(),
    }

    # 2. Trained No-Grip Ablation (same frozen base rollout, no c)
    p_ng = torch.sigmoid(bundle["no_grip_q"](roll["z_arr"], bundle["no_grip_v"](nest))).squeeze(-1)
    results["no_grip_ablation"] = {"seat_prob": p_ng.cpu().numpy(), "joint_prob": (p_trans * p_ng).cpu().numpy()}

    # 3. Frozen-Base Head
    p_fb = torch.sigmoid(bundle["frozen_base_q"](roll["z_arr"], bundle["frozen_base_v"](nest))).squeeze(-1)
    results["frozen_base_head"] = {"seat_prob": p_fb.cpu().numpy(), "joint_prob": (p_trans * p_fb).cpu().numpy()}

    # 4. SE-JEPA-Inspired Fixed-Latent Replay Control
    rb = bundle["replay_base"]
    rz0 = rb.encode_start(ws_p, wr_s, q_s, t_s)
    r_roll = rb.rollout(rz0, g_cmd, goal)
    rp_trans = (torch.sigmoid(r_roll["logit_lift"]) * torch.sigmoid(r_roll["logit_arr"])).squeeze(-1)
    p_rep = torch.sigmoid(bundle["replay_q"](r_roll["z_arr"], bundle["replay_v"](nest))).squeeze(-1)
    results["fixed_latent_replay"] = {"seat_prob": p_rep.cpu().numpy(), "joint_prob": (rp_trans * p_rep).cpu().numpy()}

    # 5. DAF-Inspired Joint Fine-Tuning Control
    jb = bundle["joint_base"]
    jz0 = jb.encode_start(ws_p, wr_s, q_s, t_s)
    j_roll = jb.rollout(jz0, g_cmd, goal)
    jp_trans = (torch.sigmoid(j_roll["logit_lift"]) * torch.sigmoid(j_roll["logit_arr"])).squeeze(-1)
    p_jf = torch.sigmoid(bundle["joint_q"](j_roll["z_arr"], bundle["joint_v"](nest))).squeeze(-1)
    results["joint_finetune"] = {"seat_prob": p_jf.cpu().numpy(), "joint_prob": (jp_trans * p_jf).cpu().numpy()}

    # 6. Same-Target Direct RGB Ranker
    p_dir = torch.sigmoid(bundle["direct_ranker"](ws_p, wr_s, q_s, nest, g_cmd, goal)).squeeze(-1)
    results["direct_rgb_ranker"] = {"seat_prob": p_dir.cpu().numpy(), "joint_prob": p_dir.cpu().numpy()}

    return results


def seal_prepickup_choices(
    bundle: Dict[str, object],
    test_root: str | Path,
    out_dir: str | Path,
    device: torch.device,
) -> Path:
    """Seal pre-pickup action scores & choices BEFORE reading any outcome labels."""
    ds = EndToEndEvalDataset(test_root, include_outcomes=False)
    dl = DataLoader(ds, batch_size=32, shuffle=False)
    by_scene: Dict[str, List[dict]] = defaultdict(list)

    for batch in dl:
        method_scores = _score_prepickup_methods(bundle, batch, device)
        n = len(batch["trial_id"])
        for i in range(n):
            entry = {
                "trial_id": str(batch["trial_id"][i]),
                "grasp_offset_mm": float(batch["grasp_offset_mm"][i].item()),
                "scores": {
                    m: {
                        "seat_prob": float(method_scores[m]["seat_prob"][i]),
                        "joint_prob": float(method_scores[m]["joint_prob"][i]),
                    }
                    for m in METHODS
                },
            }
            by_scene[str(batch["scene_group"][i])].append(entry)

    sealed = {"seed": bundle["seed"], "scenes": {}}
    for scene_id, cands in sorted(by_scene.items()):
        cands.sort(key=lambda c: c["grasp_offset_mm"])
        choices = {}
        for m in METHODS:
            best = max(cands, key=lambda c: c["scores"][m]["joint_prob"])
            choices[m] = {
                "chosen_trial": best["trial_id"],
                "chosen_grasp_mm": best["grasp_offset_mm"],
                "chosen_score": best["scores"][m]["joint_prob"],
            }
        sealed["scenes"][scene_id] = {"candidates": cands, "choices": choices}

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    sealed_file = out_path / "sealed_choices.json"
    text = json.dumps(sealed, indent=2) + "\n"
    with sealed_file.open("x") as stream:
        stream.write(text)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    (out_path / "sealed_choices.sha256").write_text(f"{digest}  sealed_choices.json\n")
    return sealed_file


def score_sealed_choices(
    sealed_path: str | Path,
    test_root: str | Path,
    out_path: Optional[str | Path] = None,
) -> Dict[str, object]:
    """Score sealed pre-pickup choices against blindly reviewed visual seating labels."""
    sealed_path = Path(sealed_path)
    raw = sealed_path.read_bytes()
    expected = sealed_path.with_suffix(".sha256").read_text().split()[0]
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Sealed choices checksum mismatch")
    sealed = json.loads(raw)
    ds = EndToEndEvalDataset(test_root, include_outcomes=True)
    outcome_by_trial = {}
    for idx in range(len(ds)):
        row = ds[idx]
        outcome_by_trial[str(row["trial_id"])] = str(row["seat_str"])

    scenes = sealed["scenes"]
    oracle_outcomes = []
    method_outcomes: Dict[str, List[str]] = {m: [] for m in METHODS}

    for scene_id, sdata in sorted(scenes.items()):
        cand_outs = [outcome_by_trial[c["trial_id"]] for c in sdata["candidates"]]
        if "seated" in cand_outs:
            oracle_outcomes.append("seated")
        elif "unknown" in cand_outs:
            oracle_outcomes.append("unknown")
        else:
            oracle_outcomes.append("missed")
        for m in METHODS:
            tid = sdata["choices"][m]["chosen_trial"]
            method_outcomes[m].append(outcome_by_trial[tid])

    oracle_stats = unknown_bounds(oracle_outcomes)
    ours_ok = [o == "seated" for o in method_outcomes["world_model_revision"]]
    oracle_ok = [o == "seated" for o in oracle_outcomes]

    report = {
        "n_scenes": len(scenes),
        "empirical_upper_bound": oracle_stats,
        "methods": {},
        "paired_vs_world_model_revision": {},
    }
    for m in METHODS:
        st = unknown_bounds(method_outcomes[m])
        m_ok = [o == "seated" for o in method_outcomes[m]]
        regret = float(np.mean(np.asarray(oracle_ok, float) - np.asarray(m_ok, float)))
        report["methods"][m] = {**st, "regret_vs_empirical_upper_bound": regret}
        if m != "world_model_revision":
            diff, lo, hi = paired_bootstrap_diff(ours_ok, m_ok)
            report["paired_vs_world_model_revision"][m] = {
                "mean_diff": diff,
                "ci95": [lo, hi],
                "mcnemar_p": mcnemar_exact_p(ours_ok, m_ok),
            }

    if out_path is not None:
        Path(out_path).write_text(json.dumps(report, indent=2) + "\n")
    return report


@torch.no_grad()
def run_three_point_diagnostic(
    bundle: Dict[str, object], test_root: str | Path, device: torch.device
) -> Dict[str, Dict[str, float]]:
    """Compare seating quality at (1) observed arrival, (2) observed lift + imagined carry, (3) pre-pickup."""
    ds = EndToEndEvalDataset(test_root, include_outcomes=True)
    dl = DataLoader(ds, batch_size=32, shuffle=False)
    base = bundle["base_model"]
    reader = bundle["reader"]
    v_enc = bundle["fixture_enc"]
    scorer = bundle["scorer"]
    adapter = bundle["adapter"]

    pts = {k: {"y": [], "p": [], "scene": [], "out": []} for k in ("observed_arrival", "observed_lift_imagined_carry", "prepickup_imagined")}
    for batch in dl:
        ws_p = batch["ws_pickup"].to(device)
        wr_s = batch["wr_start"].to(device)
        wr_l = batch["wr_lift"].to(device)
        ws_a = batch["ws_arr"].to(device)
        wr_a = batch["wr_arr"].to(device)
        nest = batch["nest_crop"].to(device)
        q_s = batch["q_start"].to(device)
        q_l = batch["q_lift"].to(device)
        q_a = batch["q_arr_hist"].to(device)
        t_s = batch["tip_start"].to(device)
        t_l = batch["tip_lift"].to(device)
        t_a = batch["tip_arr"].to(device)
        f_l = batch["finger_lift"].to(device)
        f_a = batch["finger_arr"].to(device)
        g_cmd = batch["grasp_cmd"].to(device)
        goal = batch["carry_goal"].to(device)

        v = v_enc(nest)
        # Point 1: actual arrival
        z_arr_obs = base.encode_arrival(ws_a, wr_a, q_a, t_a)
        c_arr_obs = reader(wr_a, f_a)
        p1 = torch.sigmoid(scorer(c_arr_obs, v, z_arr_obs)).squeeze(-1).cpu().tolist()

        # Point 2: actual post-lift + imagined carry
        z_lift_obs = base.encode_lift(wr_l, q_l, t_l)
        z_arr_from_lift, _, _, _ = base.step_carry(z_lift_obs, goal)
        c_lift_obs = reader(wr_l, f_l)
        c_arr_from_lift = adapter.carry_from_lift_code(c_lift_obs, z_lift_obs, goal)
        p2 = torch.sigmoid(scorer(c_arr_from_lift, v, z_arr_from_lift)).squeeze(-1).cpu().tolist()

        # Point 3: pre-pickup imagined two-skill rollout
        z0 = base.encode_start(ws_p, wr_s, q_s, t_s)
        roll = base.rollout(z0, g_cmd, goal)
        g_out = adapter.rollout(ws_p, wr_s, q_s, z0, roll["z_lift"], g_cmd, goal)
        p3 = torch.sigmoid(scorer(g_out["c_arr_hat"], v, roll["z_arr"])).squeeze(-1).cpu().tolist()

        ys = batch["seat_label"].squeeze(-1).tolist()
        for name, probs in (("observed_arrival", p1), ("observed_lift_imagined_carry", p2), ("prepickup_imagined", p3)):
            pts[name]["y"].extend(ys)
            pts[name]["p"].extend(probs)
            pts[name]["scene"].extend(batch["scene_group"])
            pts[name]["out"].extend(batch["seat_str"])

    summary = {}
    for name, d in pts.items():
        valid = [i for i, y in enumerate(d["y"]) if y >= 0.0]
        yv = [d["y"][i] for i in valid]
        pv = [d["p"][i] for i in valid]
        by_scene = defaultdict(list)
        for i in range(len(d["scene"])):
            by_scene[d["scene"][i]].append((d["p"][i], d["out"][i]))
        chosen_outs = [max(v, key=lambda x: x[0])[1] for v in by_scene.values()]
        summary[name] = {
            "auroc": auroc(yv, pv),
            "bal_acc": balanced_accuracy(yv, pv),
            "brier": brier_score(yv, pv),
            "first_pass_confirmed_rate": unknown_bounds(chosen_outs)["confirmed_rate"],
        }
    return summary


@torch.no_grad()
def run_causal_grip_swap(
    bundle: Dict[str, object], test_root: str | Path, device: torch.device,
    *, fixture_settings: Optional[Dict[str, str]] = None,
) -> Dict[str, object]:
    """Causal offline swap of predicted grip code c_hat at fixed command & fixture vs. sham swap.

    Pairs are selected purely by observed arrival hold difference ||R(o_arr_i) - R(o_arr_j)||
    before inspecting seating outcomes (Check #4 of rack-revision-pilot.md).
    """
    ds = EndToEndEvalDataset(test_root, include_outcomes=True)
    dl = DataLoader(ds, batch_size=32, shuffle=False)
    base = bundle["base_model"]
    reader = bundle["reader"]
    v_enc = bundle["fixture_enc"]
    scorer = bundle["scorer"]
    adapter = bundle["adapter"]

    records = []
    for batch in dl:
        ws_p = batch["ws_pickup"].to(device)
        wr_s = batch["wr_start"].to(device)
        wr_a = batch["wr_arr"].to(device)
        nest = batch["nest_crop"].to(device)
        q_s = batch["q_start"].to(device)
        t_s = batch["tip_start"].to(device)
        f_a = batch["finger_arr"].to(device)
        g_cmd = batch["grasp_cmd"].to(device)
        goal = batch["carry_goal"].to(device)

        z0 = base.encode_start(ws_p, wr_s, q_s, t_s)
        roll = base.rollout(z0, g_cmd, goal)
        g_out = adapter.rollout(ws_p, wr_s, q_s, z0, roll["z_lift"], g_cmd, goal)
        v = v_enc(nest)
        c_obs = reader(wr_a, f_a)
        p_orig = torch.sigmoid(scorer(g_out["c_arr_hat"], v, roll["z_arr"])).squeeze(-1)

        for i in range(len(batch["trial_id"])):
            records.append(
                {
                    "trial_id": str(batch["trial_id"][i]),
                    "scene_group": str(batch["scene_group"][i]),
                    "grasp_mm": float(batch["grasp_offset_mm"][i].item()),
                    "seat_label": float(batch["seat_label"][i].item()),
                    "z_arr": roll["z_arr"][i],
                    "v": v[i],
                    "c_hat": g_out["c_arr_hat"][i],
                    "c_obs": c_obs[i].cpu().numpy(),
                    "p_orig": float(p_orig[i].item()),
                }
            )

    # Group same-command pairs across distinct scenes; select strictly by observed hold distance.
    by_cmd = defaultdict(list)
    for idx, r in enumerate(records):
        setting = fixture_settings[r["scene_group"]] if fixture_settings is not None else None
        by_cmd[(setting, r["grasp_mm"])].append(idx)

    pairs: List[Tuple[float, int, int]] = []
    for _, idxs in by_cmd.items():
        for a_i in range(len(idxs)):
            for b_i in range(a_i + 1, len(idxs)):
                i, j = idxs[a_i], idxs[b_i]
                if records[i]["scene_group"] == records[j]["scene_group"]:
                    continue
                d_obs = float(np.linalg.norm(records[i]["c_obs"] - records[j]["c_obs"]))
                pairs.append((d_obs, i, j))

    if len(pairs) < 4:
        return {"status": "inconclusive", "n_same_command_pairs": len(pairs)}

    pairs.sort(key=lambda x: x[0])
    q_size = max(1, len(pairs) // 4)
    sham_pairs = pairs[:q_size]
    meaningful_pairs = pairs[-q_size:]

    def eval_pair_set(pset: List[Tuple[float, int, int]]) -> Dict[str, float]:
        shifts, ys_orig, ps_orig, ps_swap = [], [], [], []
        dists = [d for d, _, _ in pset]
        for _, i, j in pset:
            ri, rj = records[i], records[j]
            # Swap ONLY predicted c_hat; keep z_arr, v, command fixed.
            p_i_swap = float(torch.sigmoid(scorer(rj["c_hat"].unsqueeze(0), ri["v"].unsqueeze(0), ri["z_arr"].unsqueeze(0))).item())
            p_j_swap = float(torch.sigmoid(scorer(ri["c_hat"].unsqueeze(0), rj["v"].unsqueeze(0), rj["z_arr"].unsqueeze(0))).item())
            shifts.extend([abs(p_i_swap - ri["p_orig"]), abs(p_j_swap - rj["p_orig"])])
            for y, po, ps in ((ri["seat_label"], ri["p_orig"], p_i_swap), (rj["seat_label"], rj["p_orig"], p_j_swap)):
                if y >= 0.0:
                    ys_orig.append(y)
                    ps_orig.append(po)
                    ps_swap.append(ps)
        orig_auc = auroc(ys_orig, ps_orig)
        swap_auc = auroc(ys_orig, ps_swap)
        return {
            "n_pairs": len(pset),
            "mean_obs_hold_dist": float(np.mean(dists)),
            "mean_abs_prob_shift": float(np.mean(shifts)),
            "orig_auroc": orig_auc,
            "swapped_auroc": swap_auc,
            "auroc_drop": float(orig_auc - swap_auc),
        }

    meaningful_res = eval_pair_set(meaningful_pairs)
    sham_res = eval_pair_set(sham_pairs)
    return {
        "status": "ok",
        "matched_fixture_setting": fixture_settings is not None,
        "meaningful_swap": meaningful_res,
        "sham_swap": sham_res,
        "meaningful_minus_sham_prob_shift": meaningful_res["mean_abs_prob_shift"] - sham_res["mean_abs_prob_shift"],
        "meaningful_minus_sham_auroc_drop": meaningful_res["auroc_drop"] - sham_res["auroc_drop"],
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Seal and evaluate frozen world-model choices on Fixture B / C.")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--test-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seal-only", action="store_true", help="Seal pre-pickup choices without reading labels.json.")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    bundle = load_bundle(args.ckpt, device)
    if args.seal_only:
        sealed_file = seal_prepickup_choices(bundle, args.test_root, args.out, device)
        print(f"SEALED {sealed_file}")
        return
    sealed_file = args.out / "sealed_choices.json"
    if json.loads(sealed_file.read_text())["seed"] != bundle["seed"]:
        raise ValueError("Sealed choices and checkpoint refer to different seeds")
    scores = score_sealed_choices(sealed_file, args.test_root, args.out / "transfer_report.json")
    three_pt = run_three_point_diagnostic(bundle, args.test_root, device)
    settings_file = args.test_root / "audit" / "fixture_settings.json"
    swap = run_causal_grip_swap(bundle, args.test_root, device, fixture_settings=(
        json.loads(settings_file.read_text()) if settings_file.exists() else None))
    full = {"transfer": scores, "three_point_diagnostic": three_pt, "causal_grip_swap": swap}
    (args.out / "full_eval_report.json").write_text(json.dumps(full, indent=2) + "\n")
    print(json.dumps(full, indent=2))


if __name__ == "__main__":
    main()
