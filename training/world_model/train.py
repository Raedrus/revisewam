"""Multi-stage training & mini-pilot cross-pool reader screening CLI for TheOneWAM."""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .baselines import (
    evaluate_transport_retention,
    train_direct_rgb_ranker,
    train_fixed_latent_replay,
    train_frozen_base_head,
    train_joint_finetune,
)
from .dataset import PoolADataset, PoolBDataset, group_split_ids
from .metrics import auroc, balanced_accuracy, brier_score, spearman_rank_corr
from .models import (
    BaseWorldModel,
    FixtureEncoder,
    GripReader,
    GripTransitionAdapter,
    NoGripSeatingScorer,
    SeatingScorer,
)


@dataclass
class TrainConfig:
    batch_size: int = 16
    base_epochs: int = 35
    reader_epochs: int = 60
    min_reader_steps: int = 300
    adapter_epochs: int = 45
    baseline_epochs: int = 35
    replay_epochs: int = 20
    lr: float = 1e-3
    reader_lr: float = 1.5e-3
    vicreg_inv_weight: float = 0.75
    vicreg_var_weight: float = 0.25
    vicreg_cov_weight: float = 0.10
    z_dim: int = 64
    c_dim: int = 4
    v_dim: int = 32
    use_base_z: bool = False
    val_frac: float = 0.25
    augment: bool = True


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _augment_tensor_batch(x: torch.Tensor, *, strong: bool = False) -> torch.Tensor:
    """Fast on-device label-preserving photometric & small affine augmentation."""
    bsz, _, h, w = x.shape
    if strong:
        gain = torch.empty((bsz, 3, 1, 1), device=x.device, dtype=x.dtype).uniform_(0.88, 1.12)
        bias = torch.empty((bsz, 3, 1, 1), device=x.device, dtype=x.dtype).uniform_(-0.04, 0.04)
        out = (x * gain + bias).clamp(0.0, 1.0)
        scale = torch.empty((bsz,), device=x.device, dtype=x.dtype).uniform_(0.93, 1.07)
    else:
        alpha = torch.empty((bsz, 1, 1, 1), device=x.device, dtype=x.dtype).uniform_(0.94, 1.06)
        beta = torch.empty((bsz, 1, 1, 1), device=x.device, dtype=x.dtype).uniform_(-0.03, 0.03)
        out = (x * alpha + beta).clamp(0.0, 1.0)
        scale = torch.ones((bsz,), device=x.device, dtype=x.dtype)
    dx = torch.empty((bsz,), device=x.device, dtype=x.dtype).uniform_(-3.0, 3.0) * (2.0 / float(w))
    dy = torch.empty((bsz,), device=x.device, dtype=x.dtype).uniform_(-3.0, 3.0) * (2.0 / float(h))
    theta = torch.zeros((bsz, 2, 3), device=x.device, dtype=x.dtype)
    theta[:, 0, 0] = 1.0 / scale
    theta[:, 1, 1] = 1.0 / scale
    theta[:, 0, 2] = -dx
    theta[:, 1, 2] = -dy
    grid = F.affine_grid(theta, x.size(), align_corners=False)
    return F.grid_sample(out, grid, mode="bilinear", padding_mode="border", align_corners=False)


def _variance_hinge(z: torch.Tensor, target_std: float = 0.5) -> torch.Tensor:
    return F.relu(target_std - torch.sqrt(z.var(dim=0, unbiased=False) + 1e-4)).mean()


def _covariance_penalty(z: torch.Tensor) -> torch.Tensor:
    if z.shape[0] <= 1:
        return z.new_zeros(())
    zc = z - z.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / float(z.shape[0] - 1)
    off = cov - torch.diag(torch.diag(cov))
    return (off ** 2).mean()


def _code_distill_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    mse = F.mse_loss(pred, target)
    cos = (1.0 - F.cosine_similarity(pred, target, dim=-1)).mean()
    return mse + 0.5 * cos


def train_base_world_model(
    pool_a_train: DataLoader,
    pool_a_val: DataLoader,
    cfg: TrainConfig,
    device: torch.device,
) -> Tuple[BaseWorldModel, Dict[str, float]]:
    """Stage 1: Train 2-step base world model (E, F_grasp, F_carry) strictly on Pool A, then freeze."""
    model = BaseWorldModel(z_dim=cfg.z_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)

    best_val = float("inf")
    best_state = None
    for _ in range(cfg.base_epochs):
        model.train()
        for batch in pool_a_train:
            z0 = model.encode_start(
                batch["ws_pickup"].to(device),
                batch["wr_start"].to(device),
                batch["q_start"].to(device),
                batch["tip_start"].to(device),
            )
            zl = model.encode_lift(
                batch["wr_lift"].to(device),
                batch["q_lift"].to(device),
                batch["tip_lift"].to(device),
            )
            za = model.encode_arrival(
                batch["ws_arr"].to(device),
                batch["wr_arr"].to(device),
                batch["q_arr_hist"].to(device),
                batch["tip_arr"].to(device),
            )
            out = model.rollout(z0, batch["grasp_cmd"].to(device), batch["carry_goal"].to(device))
            loss = (
                F.mse_loss(out["z_lift"], zl.detach())
                + F.mse_loss(out["z_arr"], za.detach())
                + F.binary_cross_entropy_with_logits(out["logit_lift"], batch["lifted"].to(device))
                + F.binary_cross_entropy_with_logits(out["logit_arr"], batch["arrived"].to(device))
                + 10.0 * F.mse_loss(out["tip_arr"], batch["tip_arr"].to(device))
                + 10.0 * F.mse_loss(out["gap_arr"], batch["gap_arr"].to(device))
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        ret = evaluate_transport_retention(model, pool_a_val, device)
        val_obj = ret["latent_mse"] + 0.01 * ret["tip_err_mm"] + ret["arrival_brier"]
        if val_obj < best_val:
            best_val = val_obj
            best_state = (copy.deepcopy(model.state_dict()), ret)

    if best_state is not None:
        model.load_state_dict(best_state[0])
        metrics = best_state[1]
    else:
        metrics = evaluate_transport_retention(model, pool_a_val, device)
    model.freeze()
    return model, metrics


@torch.no_grad()
def _eval_reader_scorer(
    reader: GripReader,
    v_enc: FixtureEncoder,
    scorer: SeatingScorer,
    loader: DataLoader,
    device: torch.device,
    base_model: Optional[BaseWorldModel] = None,
    *,
    use_grip: bool = True,
) -> Dict[str, float]:
    reader.eval()
    v_enc.eval()
    scorer.eval()
    ys, ps = [], []
    for batch in loader:
        v = v_enc(batch["nest_crop"].to(device))
        c = (reader(batch["wr_arr"].to(device), batch["finger_arr"].to(device)) if use_grip
             else v.new_zeros((len(v), reader.c_dim)))
        z_arr = None
        if scorer.use_base_z:
            assert base_model is not None
            z_arr = base_model.encode_arrival(
                batch["ws_arr"].to(device),
                batch["wr_arr"].to(device),
                batch["q_arr_hist"].to(device),
                batch["tip_arr"].to(device),
            )
        probs = torch.sigmoid(scorer(c, v, z_arr)).squeeze(-1).cpu().tolist()
        ys.extend(batch["seat_label"].squeeze(-1).tolist())
        ps.extend(probs)
    return {
        "bal_acc": balanced_accuracy(ys, ps),
        "auroc": auroc(ys, ps),
        "brier": brier_score(ys, ps),
    }


def _compute_pos_weight(loader: DataLoader, device: torch.device) -> torch.Tensor:
    ys = torch.cat([b["seat_label"] for b in loader], dim=0)
    n_pos = float((ys > 0.5).sum().item())
    n_neg = float((ys <= 0.5).sum().item())
    w = min(6.0, max(1.0, n_neg / max(n_pos, 1.0)))
    return torch.tensor([w], dtype=torch.float32, device=device)


def train_downstream_reader_scorer(
    pool_b_train: DataLoader,
    pool_b_val: Optional[DataLoader],
    base_model: Optional[BaseWorldModel],
    cfg: TrainConfig,
    device: torch.device,
    *,
    use_base_z: Optional[bool] = None,
    use_grip: bool = True,
) -> Tuple[GripReader, FixtureEncoder, SeatingScorer, Optional[Tuple[FixtureEncoder, NoGripSeatingScorer]], Dict[str, float]]:
    """Train R/V/Q on Pool B. With no validation loader, freeze the final step."""
    flag_z = cfg.use_base_z if use_base_z is None else use_base_z
    if flag_z and base_model is None:
        raise ValueError("base_model must be provided when use_base_z=True")
    if base_model is not None:
        base_model.eval()

    reader = GripReader(c_dim=cfg.c_dim).to(device)
    reader.requires_grad_(use_grip)
    v_enc = FixtureEncoder(v_dim=cfg.v_dim).to(device)
    scorer = SeatingScorer(
        c_dim=cfg.c_dim, v_dim=cfg.v_dim, z_dim=cfg.z_dim, use_base_z=flag_z
    ).to(device)
    params = list(reader.parameters()) + list(v_enc.parameters()) + list(scorer.parameters())
    n_epochs = max(cfg.reader_epochs, math.ceil(cfg.min_reader_steps / max(1, len(pool_b_train))))
    opt = torch.optim.AdamW(params, lr=cfg.reader_lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_epochs), eta_min=cfg.reader_lr * 0.05)
    pos_weight = _compute_pos_weight(pool_b_train, device)

    best_key = (-1e9, -1.0, -1.0)
    best_state = None
    for _ in range(n_epochs):
        reader.train()
        v_enc.train()
        scorer.train()
        for batch in pool_b_train:
            wr_raw = batch["wr_arr"].to(device)
            nest_raw = batch["nest_crop"].to(device)
            fin = batch["finger_arr"].to(device)
            y = batch["seat_label"].to(device)
            if cfg.augment:
                wr1 = _augment_tensor_batch(wr_raw, strong=False)
                nest1 = _augment_tensor_batch(nest_raw, strong=True)
                wr2 = _augment_tensor_batch(wr_raw, strong=False)
                nest2 = _augment_tensor_batch(nest_raw, strong=True)
            else:
                wr1, nest1 = wr_raw, nest_raw
                wr2, nest2 = wr_raw, nest_raw

            v = v_enc(nest1)
            c = reader(wr1, fin) if use_grip else v.new_zeros((len(v), cfg.c_dim))
            z_arr = None
            if flag_z:
                with torch.no_grad():
                    z_arr = base_model.encode_arrival(
                        batch["ws_arr"].to(device),
                        wr_raw,
                        batch["q_arr_hist"].to(device),
                        batch["tip_arr"].to(device),
                    )
            bce = F.binary_cross_entropy_with_logits(scorer(c, v, z_arr), y, pos_weight=pos_weight)
            # Self-supervised VICReg (invariance + variance + covariance) over single-image
            # augmentations: prevents R/V from saturating variance via augmentation noise and
            # breaks the Pool B near/far XOR saddle point reproducibly without group IDs.
            var_reg = _variance_hinge(c) + _variance_hinge(v)
            cov_reg = _covariance_penalty(c) + _covariance_penalty(v)
            loss = bce + cfg.vicreg_var_weight * var_reg + cfg.vicreg_cov_weight * cov_reg
            if cfg.augment and cfg.vicreg_inv_weight > 0.0:
                c2 = reader(wr2, fin) if use_grip else c
                v2 = v_enc(nest2)
                inv_reg = F.mse_loss(c, c2) + F.mse_loss(v, v2)
                var_reg2 = _variance_hinge(c2) + _variance_hinge(v2)
                loss = loss + cfg.vicreg_inv_weight * (inv_reg + 0.5 * var_reg2)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()

        sched.step()
        if pool_b_val is None:
            continue
        m = _eval_reader_scorer(reader, v_enc, scorer, pool_b_val, device, base_model=base_model,
                                use_grip=use_grip)
        key = (-round(m["brier"], 5), round(m["auroc"], 4), round(m["bal_acc"], 4))
        if key > best_key:
            best_key = key
            best_state = (
                copy.deepcopy(reader.state_dict()),
                copy.deepcopy(v_enc.state_dict()),
                copy.deepcopy(scorer.state_dict()),
                m,
            )

    if best_state is not None:
        reader.load_state_dict(best_state[0])
        v_enc.load_state_dict(best_state[1])
        scorer.load_state_dict(best_state[2])
        dev_metrics = best_state[3]
    elif pool_b_val is not None:
        dev_metrics = _eval_reader_scorer(reader, v_enc, scorer, pool_b_val, device, base_model=base_model,
                                          use_grip=use_grip)
    else:
        dev_metrics = {}

    for mod in (reader, v_enc, scorer):
        mod.requires_grad_(False)
        mod.eval()

    no_grip_pair = None
    if base_model is not None and pool_b_val is not None:
        ng_v, ng_q, ng_metrics = train_frozen_base_head(
            base_model, pool_b_train, pool_b_val, epochs=cfg.reader_epochs, lr=cfg.lr, device=device
        )
        ng_v.requires_grad_(False).eval()
        ng_q.requires_grad_(False).eval()
        no_grip_pair = (ng_v, ng_q)
        dev_metrics = {**dev_metrics, **{f"no_grip_{k}": v for k, v in ng_metrics.items()}}

    return reader, v_enc, scorer, no_grip_pair, dev_metrics


def train_grip_adapter(
    pool_a_train: DataLoader,
    pool_a_val: DataLoader,
    base_model: BaseWorldModel,
    frozen_reader: GripReader,
    cfg: TrainConfig,
    device: torch.device,
) -> Tuple[GripTransitionAdapter, Dict[str, float]]:
    """Stage 3: Retroactively label Pool A with frozen R and train 2-step adapter G (100% fixture-free)."""
    base_model.eval()
    frozen_reader.eval()
    adapter = GripTransitionAdapter(c_dim=cfg.c_dim, z_dim=cfg.z_dim).to(device)
    opt = torch.optim.AdamW(adapter.parameters(), lr=cfg.lr, weight_decay=1e-4)

    best_loss = float("inf")
    best_state = None
    for _ in range(cfg.adapter_epochs):
        adapter.train()
        for batch in pool_a_train:
            ws_p = batch["ws_pickup"].to(device)
            wr_s = batch["wr_start"].to(device)
            wr_l = batch["wr_lift"].to(device)
            wr_a = batch["wr_arr"].to(device)
            q_s = batch["q_start"].to(device)
            t_s = batch["tip_start"].to(device)
            f_l = batch["finger_lift"].to(device)
            f_a = batch["finger_arr"].to(device)
            g_cmd = batch["grasp_cmd"].to(device)
            goal = batch["carry_goal"].to(device)

            with torch.no_grad():
                z0 = base_model.encode_start(ws_p, wr_s, q_s, t_s)
                z_lift_hat, _ = base_model.step_grasp(z0, g_cmd)
                z_lift_obs = base_model.encode_lift(wr_l, batch["q_lift"].to(device), batch["tip_lift"].to(device))
                c_arr_target = frozen_reader(wr_a, f_a)
                c_lift_target = frozen_reader(wr_l, f_l)

            out = adapter.rollout(ws_p, wr_s, q_s, z0, z_lift_hat, g_cmd, goal)
            c_arr_from_lift = adapter.carry_from_lift_code(c_lift_target, z_lift_obs, goal)

            loss = (
                _code_distill_loss(out["c_arr_hat"], c_arr_target)
                + 0.25 * _code_distill_loss(out["c_lift_hat"], c_lift_target)
                + 0.50 * _code_distill_loss(c_arr_from_lift, c_arr_target)
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 5.0)
            opt.step()

        val_m = _eval_adapter(adapter, base_model, frozen_reader, pool_a_val, device)
        if val_m["arr_mse"] < best_loss:
            best_loss = val_m["arr_mse"]
            best_state = (copy.deepcopy(adapter.state_dict()), val_m)

    if best_state is not None:
        adapter.load_state_dict(best_state[0])
        metrics = best_state[1]
    else:
        metrics = _eval_adapter(adapter, base_model, frozen_reader, pool_a_val, device)
    adapter.requires_grad_(False).eval()
    return adapter, metrics


@torch.no_grad()
def _eval_adapter(
    adapter: GripTransitionAdapter,
    base_model: BaseWorldModel,
    frozen_reader: GripReader,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    adapter.eval()
    mses, coss, lift_coss = [], [], []
    for batch in loader:
        ws_p = batch["ws_pickup"].to(device)
        wr_s = batch["wr_start"].to(device)
        wr_l = batch["wr_lift"].to(device)
        wr_a = batch["wr_arr"].to(device)
        q_s = batch["q_start"].to(device)
        t_s = batch["tip_start"].to(device)
        f_l = batch["finger_lift"].to(device)
        f_a = batch["finger_arr"].to(device)
        g_cmd = batch["grasp_cmd"].to(device)
        goal = batch["carry_goal"].to(device)

        z0 = base_model.encode_start(ws_p, wr_s, q_s, t_s)
        z_lift_hat, _ = base_model.step_grasp(z0, g_cmd)
        z_lift_obs = base_model.encode_lift(wr_l, batch["q_lift"].to(device), batch["tip_lift"].to(device))
        c_arr_t = frozen_reader(wr_a, f_a)
        c_lift_t = frozen_reader(wr_l, f_l)
        out = adapter.rollout(ws_p, wr_s, q_s, z0, z_lift_hat, g_cmd, goal)
        c_from_lift = adapter.carry_from_lift_code(c_lift_t, z_lift_obs, goal)

        mses.append(float(F.mse_loss(out["c_arr_hat"], c_arr_t).item()))
        coss.append(float(F.cosine_similarity(out["c_arr_hat"], c_arr_t, dim=-1).mean().item()))
        lift_coss.append(float(F.cosine_similarity(c_from_lift, c_arr_t, dim=-1).mean().item()))
    return {
        "arr_mse": float(np.mean(mses)) if mses else 0.0,
        "arr_cos": float(np.mean(coss)) if coss else 0.0,
        "lift_to_arr_cos": float(np.mean(lift_coss)) if lift_coss else 0.0,
    }


@torch.no_grad()
def run_mini_pilot_screen(
    pool_b_root: str | Path,
    pool_a_root: str | Path,
    out_dir: str | Path,
    cfg: TrainConfig,
    device: torch.device,
    *,
    seed: int = 0,
) -> Dict[str, object]:
    """Run the A-only mini-pilot cross-pool Grip Reader observability check.

    1. Group-split Pool B by matched_hold_group; train (R, V, Q) with use_base_z=False.
    2. Freeze (R, V, Q) BEFORE loading Pool A tray arrivals.
    3. Verify hold separation on Pool B dev and cross-pool score-ranking consistency on Pool A.
    """
    set_seed(seed)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    full_b = PoolBDataset(pool_b_root, augment=False)
    train_g, val_g = group_split_ids(full_b.groups, val_frac=cfg.val_frac, seed=seed)
    # train_downstream_reader_scorer applies two-view on-device augmentation when cfg.augment=True.
    ds_b_tr = PoolBDataset(pool_b_root, split_groups=train_g, augment=False, seed=seed)
    ds_b_va = PoolBDataset(pool_b_root, split_groups=val_g, augment=False, seed=seed)
    dl_b_tr = DataLoader(ds_b_tr, batch_size=min(cfg.batch_size, max(1, len(ds_b_tr))), shuffle=True)
    dl_b_va = DataLoader(ds_b_va, batch_size=max(1, len(ds_b_va)), shuffle=False)

    with torch.enable_grad():
        reader, v_enc, scorer, _, dev_metrics = train_downstream_reader_scorer(
            dl_b_tr, dl_b_va, base_model=None, cfg=cfg, device=device, use_base_z=False
        )

    # Strictly freeze BEFORE loading Pool A tray arrivals.
    for mod in (reader, v_enc, scorer):
        mod.requires_grad_(False).eval()

    # Extract frozen codes and nest embeddings on Pool B dev.
    b_codes, b_groups, b_v, b_ids = [], [], [], []
    for batch in dl_b_va:
        c = reader(batch["wr_arr"].to(device), batch["finger_arr"].to(device)).cpu().numpy()
        v = v_enc(batch["nest_crop"].to(device)).cpu()
        b_codes.append(c)
        b_v.append(v)
        b_groups.extend(batch["matched_hold_group"])
        b_ids.extend(batch["trial_id"])
    b_codes_arr = np.concatenate(b_codes, axis=0)
    b_v_all = torch.cat(b_v, dim=0).to(device)

    # Hold separation ratio across matched_hold_group on Pool B dev.
    intra, inter = [], []
    for i in range(len(b_groups)):
        for j in range(i + 1, len(b_groups)):
            dist = float(np.linalg.norm(b_codes_arr[i] - b_codes_arr[j]))
            if b_groups[i] == b_groups[j]:
                intra.append(dist)
            else:
                inter.append(dist)
    mean_intra = float(np.mean(intra)) if intra else 0.0
    mean_inter = float(np.mean(inter)) if inter else 0.0
    sep_ratio = float(mean_inter / max(mean_intra, 1e-6))

    # Inspect frozen (R, V, Q) on Pool A tray arrivals (zero gradient updates).
    ds_a = PoolADataset(pool_a_root, augment=False)
    dl_a = DataLoader(ds_a, batch_size=max(1, len(ds_a)), shuffle=False)
    a_codes, a_ids = [], []
    for batch in dl_a:
        c = reader(batch["wr_arr"].to(device), batch["finger_arr"].to(device)).cpu().numpy()
        a_codes.append(c)
        a_ids.extend(batch["trial_id"])
    a_codes_arr = np.concatenate(a_codes, axis=0)

    # Score every Pool B dev hold and Pool A tray arrival against the same Pool B dev fixture embeddings.
    def score_matrix(codes_np: np.ndarray) -> np.ndarray:
        ct = torch.from_numpy(codes_np).to(device=device, dtype=torch.float32)
        n_h, n_f = ct.shape[0], b_v_all.shape[0]
        c_rep = ct.unsqueeze(1).expand(n_h, n_f, -1).reshape(n_h * n_f, -1)
        v_rep = b_v_all.unsqueeze(0).expand(n_h, n_f, -1).reshape(n_h * n_f, -1)
        probs = torch.sigmoid(scorer(c_rep, v_rep)).view(n_h, n_f)
        return probs.cpu().numpy()

    b_score_mat = score_matrix(b_codes_arr)
    a_score_mat = score_matrix(a_codes_arr)

    # Cross-pool nearest-neighbor cosine similarity & score-profile Spearman rank agreement.
    a_norm = a_codes_arr / np.maximum(np.linalg.norm(a_codes_arr, axis=1, keepdims=True), 1e-8)
    b_norm = b_codes_arr / np.maximum(np.linalg.norm(b_codes_arr, axis=1, keepdims=True), 1e-8)
    sim_mat = a_norm @ b_norm.T
    nn_idx = sim_mat.argmax(axis=1)
    nn_cos = [float(sim_mat[i, nn_idx[i]]) for i in range(len(a_ids))]
    nn_spearman = [spearman_rank_corr(a_score_mat[i], b_score_mat[nn_idx[i]]) for i in range(len(a_ids))]

    report = {
        "seed": seed,
        "pool_b_train_n": len(ds_b_tr),
        "pool_b_val_n": len(ds_b_va),
        "pool_b_unknown_skipped": full_b.n_unknown_skipped,
        "pool_a_n": len(ds_a),
        "pool_b_dev_metrics": dev_metrics,
        "rack_hold_separation": {
            "mean_intra_group_dist": mean_intra,
            "mean_inter_group_dist": mean_inter,
            "separation_ratio": sep_ratio,
        },
        "cross_pool_tray_to_rack": {
            "mean_nn_cosine": float(np.mean(nn_cos)) if nn_cos else 0.0,
            "min_nn_cosine": float(np.min(nn_cos)) if nn_cos else 0.0,
            "mean_nn_score_spearman": float(np.mean(nn_spearman)) if nn_spearman else 0.0,
            "tray_score_std_across_holds": float(a_score_mat.std(axis=0).mean()),
            "matches": [
                {
                    "tray_trial": a_ids[i],
                    "nearest_rack_trial": b_ids[nn_idx[i]],
                    "cosine": nn_cos[i],
                    "score_spearman": nn_spearman[i],
                }
                for i in range(len(a_ids))
            ],
        },
    }
    (out_path / "mini_pilot_report.json").write_text(json.dumps(report, indent=2) + "\n")
    torch.save(
        {
            "config": asdict(cfg),
            "seed": seed,
            "reader": reader.state_dict(),
            "fixture_enc": v_enc.state_dict(),
            "scorer": scorer.state_dict(),
        },
        out_path / "reader_bundle.pt",
    )
    return report


def full_pool_split(dataset, group_field: str, val_frac: float):
    """Resolve a published split against the actual records before fitting any weights."""
    path = dataset.root / "groups.json"
    ids = [entry[1]["trial_id"] for entry in dataset.entries]
    records = dict(zip(ids, dataset.groups))
    if len(records) != len(ids) or any(entry[0].name != entry[1]["trial_id"] for entry in dataset.entries):
        raise ValueError(f"Invalid or duplicate trial IDs in {dataset.root}")
    if not path.exists():
        manifest = dataset.root / "manifest.json"
        if manifest.exists() and json.loads(manifest.read_text()).get("collection_mode") in ("a", "b"):
            raise FileNotFoundError(f"Production dataset is missing its published split: {path}")
        train, dev = group_split_ids(dataset.groups, val_frac=val_frac, seed=0)
        return train, dev, {"source": "legacy_group_split"}

    raw = path.read_bytes()
    splits = json.loads(raw)
    if not {"train", "development"} <= splits.keys() or set(splits) - {"train", "development", "qualification"}:
        raise ValueError(f"Unexpected partitions in {path}")
    sessions_seen, groups_seen, ids_seen = set(), set(), set()
    by_split = {}
    receipt = {"source": "groups.json", "sha256": hashlib.sha256(raw).hexdigest(), "trial_ids": {}}
    for name, sessions in splits.items():
        partition_groups, partition_ids = set(), set()
        for session in sessions:
            sid = session["session_id"]
            groups = set(session["groups"])
            trials = set(session["trial_ids"])
            if (sid in sessions_seen or groups & groups_seen or trials & ids_seen
                    or len(groups) != len(session["groups"]) or len(trials) != len(session["trial_ids"])):
                raise ValueError(f"Repeated session, group, or trial in {path}: {sid}")
            if not trials or not trials <= records.keys() or {records[i] for i in trials} != groups:
                raise ValueError(f"Published {group_field} membership differs from trial records: {sid}")
            sessions_seen.add(sid)
            groups_seen.update(groups)
            ids_seen.update(trials)
            partition_groups.update(groups)
            partition_ids.update(trials)
        by_split[name] = partition_groups
        receipt["trial_ids"][name] = sorted(partition_ids)
    if ids_seen != records.keys() or not by_split["train"] or not by_split["development"]:
        raise ValueError(f"Incomplete published train/development split: {path}")
    return by_split["train"], by_split["development"], receipt


def run_full_training(
    pool_a_root: str | Path,
    pool_b_root: str | Path,
    out_dir: str | Path,
    seeds: List[int],
    cfg: TrainConfig,
    device: torch.device,
) -> Dict[str, object]:
    """Run full multi-seed training of our world-model revision + all matched ICML controls."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    full_a = PoolADataset(pool_a_root, augment=False)
    full_b = PoolBDataset(pool_b_root, augment=False, include_unknown=(Path(pool_b_root) / "groups.json").exists())
    a_train_g, a_val_g, a_split = full_pool_split(full_a, "session_group", cfg.val_frac)
    b_train_g, b_val_g, b_split = full_pool_split(full_b, "matched_hold_group", cfg.val_frac)
    if (a_split["source"] == "groups.json") != (b_split["source"] == "groups.json"):
        raise ValueError("Both full pools must supply published splits when either does")

    per_seed = []
    manifest_hashes = {}
    for seed in seeds:
        set_seed(seed)
        ds_a_tr = PoolADataset(pool_a_root, split_groups=a_train_g, augment=cfg.augment, seed=seed)
        ds_a_va = PoolADataset(pool_a_root, split_groups=a_val_g, augment=False, seed=seed)
        ds_b_tr_clean = PoolBDataset(pool_b_root, split_groups=b_train_g, augment=False, seed=seed)
        ds_b_tr = PoolBDataset(pool_b_root, split_groups=b_train_g, augment=cfg.augment, seed=seed)
        ds_b_va = PoolBDataset(pool_b_root, split_groups=b_val_g, augment=False, seed=seed)

        dl_a_tr = DataLoader(ds_a_tr, batch_size=min(cfg.batch_size, max(1, len(ds_a_tr))), shuffle=True)
        dl_a_va = DataLoader(ds_a_va, batch_size=max(1, len(ds_a_va)), shuffle=False)
        dl_b_tr_clean = DataLoader(ds_b_tr_clean, batch_size=min(cfg.batch_size, max(1, len(ds_b_tr_clean))), shuffle=True)
        dl_b_tr = DataLoader(ds_b_tr, batch_size=min(cfg.batch_size, max(1, len(ds_b_tr))), shuffle=True)
        dl_b_va = DataLoader(ds_b_va, batch_size=max(1, len(ds_b_va)), shuffle=False)

        # Stage 1: Base World Model (E, F)
        base_model, base_m = train_base_world_model(dl_a_tr, dl_a_va, cfg, device)

        # Stage 2: Downstream Grip Reader R + Fixture Encoder V + Seating Scorer Q (+ trained no-grip ablation)
        reader, v_enc, scorer, no_grip_pair, reader_m = train_downstream_reader_scorer(
            dl_b_tr_clean, dl_b_va, base_model, cfg, device, use_base_z=cfg.use_base_z
        )
        assert no_grip_pair is not None
        ng_v, ng_q = no_grip_pair

        # Stage 3: Retroactive Relabeling & Grip Transition Adapter G (100% fixture-free)
        adapter, adapter_m = train_grip_adapter(dl_a_tr, dl_a_va, base_model, reader, cfg, device)

        # Matched ICML Controls
        fb_v, fb_q, fb_m = train_frozen_base_head(
            base_model, dl_b_tr, dl_b_va, epochs=cfg.baseline_epochs, lr=cfg.lr, device=device
        )
        rep_base, rep_v, rep_q, rep_m = train_fixed_latent_replay(
            base_model, dl_a_tr, dl_a_va, dl_b_tr, dl_b_va,
            replay_epochs=cfg.replay_epochs, head_epochs=cfg.baseline_epochs, lr=cfg.lr, device=device,
        )
        jf_base, jf_v, jf_q, jf_m = train_joint_finetune(
            base_model, dl_a_tr, dl_a_va, dl_b_tr, dl_b_va,
            epochs=cfg.baseline_epochs, lr=cfg.lr * 0.5, device=device,
        )
        direct_ranker, direct_m = train_direct_rgb_ranker(
            base_model, reader, v_enc, scorer, dl_a_tr, dl_b_tr, dl_a_va, dl_b_va,
            epochs=cfg.baseline_epochs, lr=cfg.lr, device=device,
        )

        sdir = out_path / f"seed_{seed}"
        sdir.mkdir(parents=True, exist_ok=True)
        ckpt_path = sdir / "bundle.pt"
        torch.save(
            {
                "config": asdict(cfg),
                "seed": seed,
                "base_model": base_model.state_dict(),
                "reader": reader.state_dict(),
                "fixture_enc": v_enc.state_dict(),
                "scorer": scorer.state_dict(),
                "adapter": adapter.state_dict(),
                "no_grip_v": ng_v.state_dict(),
                "no_grip_q": ng_q.state_dict(),
                "frozen_base_v": fb_v.state_dict(),
                "frozen_base_q": fb_q.state_dict(),
                "replay_base": rep_base.state_dict(),
                "replay_v": rep_v.state_dict(),
                "replay_q": rep_q.state_dict(),
                "joint_base": jf_base.state_dict(),
                "joint_v": jf_v.state_dict(),
                "joint_q": jf_q.state_dict(),
                "direct_ranker": direct_ranker.state_dict(),
            },
            ckpt_path,
        )
        manifest_hashes[f"seed_{seed}/bundle.pt"] = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
        per_seed.append(
            {
                "seed": seed,
                "base_val": base_m,
                "reader_dev": reader_m,
                "adapter_val": adapter_m,
                "frozen_base_dev": fb_m,
                "fixed_latent_replay_dev": rep_m,
                "joint_finetune_dev": jf_m,
                "direct_ranker_val": direct_m,
            }
        )

    summary = {
        "config": asdict(cfg),
        "pool_a_split": {**a_split, "train_groups": sorted(a_train_g), "val_groups": sorted(a_val_g)},
        "pool_b_split": {**b_split, "train_groups": sorted(b_train_g), "val_groups": sorted(b_val_g)},
        "per_seed": per_seed,
        "checkpoint_sha256": manifest_hashes,
    }
    (out_path / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Train TheOneWAM world-model revision and matched baselines.")
    p.add_argument("--mode", choices=("mini_pilot", "full"), required=True)
    p.add_argument("--pool-a", type=Path, required=True)
    p.add_argument("--pool-b", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=35)
    p.add_argument("--use-base-z", action="store_true", help="Condition Q on a compressed base z_arr bottleneck in addition to (c, v).")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    cfg = TrainConfig(
        base_epochs=args.epochs,
        reader_epochs=args.epochs + 10,
        adapter_epochs=args.epochs + 10,
        baseline_epochs=args.epochs,
        use_base_z=args.use_base_z,
    )
    device = torch.device(args.device)
    if args.mode == "mini_pilot":
        rep = run_mini_pilot_screen(args.pool_b, args.pool_a, args.out, cfg, device, seed=args.seeds[0])
        print(json.dumps(rep, indent=2))
    else:
        rep = run_full_training(args.pool_a, args.pool_b, args.out, args.seeds, cfg, device)
        print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
