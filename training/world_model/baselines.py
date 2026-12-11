"""Matched ICML control baselines sharing identical Pool A + Pool B raw sensor data.

Controls implemented:
1. FrozenBaseHead: frozen base (E, F) + FixtureEncoder + NoGripSeatingScorer on Pool B.
2. FixedLatentReplay (SE-JEPA-inspired control): frozen encoder E, extra EMA/target latent
   replay sharpening F_grasp/F_carry on Pool A, then FixtureEncoder + NoGripSeatingScorer on Pool B.
3. JointFinetune (DAF-inspired control): unfrozen (E, F) jointly trained on Pool A dynamics
   and Pool B seating BCE, plus old-task Pool A transport retention tracking.
4. DirectRGBRanker (same-target direct scorer): trained directly on pre-pickup RGB + fixture crop
   using soft teacher targets from the EXACT same frozen (E, R, V, Q) teacher.
"""

from __future__ import annotations

import copy
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .metrics import auroc, balanced_accuracy, brier_score
from .models import BaseWorldModel, CoordConvStem, FixtureEncoder, NoGripSeatingScorer, make_mlp


class DirectRGBRanker(nn.Module):
    """Direct pre-pickup RGB-to-seating scorer without factored grip code c rollout."""

    def __init__(self, hidden_dim: int = 128):
        super().__init__()
        self.pickup_enc = CoordConvStem(3, 48)
        self.wrist_enc = CoordConvStem(3, 32)
        self.nest_enc = CoordConvStem(3, 32)
        self.head = make_mlp(48 + 32 + 32 + 9 + 1 + 3, hidden_dim, 1, dropout=0.15)

    def forward(
        self,
        ws_pickup: torch.Tensor,
        wr_start: torch.Tensor,
        q_start: torch.Tensor,
        nest_crop: torch.Tensor,
        grasp_cmd: torch.Tensor,
        carry_goal: torch.Tensor,
    ) -> torch.Tensor:
        fp = self.pickup_enc(ws_pickup)
        fw = self.wrist_enc(wr_start)
        fn = self.nest_enc(nest_crop)
        return self.head(torch.cat([fp, fw, fn, q_start, grasp_cmd, carry_goal], dim=-1))


@torch.no_grad()
def evaluate_transport_retention(
    base_model: BaseWorldModel, loader: DataLoader, device: torch.device
) -> Dict[str, float]:
    """Measure Pool A transport dynamics & outcome retention (detects forgetting)."""
    base_model.eval()
    lat_errs, tip_errs, gap_errs = [], [], []
    y_arr, p_arr = [], []
    for batch in loader:
        ws_p = batch["ws_pickup"].to(device)
        wr_s = batch["wr_start"].to(device)
        wr_l = batch["wr_lift"].to(device)
        ws_a = batch["ws_arr"].to(device)
        wr_a = batch["wr_arr"].to(device)
        q_s = batch["q_start"].to(device)
        q_l = batch["q_lift"].to(device)
        q_a = batch["q_arr_hist"].to(device)
        t_s = batch["tip_start"].to(device)
        t_l = batch["tip_lift"].to(device)
        t_a = batch["tip_arr"].to(device)
        gap = batch["gap_arr"].to(device)
        g_cmd = batch["grasp_cmd"].to(device)
        goal = batch["carry_goal"].to(device)

        z0 = base_model.encode_start(ws_p, wr_s, q_s, t_s)
        zl = base_model.encode_lift(wr_l, q_l, t_l)
        za = base_model.encode_arrival(ws_a, wr_a, q_a, t_a)
        out = base_model.rollout(z0, g_cmd, goal)
        lat_errs.append(float(F.mse_loss(out["z_arr"], za).item() + F.mse_loss(out["z_lift"], zl).item()))
        tip_errs.append(float(torch.linalg.norm(out["tip_arr"] - t_a, dim=-1).mean().item() * 1000.0))
        gap_errs.append(float(torch.abs(out["gap_arr"] - gap).mean().item() * 1000.0))
        y_arr.extend(batch["arrived"].squeeze(-1).tolist())
        p_arr.extend(torch.sigmoid(out["logit_arr"]).squeeze(-1).cpu().tolist())
    return {
        "latent_mse": float(np.mean(lat_errs)) if lat_errs else 0.0,
        "tip_err_mm": float(np.mean(tip_errs)) if tip_errs else 0.0,
        "gap_err_mm": float(np.mean(gap_errs)) if gap_errs else 0.0,
        "arrival_brier": brier_score(y_arr, p_arr),
    }


def _pos_weight_from_loader(loader: DataLoader, device: torch.device) -> torch.Tensor:
    ys = torch.cat([b["seat_label"] for b in loader], dim=0)
    n_pos = float((ys > 0.5).sum().item())
    n_neg = float((ys <= 0.5).sum().item())
    w = min(6.0, max(1.0, n_neg / max(n_pos, 1.0)))
    return torch.tensor([w], dtype=torch.float32, device=device)


def train_frozen_base_head(
    base_model: BaseWorldModel,
    pool_b_train: DataLoader,
    pool_b_val: DataLoader,
    *,
    epochs: int = 30,
    lr: float = 1e-3,
    device: torch.device,
) -> Tuple[FixtureEncoder, NoGripSeatingScorer, Dict[str, float]]:
    """Train FixtureEncoder + NoGripSeatingScorer on frozen base latent z_arr."""
    base_model.eval()
    v_enc = FixtureEncoder().to(device)
    scorer = NoGripSeatingScorer(v_dim=v_enc.v_dim, z_dim=base_model.z_dim).to(device)
    opt = torch.optim.AdamW(list(v_enc.parameters()) + list(scorer.parameters()), lr=lr, weight_decay=1e-4)
    pos_weight = _pos_weight_from_loader(pool_b_train, device)

    best_score = -1.0
    best_state = None
    for _ in range(epochs):
        v_enc.train()
        scorer.train()
        for batch in pool_b_train:
            with torch.no_grad():
                z_arr = base_model.encode_arrival(
                    batch["ws_arr"].to(device),
                    batch["wr_arr"].to(device),
                    batch["q_arr_hist"].to(device),
                    batch["tip_arr"].to(device),
                )
            v = v_enc(batch["nest_crop"].to(device))
            logits = scorer(z_arr, v)
            loss = F.binary_cross_entropy_with_logits(logits, batch["seat_label"].to(device), pos_weight=pos_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()

        metrics = _eval_nogrip_pool_b(base_model, v_enc, scorer, pool_b_val, device)
        if metrics["auroc"] >= best_score:
            best_score = metrics["auroc"]
            best_state = (copy.deepcopy(v_enc.state_dict()), copy.deepcopy(scorer.state_dict()), metrics)

    if best_state is not None:
        v_enc.load_state_dict(best_state[0])
        scorer.load_state_dict(best_state[1])
        final_metrics = best_state[2]
    else:
        final_metrics = _eval_nogrip_pool_b(base_model, v_enc, scorer, pool_b_val, device)
    return v_enc, scorer, final_metrics


@torch.no_grad()
def _eval_nogrip_pool_b(
    base_model: BaseWorldModel,
    v_enc: FixtureEncoder,
    scorer: NoGripSeatingScorer,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    base_model.eval()
    v_enc.eval()
    scorer.eval()
    ys, ps = [], []
    for batch in loader:
        z_arr = base_model.encode_arrival(
            batch["ws_arr"].to(device),
            batch["wr_arr"].to(device),
            batch["q_arr_hist"].to(device),
            batch["tip_arr"].to(device),
        )
        v = v_enc(batch["nest_crop"].to(device))
        probs = torch.sigmoid(scorer(z_arr, v)).squeeze(-1).cpu().tolist()
        ys.extend(batch["seat_label"].squeeze(-1).tolist())
        ps.extend(probs)
    return {
        "bal_acc": balanced_accuracy(ys, ps),
        "auroc": auroc(ys, ps),
        "brier": brier_score(ys, ps),
    }


def train_fixed_latent_replay(
    base_model: BaseWorldModel,
    pool_a_train: DataLoader,
    pool_a_val: DataLoader,
    pool_b_train: DataLoader,
    pool_b_val: DataLoader,
    *,
    replay_epochs: int = 20,
    head_epochs: int = 30,
    lr: float = 1e-3,
    device: torch.device,
) -> Tuple[BaseWorldModel, FixtureEncoder, NoGripSeatingScorer, Dict[str, float]]:
    """SE-JEPA-inspired fixed-latent replay control: freeze encoders, refine F on Pool A, fit Q on Pool B."""
    model = copy.deepcopy(base_model).to(device)
    for name, p in model.named_parameters():
        p.requires_grad_(
            name.startswith("f_grasp")
            or name.startswith("f_carry")
            or name.startswith("lift_head")
            or name.startswith("arr_head")
            or name.startswith("tip_head")
            or name.startswith("gap_head")
        )
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)

    for _ in range(replay_epochs):
        model.eval()
        model.f_grasp.train()
        model.f_carry.train()
        for batch in pool_a_train:
            with torch.no_grad():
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
                F.mse_loss(out["z_lift"], zl)
                + F.mse_loss(out["z_arr"], za)
                + F.binary_cross_entropy_with_logits(out["logit_lift"], batch["lifted"].to(device))
                + F.binary_cross_entropy_with_logits(out["logit_arr"], batch["arrived"].to(device))
                + 10.0 * F.mse_loss(out["tip_arr"], batch["tip_arr"].to(device))
                + 10.0 * F.mse_loss(out["gap_arr"], batch["gap_arr"].to(device))
            )
            opt.zero_grad()
            loss.backward()
            opt.step()

    model.freeze()
    v_enc, scorer, dev_metrics = train_frozen_base_head(
        model, pool_b_train, pool_b_val, epochs=head_epochs, lr=lr, device=device
    )
    ret = evaluate_transport_retention(model, pool_a_val, device)
    return model, v_enc, scorer, {**dev_metrics, **{f"retention_{k}": v for k, v in ret.items()}}


def train_joint_finetune(
    base_model: BaseWorldModel,
    pool_a_train: DataLoader,
    pool_a_val: DataLoader,
    pool_b_train: DataLoader,
    pool_b_val: DataLoader,
    *,
    epochs: int = 30,
    lr: float = 5e-4,
    device: torch.device,
) -> Tuple[BaseWorldModel, FixtureEncoder, NoGripSeatingScorer, Dict[str, float]]:
    """DAF-inspired joint fine-tuning control: unfreeze (E, F) jointly on Pool A + Pool B."""
    model = copy.deepcopy(base_model).to(device)
    model.requires_grad_(True)
    v_enc = FixtureEncoder().to(device)
    scorer = NoGripSeatingScorer(v_dim=v_enc.v_dim, z_dim=model.z_dim).to(device)
    params = list(model.parameters()) + list(v_enc.parameters()) + list(scorer.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    pos_weight = _pos_weight_from_loader(pool_b_train, device)

    iter_b = iter(pool_b_train)
    best_score = -1.0
    best_state = None
    for _ in range(epochs):
        model.train()
        v_enc.train()
        scorer.train()
        for batch_a in pool_a_train:
            try:
                batch_b = next(iter_b)
            except StopIteration:
                iter_b = iter(pool_b_train)
                batch_b = next(iter_b)

            # Pool A transport dynamics step
            z0 = model.encode_start(
                batch_a["ws_pickup"].to(device),
                batch_a["wr_start"].to(device),
                batch_a["q_start"].to(device),
                batch_a["tip_start"].to(device),
            )
            zl = model.encode_lift(
                batch_a["wr_lift"].to(device),
                batch_a["q_lift"].to(device),
                batch_a["tip_lift"].to(device),
            )
            za = model.encode_arrival(
                batch_a["ws_arr"].to(device),
                batch_a["wr_arr"].to(device),
                batch_a["q_arr_hist"].to(device),
                batch_a["tip_arr"].to(device),
            )
            out = model.rollout(z0, batch_a["grasp_cmd"].to(device), batch_a["carry_goal"].to(device))
            loss_a = (
                F.mse_loss(out["z_lift"], zl.detach())
                + F.mse_loss(out["z_arr"], za.detach())
                + F.binary_cross_entropy_with_logits(out["logit_lift"], batch_a["lifted"].to(device))
                + F.binary_cross_entropy_with_logits(out["logit_arr"], batch_a["arrived"].to(device))
                + F.mse_loss(out["tip_arr"], batch_a["tip_arr"].to(device))
            )

            # Pool B downstream seating step (backprops into E!)
            za_b = model.encode_arrival(
                batch_b["ws_arr"].to(device),
                batch_b["wr_arr"].to(device),
                batch_b["q_arr_hist"].to(device),
                batch_b["tip_arr"].to(device),
            )
            v_b = v_enc(batch_b["nest_crop"].to(device))
            loss_b = F.binary_cross_entropy_with_logits(
                scorer(za_b, v_b), batch_b["seat_label"].to(device), pos_weight=pos_weight
            )

            loss = loss_a + loss_b
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()

        dev_metrics = _eval_nogrip_pool_b(model, v_enc, scorer, pool_b_val, device)
        if dev_metrics["auroc"] >= best_score:
            best_score = dev_metrics["auroc"]
            best_state = (
                copy.deepcopy(model.state_dict()),
                copy.deepcopy(v_enc.state_dict()),
                copy.deepcopy(scorer.state_dict()),
                dev_metrics,
            )

    if best_state is not None:
        model.load_state_dict(best_state[0])
        v_enc.load_state_dict(best_state[1])
        scorer.load_state_dict(best_state[2])
        dev_metrics = best_state[3]
    ret = evaluate_transport_retention(model, pool_a_val, device)
    return model, v_enc, scorer, {**dev_metrics, **{f"retention_{k}": v for k, v in ret.items()}}


def train_direct_rgb_ranker(
    base_model: BaseWorldModel,
    frozen_reader: nn.Module,
    frozen_fixture_enc: FixtureEncoder,
    frozen_scorer: nn.Module,
    pool_a_train: DataLoader,
    pool_b_train: DataLoader,
    pool_a_val: DataLoader,
    pool_b_val: DataLoader,
    *,
    epochs: int = 30,
    lr: float = 1e-3,
    device: torch.device,
) -> Tuple[DirectRGBRanker, Dict[str, float]]:
    """Same-target direct RGB ranker distilled from the exact same frozen (E, R, V, Q) teacher."""
    base_model.eval()
    frozen_reader.eval()
    frozen_fixture_enc.eval()
    frozen_scorer.eval()

    ranker = DirectRGBRanker().to(device)
    opt = torch.optim.AdamW(ranker.parameters(), lr=lr, weight_decay=1e-4)

    # Collect pre-pickup Fixture A nest crops from Pool B train & val to cross with Pool A arrivals.
    b_train_crops = torch.cat([b["nest_crop"] for b in pool_b_train], dim=0).to(device)
    b_val_crops = torch.cat([b["nest_crop"] for b in pool_b_val], dim=0).to(device)

    best_loss = float("inf")
    best_state = None
    for _ in range(epochs):
        ranker.train()
        for batch_a in pool_a_train:
            ws_p = batch_a["ws_pickup"].to(device)
            wr_s = batch_a["wr_start"].to(device)
            q_s = batch_a["q_start"].to(device)
            g_cmd = batch_a["grasp_cmd"].to(device)
            goal = batch_a["carry_goal"].to(device)
            bsz = ws_p.shape[0]

            crop_idx = torch.randint(0, b_train_crops.shape[0], (bsz,), device=device)
            nest_crop = b_train_crops[crop_idx]

            with torch.no_grad():
                z_arr = base_model.encode_arrival(
                    batch_a["ws_arr"].to(device),
                    batch_a["wr_arr"].to(device),
                    batch_a["q_arr_hist"].to(device),
                    batch_a["tip_arr"].to(device),
                )
                c_arr = frozen_reader(batch_a["wr_arr"].to(device), batch_a["finger_arr"].to(device))
                v_crop = frozen_fixture_enc(nest_crop)
                teacher_prob = torch.sigmoid(frozen_scorer(c_arr, v_crop, z_arr))

            pred_logit = ranker(ws_p, wr_s, q_s, nest_crop, g_cmd, goal)
            loss = F.binary_cross_entropy_with_logits(pred_logit, teacher_prob)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ranker.parameters(), 5.0)
            opt.step()

        # Validation agreement against frozen teacher on held-out Pool A val × Pool B val crops.
        val_metrics = _eval_direct_ranker(
            ranker, base_model, frozen_reader, frozen_fixture_enc, frozen_scorer, pool_a_val, b_val_crops, device
        )
        if val_metrics["teacher_bce"] < best_loss:
            best_loss = val_metrics["teacher_bce"]
            best_state = (copy.deepcopy(ranker.state_dict()), val_metrics)

    if best_state is not None:
        ranker.load_state_dict(best_state[0])
        return ranker, best_state[1]
    return ranker, {"teacher_bce": float("nan"), "teacher_brier": float("nan")}


@torch.no_grad()
def _eval_direct_ranker(
    ranker: DirectRGBRanker,
    base_model: BaseWorldModel,
    frozen_reader: nn.Module,
    frozen_fixture_enc: FixtureEncoder,
    frozen_scorer: nn.Module,
    pool_a_val: DataLoader,
    val_crops: torch.Tensor,
    device: torch.device,
) -> Dict[str, float]:
    ranker.eval()
    bces, briers = [], []
    for i, batch_a in enumerate(pool_a_val):
        ws_p = batch_a["ws_pickup"].to(device)
        wr_s = batch_a["wr_start"].to(device)
        q_s = batch_a["q_start"].to(device)
        g_cmd = batch_a["grasp_cmd"].to(device)
        goal = batch_a["carry_goal"].to(device)
        bsz = ws_p.shape[0]
        idx = (torch.arange(bsz, device=device) + i * 7) % val_crops.shape[0]
        nest_crop = val_crops[idx]

        z_arr = base_model.encode_arrival(
            batch_a["ws_arr"].to(device),
            batch_a["wr_arr"].to(device),
            batch_a["q_arr_hist"].to(device),
            batch_a["tip_arr"].to(device),
        )
        c_arr = frozen_reader(batch_a["wr_arr"].to(device), batch_a["finger_arr"].to(device))
        v_crop = frozen_fixture_enc(nest_crop)
        teacher_prob = torch.sigmoid(frozen_scorer(c_arr, v_crop, z_arr))
        pred_logit = ranker(ws_p, wr_s, q_s, nest_crop, g_cmd, goal)
        bces.append(float(F.binary_cross_entropy_with_logits(pred_logit, teacher_prob).item()))
        briers.append(float(F.mse_loss(torch.sigmoid(pred_logit), teacher_prob).item()))
    return {
        "teacher_bce": float(np.mean(bces)) if bces else 0.0,
        "teacher_brier": float(np.mean(briers)) if briers else 0.0,
    }
