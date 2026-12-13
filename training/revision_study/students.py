"""Matched pre-contact students. The frozen base encodes tip_start in z0.
z_lift in every forward is the base *prediction* for the command.
"""

import torch
from torch import nn

from training.world_model.models import CoordConvStem, GripTransitionAdapter, make_mlp


def parameter_counts(student: nn.Module) -> dict[str, int]:
    """Count the student alone, including any training-only heads."""
    return {
        "trainable": sum(p.numel() for p in student.parameters() if p.requires_grad),
        "total": sum(p.numel() for p in student.parameters()),
    }


def _use_fixed_pool(stem: CoordConvStem):
    # 128px crops yield 8x8 features. These bins exactly match adaptive 4x4
    # pooling while supporting deterministic CUDA backward on the student.
    stem.grid_proj[-1] = nn.MaxPool2d(2, stride=2)


class StructuredStudent(nn.Module):
    def __init__(self):
        super().__init__()
        self.adapter = GripTransitionAdapter()
        _use_fixed_pool(self.adapter.pickup_enc)
        _use_fixed_pool(self.adapter.wrist_enc)

    def forward(self, ws_pickup, wr_start, q_start, z0, z_lift, command, goal, nest=None):
        if nest is not None:
            raise ValueError("The structured forecast cannot consume a nest")
        out = self.adapter.rollout(ws_pickup, wr_start, q_start, z0.detach(), z_lift.detach(), command, goal)
        return {"c_arr_hat": out["c_arr_hat"], "c_lift_hat": out["c_lift_hat"]}

    def observed_lift(self, c_lift, z_lift_obs, goal):
        if not self.training:
            raise RuntimeError("Observed lift is training-only")
        return self.adapter.carry_from_lift_code(c_lift.detach(), z_lift_obs.detach(), goal)


def _nest_encoder():
    # A third full CoordConvStem would exceed the entire remaining G budget.
    layers = []
    for src, dst in ((3, 8), (8, 16), (16, 24), (24, 24)):
        layers.extend([nn.Conv2d(src, dst, 3, stride=2, padding=1), nn.SiLU()])
    return nn.Sequential(
        *layers, nn.MaxPool2d(2, stride=2), nn.Flatten(),
        nn.Linear(24 * 16, 32), nn.LayerNorm(32), nn.SiLU(),
    )


class DirectStudent(nn.Module):
    """Predict a raw seating logit. No code or observed lift enters the score."""

    def __init__(self, auxiliary: bool):
        super().__init__()
        self.auxiliary = auxiliary
        # Nearest integer widths to G's trainable count, including all heads.
        width = 76 if auxiliary else 98
        self.pickup_enc = CoordConvStem(3, 48)
        self.wrist_enc = CoordConvStem(3, 32)
        _use_fixed_pool(self.pickup_enc)
        _use_fixed_pool(self.wrist_enc)
        self.nest_enc = _nest_encoder()
        self.grasp = nn.Sequential(nn.Linear(48 + 32 + 9 + 64 + 1, width), nn.LayerNorm(width), nn.SiLU())
        self.carry = nn.Sequential(nn.Linear(width + 64 + 3, width), nn.LayerNorm(width), nn.SiLU())
        self.score = make_mlp(width + 32, width, 1)
        if auxiliary:
            self.lift_head = nn.Sequential(nn.Linear(width, 4), nn.LayerNorm(4))
            self.arr_head = nn.Sequential(nn.Linear(width, 4), nn.LayerNorm(4))
            # Same independent residual diagnostic as GripTransitionAdapter.
            self.obs_delta = make_mlp(4 + 64 + 3, 96, 4)
            self.obs_norm = nn.LayerNorm(4)

    def forward(self, ws_pickup, wr_start, q_start, z0, z_lift, command, goal, nest=None):
        if nest is None:
            raise ValueError("The direct student requires a nest")
        pickup = self.pickup_enc(ws_pickup)
        wrist = self.wrist_enc(wr_start)
        lift = self.grasp(torch.cat((pickup, wrist, q_start, z0.detach(), command), dim=-1))
        arrival = self.carry(torch.cat((lift, z_lift.detach(), goal), dim=-1))
        fixture = self.nest_enc((nest - 0.5) * 2)
        out = {"logit": self.score(torch.cat((arrival, fixture), dim=-1))}
        if self.training and self.auxiliary:
            out.update(c_lift_hat=self.lift_head(lift), c_arr_hat=self.arr_head(arrival))
        return out

    def observed_lift(self, c_lift, z_lift_obs, goal):
        if not self.training or not self.auxiliary:
            raise RuntimeError("Observed lift requires the training-only direct_aux heads")
        code = c_lift.detach()
        delta = self.obs_delta(torch.cat((code, z_lift_obs.detach(), goal), dim=-1))
        return self.obs_norm(code + delta)


def make_student(arm: str) -> nn.Module:
    if arm == "structured":
        return StructuredStudent()
    if arm in ("direct", "direct_aux"):
        return DirectStudent(auxiliary=arm == "direct_aux")
    raise ValueError(f"Unknown revision student arm {arm!r}")
