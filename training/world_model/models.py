"""Compact CoordConv + SimNorm neural modules for downstream-driven world-model revision.

Architecture matches DESIGN.md and rack-revision-pilot.md:
- BaseWorldModel: 2-step GRASP -> CARRY dynamics (E, F_grasp, F_carry) trained on Pool A
- GripReader R: compact hold code c from hand-focused wrist RGB + finger encoder history
- FixtureEncoder V: pre-pickup requested-nest RGB encoder
- SeatingScorer Q / NoGripSeatingScorer: downstream placement scorers on Pool B
- GripTransitionAdapter G: 2-step pre-pickup grip forecaster trained on Pool A via frozen R
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimNorm(nn.Module):
    """TD-MPC2 style grouped softmax normalization for bounded latent representations."""

    def __init__(self, dim: int, group_size: int = 8):
        super().__init__()
        if dim % group_size != 0:
            raise ValueError(f"dim={dim} must be divisible by group_size={group_size}")
        self.dim = dim
        self.group_size = group_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape[:-1]
        y = x.view(*shape, self.dim // self.group_size, self.group_size)
        y = F.softmax(y, dim=-1)
        return y.view(*shape, self.dim)


class SpatialSoftArgmax(nn.Module):
    """Differentiable 2D spatial soft-argmax extracting (x, y) keypoints per feature map."""

    def __init__(self, in_channels: int, num_keypoints: int = 32):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, num_keypoints, kernel_size=1)
        self.num_keypoints = num_keypoints

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        b, _, h, w = feat.shape
        logits = self.proj(feat).view(b, self.num_keypoints, h * w)
        attn = F.softmax(logits, dim=-1)
        xs = torch.linspace(-1.0, 1.0, w, device=feat.device, dtype=feat.dtype)
        ys = torch.linspace(-1.0, 1.0, h, device=feat.device, dtype=feat.dtype)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        coords_x = grid_x.reshape(1, 1, h * w)
        coords_y = grid_y.reshape(1, 1, h * w)
        exp_x = (attn * coords_x).sum(dim=-1)
        exp_y = (attn * coords_y).sum(dim=-1)
        return torch.cat([exp_x, exp_y], dim=-1)


class CoordConvStem(nn.Module):
    """Compact spatial CNN + MaxPool 4x4 grid + SpatialSoftArgmax for small salient objects."""

    def __init__(self, in_channels: int = 3, out_dim: int = 64, num_keypoints: int = 24):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(96, 128, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
        )
        self.grid_proj = nn.Sequential(
            nn.Conv2d(128 + 2, 24, kernel_size=1),
            nn.SiLU(),
            nn.AdaptiveMaxPool2d((4, 4)),
        )
        self.spatial = SpatialSoftArgmax(128, num_keypoints=num_keypoints)
        self.head = nn.Sequential(
            nn.Linear(24 * 16 + 2 * num_keypoints, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )

    def _append_coords(self, feat: torch.Tensor) -> torch.Tensor:
        b, _, h, w = feat.shape
        xs = torch.linspace(-1.0, 1.0, w, device=feat.device, dtype=feat.dtype)
        ys = torch.linspace(-1.0, 1.0, h, device=feat.device, dtype=feat.dtype)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        coords = torch.stack([gx, gy], dim=0).unsqueeze(0).expand(b, -1, -1, -1)
        return torch.cat([feat, coords], dim=1)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        x = (img - 0.5) * 2.0
        f = self.conv(x)
        grid = self.grid_proj(self._append_coords(f)).flatten(1)
        kpts = self.spatial(f)
        return self.head(torch.cat([grid, kpts], dim=-1))


def make_mlp(in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.1) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.SiLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.SiLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, out_dim),
    )


class BaseWorldModel(nn.Module):
    """Task-outcome-trained base 2-step world model (E, F_grasp, F_carry) on Pool A."""

    def __init__(self, z_dim: int = 64, hidden_dim: int = 128):
        super().__init__()
        self.z_dim = z_dim
        self.ws_enc = CoordConvStem(3, 48)
        self.wr_enc = CoordConvStem(3, 48)
        self.start_fuse = nn.Sequential(
            nn.Linear(48 + 48 + 9 + 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, z_dim),
            SimNorm(z_dim),
        )
        self.lift_fuse = nn.Sequential(
            nn.Linear(48 + 9 + 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, z_dim),
            SimNorm(z_dim),
        )
        self.arr_fuse = nn.Sequential(
            nn.Linear(48 + 48 + 36 + 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, z_dim),
            SimNorm(z_dim),
        )

        # Explicit 2-step skill transitions conditioned only on public commands.
        self.f_grasp = nn.Sequential(make_mlp(z_dim + 1, hidden_dim, z_dim, dropout=0.05), SimNorm(z_dim))
        self.f_carry = nn.Sequential(make_mlp(z_dim + 3, hidden_dim, z_dim, dropout=0.05), SimNorm(z_dim))

        # Ordinary Pool A transport outcome predictors (no fixture / seating supervision).
        self.lift_head = nn.Linear(z_dim, 1)
        self.arr_head = nn.Linear(z_dim, 1)
        self.tip_head = nn.Linear(z_dim, 3)
        self.gap_head = nn.Linear(z_dim, 1)

    def encode_start(
        self, ws_pickup: torch.Tensor, wr_start: torch.Tensor, q_start: torch.Tensor, tip_start: torch.Tensor
    ) -> torch.Tensor:
        fw = self.ws_enc(ws_pickup)
        fr = self.wr_enc(wr_start)
        return self.start_fuse(torch.cat([fw, fr, q_start, tip_start], dim=-1))

    def encode_lift(self, wr_lift: torch.Tensor, q_lift: torch.Tensor, tip_lift: torch.Tensor) -> torch.Tensor:
        fr = self.wr_enc(wr_lift)
        return self.lift_fuse(torch.cat([fr, q_lift, tip_lift], dim=-1))

    def encode_arrival(
        self, ws_arr: torch.Tensor, wr_arr: torch.Tensor, q_arr_hist: torch.Tensor, tip_arr: torch.Tensor
    ) -> torch.Tensor:
        fw = self.ws_enc(ws_arr)
        fr = self.wr_enc(wr_arr)
        q_flat = q_arr_hist.reshape(q_arr_hist.shape[0], -1)
        return self.arr_fuse(torch.cat([fw, fr, q_flat, tip_arr], dim=-1))

    def step_grasp(self, z_0: torch.Tensor, grasp_cmd: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z_lift = self.f_grasp(torch.cat([z_0, grasp_cmd], dim=-1))
        return z_lift, self.lift_head(z_lift)

    def step_carry(
        self, z_lift: torch.Tensor, carry_goal: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z_arr = self.f_carry(torch.cat([z_lift, carry_goal], dim=-1))
        return z_arr, self.arr_head(z_arr), self.tip_head(z_arr), self.gap_head(z_arr)

    def rollout(self, z_0: torch.Tensor, grasp_cmd: torch.Tensor, carry_goal: torch.Tensor) -> Dict[str, torch.Tensor]:
        z_lift, logit_lift = self.step_grasp(z_0, grasp_cmd)
        z_arr, logit_arr, tip_arr, gap_arr = self.step_carry(z_lift, carry_goal)
        return {
            "z_lift": z_lift,
            "z_arr": z_arr,
            "logit_lift": logit_lift,
            "logit_arr": logit_arr,
            "tip_arr": tip_arr,
            "gap_arr": gap_arr,
        }

    def freeze(self) -> "BaseWorldModel":
        self.requires_grad_(False)
        self.eval()
        return self


class GripReader(nn.Module):
    """Hand-focused arrival grip reader R(wrist_crop, finger_hist) -> compact bounded code c."""

    def __init__(self, c_dim: int = 4, hidden_dim: int = 64):
        super().__init__()
        self.c_dim = c_dim
        self.img_enc = CoordConvStem(3, 48)
        self.finger_enc = nn.Sequential(
            nn.Linear(12, 24),
            nn.LayerNorm(24),
            nn.SiLU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(48 + 24, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, c_dim),
            nn.LayerNorm(c_dim),
        )

    def forward(self, wr_hand_crop: torch.Tensor, finger_hist: torch.Tensor) -> torch.Tensor:
        if finger_hist.ndim == 2:
            # Single-frame finger reading (B, 3) -> tile across 4 history slots.
            finger_hist = finger_hist.unsqueeze(1).expand(-1, 4, -1)
        f_img = self.img_enc(wr_hand_crop)
        f_fin = self.finger_enc(finger_hist.reshape(finger_hist.shape[0], -1))
        return self.proj(torch.cat([f_img, f_fin], dim=-1))


class FixtureEncoder(nn.Module):
    """Pre-pickup requested-nest crop encoder V(nest_crop) -> v."""

    def __init__(self, v_dim: int = 32):
        super().__init__()
        self.v_dim = v_dim
        self.stem = CoordConvStem(3, v_dim)
        self.norm = nn.LayerNorm(v_dim)

    def forward(self, nest_crop: torch.Tensor) -> torch.Tensor:
        return self.norm(self.stem(nest_crop))


class SeatingScorer(nn.Module):
    """Downstream placement scorer Q(c, v[, z_arr]) -> seating logit with c-v compatibility."""

    def __init__(self, c_dim: int = 4, v_dim: int = 32, z_dim: int = 64, use_base_z: bool = False, hidden_dim: int = 96):
        super().__init__()
        self.use_base_z = use_base_z
        self.c_proj = nn.Linear(c_dim, v_dim)
        self.v_proj = nn.Linear(v_dim, v_dim)
        self.z_proj = nn.Sequential(nn.Dropout(0.3), nn.Linear(z_dim, 8), nn.LayerNorm(8), nn.SiLU()) if use_base_z else None
        in_dim = c_dim + v_dim + v_dim + (8 if use_base_z else 0)
        self.net = make_mlp(in_dim, hidden_dim, 1, dropout=0.1)

    def forward(
        self, c: torch.Tensor, v: torch.Tensor, z_arr: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        c_p = self.c_proj(c)
        v_p = self.v_proj(v)
        compat = c_p * v_p
        direct = compat.sum(dim=-1, keepdim=True) / (compat.shape[-1] ** 0.5)
        parts = [c, v, compat]
        if self.use_base_z:
            if z_arr is None or self.z_proj is None:
                raise ValueError("z_arr is required when use_base_z=True")
            parts.insert(0, self.z_proj(z_arr))
        return self.net(torch.cat(parts, dim=-1)) + direct


class NoGripSeatingScorer(nn.Module):
    """Trained no-grip ablation Q_nogrip(z_arr, v) -> seating logit (matched capacity)."""

    def __init__(self, v_dim: int = 32, z_dim: int = 64, hidden_dim: int = 96):
        super().__init__()
        self.net = make_mlp(z_dim + v_dim, hidden_dim, 1, dropout=0.15)

    def forward(self, z_arr: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z_arr, v], dim=-1))


class GripTransitionAdapter(nn.Module):
    """Explicit 2-step upstream grip forecaster G trained via frozen R on Pool A."""

    def __init__(self, c_dim: int = 4, z_dim: int = 64, h_dim: int = 48, hidden_dim: int = 96):
        super().__init__()
        self.c_dim = c_dim
        self.h_dim = h_dim
        self.pickup_enc = CoordConvStem(3, 48)
        self.wrist_enc = CoordConvStem(3, 32)
        self.init_net = nn.Sequential(
            nn.Linear(48 + 32 + 9, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, h_dim),
            nn.LayerNorm(h_dim),
            nn.SiLU(),
        )
        self.g_grasp = make_mlp(h_dim + z_dim + 1, hidden_dim, h_dim, dropout=0.1)
        self.lift_code_head = nn.Sequential(nn.Linear(h_dim, c_dim), nn.LayerNorm(c_dim))
        self.g_carry = nn.Sequential(make_mlp(h_dim + z_dim + 3, hidden_dim, c_dim, dropout=0.1), nn.LayerNorm(c_dim))
        # Residual carry predictor starting from an observed lift code c_lift = R(o_lift)
        # for point (2) of the 3-point rollout diagnostic.
        self.carry_from_obs_lift = make_mlp(c_dim + z_dim + 3, hidden_dim, c_dim, dropout=0.1)
        self.carry_obs_norm = nn.LayerNorm(c_dim)

    def init_grip(self, ws_pickup: torch.Tensor, wr_start: torch.Tensor, q_start: torch.Tensor) -> torch.Tensor:
        fp = self.pickup_enc(ws_pickup)
        fw = self.wrist_enc(wr_start)
        return self.init_net(torch.cat([fp, fw, q_start], dim=-1))

    def step_grasp(
        self, h_0: torch.Tensor, z_0: torch.Tensor, grasp_cmd: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h_lift = h_0 + self.g_grasp(torch.cat([h_0, z_0, grasp_cmd], dim=-1))
        c_lift = self.lift_code_head(h_lift)
        return h_lift, c_lift

    def step_carry(self, h_lift: torch.Tensor, z_lift: torch.Tensor, carry_goal: torch.Tensor) -> torch.Tensor:
        return self.g_carry(torch.cat([h_lift, z_lift, carry_goal], dim=-1))

    def carry_from_lift_code(
        self, c_lift_obs: torch.Tensor, z_lift: torch.Tensor, carry_goal: torch.Tensor
    ) -> torch.Tensor:
        delta = self.carry_from_obs_lift(torch.cat([c_lift_obs, z_lift, carry_goal], dim=-1))
        return self.carry_obs_norm(c_lift_obs + delta)

    def rollout(
        self,
        ws_pickup: torch.Tensor,
        wr_start: torch.Tensor,
        q_start: torch.Tensor,
        z_0: torch.Tensor,
        z_lift: torch.Tensor,
        grasp_cmd: torch.Tensor,
        carry_goal: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        h_0 = self.init_grip(ws_pickup, wr_start, q_start)
        h_lift, c_lift_hat = self.step_grasp(h_0, z_0, grasp_cmd)
        c_arr_hat = self.step_carry(h_lift, z_lift, carry_goal)
        return {"h_0": h_0, "h_lift": h_lift, "c_lift_hat": c_lift_hat, "c_arr_hat": c_arr_hat}
