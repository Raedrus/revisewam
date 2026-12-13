"""Revision objectives v1. The direct_aux control sums both scalar losses."""

import torch
from torch.nn import functional as F

from training.world_model.train import _code_distill_loss


def structured_loss(out, c_arr, c_lift, c_arr_from_lift):
    """Original G regression on arrival, lift, and arrival from observed lift."""
    if c_arr.ndim != 2 or c_arr.shape[1] != 4 or any(
        x.shape != c_arr.shape for x in (out["c_arr_hat"], out["c_lift_hat"], c_lift, c_arr_from_lift)
    ):
        raise ValueError("All grip codes must have matching [B, 4] shapes")
    return (
        _code_distill_loss(out["c_arr_hat"], c_arr.detach())
        + 0.25 * _code_distill_loss(out["c_lift_hat"], c_lift.detach())
        + 0.50 * _code_distill_loss(c_arr_from_lift, c_arr.detach())
    )


def direct_loss(logit, soft_target):
    """Use the teacher probability directly. Only the student input is a logit."""
    if logit.ndim != 2 or logit.shape[1] != 1 or soft_target.shape != logit.shape:
        raise ValueError("Expected matching [B, 1] logits and teacher probabilities")
    target = soft_target.detach()
    if not torch.all((target >= 0) & (target <= 1)):
        raise ValueError("Teacher probabilities must be finite and in [0, 1]")
    return F.binary_cross_entropy_with_logits(logit, target)
