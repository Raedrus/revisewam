"""Task-independent bounds shared by live and imagined commands."""
import numpy as np
import torch
from .contracts import array,check
from .sensors import Q_MIN,Q_MAX

ARM_LIMIT=.09
JAW_LIMIT=.040


def dispatch(q,row):
    array(q,(9,))
    array(row,(8,))
    arm=q[:7]+np.clip(row[:7],-ARM_LIMIT,ARM_LIMIT)
    arm=np.clip(arm,Q_MIN,Q_MAX)
    jaw=float(np.clip(row[7],0.,JAW_LIMIT))
    return np.r_[arm,jaw,jaw].astype(np.float32)


def imagine(q,row):
    check(q.shape[:-1]==row.shape[:-1] and q.shape[-1]==9 and row.shape[-1]==8,"Action shape")
    arm=(q[...,:7]+row[...,:7].clamp(-ARM_LIMIT,ARM_LIMIT)).clamp(q.new_tensor(Q_MIN),q.new_tensor(Q_MAX))
    jaw=row[...,7:8].clamp(0.,JAW_LIMIT)
    return torch.cat((arm,jaw,jaw),dim=-1)


def event(logits):
    # Tie priority abort, finish, continue. Tensor uses continue, finish, abort.
    array(logits,(3,))
    return 2-int(np.argmax(logits[::-1]))
