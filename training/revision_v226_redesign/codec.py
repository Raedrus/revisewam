"""Fixed-size exports. A deployment artifact contains coefficients, never demonstration rows."""

import numpy as np
import torch
from training.revision_v2.contracts import check
from training.revision_v226_release.model import Encoder
from . import learn, visual as vis

BASE = ((32, 22), (32,), (32, 32), (32,), (8, 32), (8,))
CORR = ((32, 23), *BASE[1:])
EYES = ((vis.DIM,), (vis.DIM, 4))
STATS = ((3, 27), (3, 27))
TRANSFORM = (4, 2, 4)
WEIGHTS = ((20, 4), (20, 4), (25, 4), (25, 4), (5, 4))


def size(shapes):
    return sum(int(np.prod(s)) for s in shapes)


SIZE = 8 * size((*EYES, *EYES, *STATS, *WEIGHTS * 4)) + 4 * (
    size([TRANSFORM]) + 12 * (size(BASE) + 7 * size(CORR))
)


def encode(bank):
    pieces = []
    norm = bank.projection
    for eye in (norm.global_eye, norm.paired_eye):
        pieces.extend(x.astype("<f8").tobytes() for x in (*eye.means, *eye.basis))
    pieces.extend(x.astype("<f8").tobytes() for x in (norm.mean, norm.scale))
    pieces.append(bank.transforms.astype("<f4").tobytes())
    for fold in bank.heads:
        for group in fold:
            for network in group:
                pieces.extend(
                    p.detach().numpy().astype("<f4").tobytes() for p in network.parameters()
                )
    for r in bank.regressions:
        pieces.extend(r[name].astype("<f8").tobytes() for name in vis.FEATURES)
    data = b"".join(pieces)
    check(len(data) == SIZE, "Unexpected state length")
    return data


def decode(data):
    check(type(data) is bytes and len(data) == SIZE, "Auxiliary payload or incomplete model")
    offset = 0

    def take(shape, dtype="<f8"):
        nonlocal offset
        v = np.frombuffer(data, dtype, int(np.prod(shape)), offset=offset).reshape(shape).copy()
        offset += v.nbytes
        check(np.isfinite(v).all(), "Nonfinite parameter")
        return v

    eyes = [Encoder((take(EYES[0]),), (take(EYES[1]),)) for _ in range(2)]
    norm = vis.Visual(*eyes, take(STATS[0]), take(STATS[1]))
    params = take(TRANSFORM, "<f4")
    check((params[:, 1] > 0).all() and (norm.scale >= 0).all(), "Invalid normalization")
    heads = []
    for _ in range(4):
        fold = []
        for seed in learn.SEEDS:
            members = []
            for j in range(8):
                model = learn.model(seed, j > 0).requires_grad_(False).eval()
                for p, shape in zip(model.parameters(), CORR if j else BASE, strict=True):
                    p.copy_(torch.from_numpy(take(shape, "<f4")))
                members.append(model)
            fold.append(tuple(members))
        heads.append(tuple(fold))
    weights = tuple(
        {key: take(shape) for key, shape in zip(vis.FEATURES, WEIGHTS, strict=True)}
        for _ in range(4)
    )
    check(offset == SIZE, "Unread weights")
    return learn.Bank(norm, params, tuple(heads), weights)
