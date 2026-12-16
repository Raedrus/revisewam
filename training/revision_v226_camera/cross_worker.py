"""Frozen, blind all-pairs forward pass. Inputs have a fixed shape, with no labels or IDs."""

import sys
from multiprocessing.connection import Connection

import cv2
import numpy as np
import torch
from training.revision_v22.contracts import check, digest, serial
from training.revision_v225 import port, models
from training.revision_v226.reset import PARENT
from training.revision_v2.features import dino
from training.revision_v225.sensors import fixture
from .predictor import guard, FORBIDDEN

SHAPES = ((3, 128, 128), (4, 5), (16, 384), (3, 128, 192), (16, 24, 384))
KINDS = ("both", "fixture", "hand")
N = 56
M = 72
LENGTH = sum(int(np.prod(s)) for s in SHAPES) * 4
PHOTO = 960 * 1280 * 3


def encode(x):
    check(
        set(x) == {"admitted", "hand", "fixture", "target", "effect"} and x["admitted"] is True,
        "Invalid B packet",
    )
    data = (*x["hand"], *x["fixture"])
    check(
        all(
            v.shape == s and v.dtype == torch.float32 and not v.requires_grad
            for v, s in zip(data, SHAPES, strict=True)
        ),
        "Wrong B inputs",
    )
    return b"".join(v.contiguous().numpy().tobytes() for v in data)


def decode(msg):
    check(len(msg) == LENGTH, "Out-of-contract B packet")
    vec = torch.from_numpy(np.frombuffer(msg, dtype="<f4").copy())
    check(torch.isfinite(vec).all(), "Non-finite measured sensor")
    return tuple(
        v.reshape(shape)
        for v, shape in zip(vec.split([int(np.prod(s)) for s in SHAPES]), SHAPES, strict=True)
    )


def frozen():
    key, paths = port.production()
    check(key == PARENT, "Wrong release weights")
    members = []
    for path in paths["weights"]:
        old = torch.load(path, weights_only=True, map_location="cpu")
        heads = [models.frozen(models.Response, old["response"][kind], kind) for kind in KINDS]
        members.append((heads, old["forecast"]["centres"]))
    return members


def matrix(head, centres, hand, station):
    c = head.read(hand)
    x, g = head.fixture(*station)
    n = len(x)
    query = torch.cat((c, centres), dim=0)
    k = len(query)
    # Axis zero is hand. Axis one is independent station exposure.
    e = tuple(v.repeat(k, *[1] * (v.ndim - 1)) for v in (x, g))
    raw = head.query(query.repeat_interleave(n, dim=0), e)[0].reshape(k, n, 2)
    check(torch.isfinite(raw).all(), "Unusable release forecast")
    original = head(hand, tuple(t[: len(c)] for t in station))[0]
    diagonal = raw[torch.arange(len(c)), torch.arange(len(c))]
    check(torch.allclose(original, diagonal, rtol=0, atol=1e-4), "Factual diagonal not reproduced")
    return raw.sigmoid().contiguous().numpy()


@torch.inference_mode()
def serve(fd):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    link = Connection(fd)
    members = frozen()
    vision = dino()
    torch.einsum("ij,jk->ik", torch.ones(1, 1), torch.ones(1, 1))
    check(
        not any(
            name.startswith(FORBIDDEN) and name not in ("sim.workspace_mount", "sim.wrist_mount")
            for name in sys.modules
        ),
        "Host module",
    )
    sys.addaudithook(guard)
    link.send_bytes(PARENT.encode())
    rows = [decode(link.recv_bytes(LENGTH)) for _ in range(N)]
    source = tuple(torch.stack(v) for v in zip(*rows, strict=True))
    frames = []
    for _ in range(M):
        image = np.frombuffer(link.recv_bytes(PHOTO), np.uint8).reshape(960, 1280, 3)
        frames.append(fixture(vision, image))
    station = tuple(
        torch.cat((old, torch.stack(v)), 0)
        for old, v in zip(source[3:], zip(*frames, strict=True), strict=True)
    )
    for heads, centres in members:
        for head in heads:
            q = matrix(head, centres, source[:3], station)
            check(q.shape == (N + 4, N + M, 2), "Wrong denominator")
            link.send_bytes(q.tobytes())


if __name__ == "__main__":
    serve(int(sys.argv[1]))
