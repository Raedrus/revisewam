"""Action-blind, frozen placement head. Only learned grip coordinates and station features."""

from multiprocessing.connection import Connection
import sys

import numpy as np
import torch
from training.revision_v2.contracts import check, digest
from training.revision_v226_release.model import ARMS, design
from training.revision_v226_release.worker import FORBIDDEN, guard, batch
from .reader import HAND, VISION, widths, nbytes, restore

COUNT = 42
VISION_SIZE = sum(int(np.prod(s)) for s in VISION)
POINT_SHAPE = (3, 7, 42, 7, 4)
CELL_Q = (6, 3, 42, 4, 2)
POINT_Q = (6, 3, 7, 42, 7, 2)
GRID_Q = (6, 3, 56, 56, 2)


def station_input(raw):
    check(len(raw) == 4 * VISION_SIZE * COUNT, "Only the station sensor arrays may enter")
    v = np.frombuffer(raw, "<f4").reshape(COUNT, VISION_SIZE)
    check(np.isfinite(v).all(), "Non-finite station")
    return tuple(
        x.reshape(COUNT, *s)
        for x, s in zip(np.split(v, [int(np.prod(VISION[0]))], axis=1), VISION, strict=True)
    )


@torch.inference_mode()
def readout(s, h, v, member):
    check(
        h.shape == v.shape == (len(h), 4) and np.isfinite(h).all() and np.isfinite(v).all(),
        "Restricted inputs",
    )
    scores = []
    for name in ARMS[:-1]:
        z = design(h, v, name) @ s.weights[name]
        scores.append(np.exp(-np.logaddexp(0, -z)))
    scores.append(s.members[member](torch.from_numpy(h), torch.from_numpy(v)).sigmoid().numpy())
    return np.stack(scores)


def before(s, images, centres, points):
    check(centres.shape == (4, 4) and points.shape == POINT_SHAPE, "Wrong grip law")
    station = s.station(images)
    h = np.tile(centres, (COUNT, 1))
    v = np.repeat(station, 4, axis=0)
    context = np.broadcast_to(station[None, :, None, :], points.shape[1:]).reshape(-1, 4)
    cell = np.stack([readout(s, h, v, i) for i in range(3)], axis=1).reshape(CELL_Q)
    continuous = np.stack(
        [readout(s, points[i].reshape(-1, 4), context, i) for i in range(3)], axis=1
    ).reshape(POINT_Q)
    return cell, continuous


def after(s, packets):
    h = s.hand(packets[:3])
    q = s.grid(packets)
    grid = np.stack(
        [np.repeat(q[k], 3, axis=0) if len(q[k]) == 1 else np.array(q[k]) for k in ARMS]
    )
    check(grid.shape == GRID_Q and h.shape == (56, 4), "Unexpected post grid")
    return h, grid


def serve(fd):
    torch.set_num_threads(1)
    pipe = Connection(fd)
    check(not any(s.startswith(FORBIDDEN) for s in sys.modules), "External task module")
    sys.addaudithook(guard)
    pipe.send_bytes(b"READY")
    mode = pipe.recv_bytes(1)
    key = pipe.recv_bytes(64).decode()
    h = pipe.recv_bytes(nbytes(widths(HAND)))
    other = pipe.recv_bytes(12000000)
    model = restore(h, other, key)
    if mode == b"B":
        raw = pipe.recv_bytes(4 * COUNT * VISION_SIZE)
        a = pipe.recv_bytes(128)
        b = pipe.recv_bytes(int(np.prod(POINT_SHAPE)) * 8)
        out = before(
            model,
            station_input(raw),
            np.frombuffer(a, "<f8").reshape(4, 4).copy(),
            np.frombuffer(b, "<f8").reshape(POINT_SHAPE).copy(),
        )
        token = digest(raw + a + b)
    else:
        check(mode == b"A", "Invalid response stage")
        packets, y, token = batch(pipe, 56, False)
        check(y.size == 0, "Future information")
        out = after(model, packets)
    check(key == model.fingerprint(), "Parameter change")
    pipe.send_bytes(token.encode())
    for t in out:
        pipe.send_bytes(t.astype("<f8").tobytes())


if __name__ == "__main__":
    serve(int(sys.argv[1]))
