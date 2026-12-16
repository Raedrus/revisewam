"""No action tag, role, trajectory or file handle enters the reset forecast."""

from multiprocessing.connection import Connection
import sys
import cv2
import numpy as np
import torch
from training.revision_v22.contracts import check, PANEL
from training.revision_v22.controller import MAX_PACKET, unpack
from training.revision_v225.sensors import fixture
from training.revision_v226 import boundary
from training.revision_v226.prediction import Predictor
from training.revision_v226_camera.predictor import FORBIDDEN, guard

MODES = ("fast", "slow", "direct", "blind", "combined")
N = 12288 + 7 * 6 + 3 * len(MODES) * 7 * 12
STATION = 3 * 128 * 192 + 16 * 24 * 384


def unpack_prefix(data):
    check(len(data) == N * 4, "Incomplete or extended reset descriptor")
    x = np.frombuffer(data, dtype="<f4")
    check(np.isfinite(x).all(), "Invalid prefix")
    return x[:12288], x[12288:12330].reshape(7, 6), x[12330:].reshape(3, len(MODES), 7, 12)


@torch.inference_mode()
def observation(net, o):
    check(o.tick == o.exposure == 0, "Start-only observations required")
    v = fixture(net.net, o.workspace)
    station = b"".join(x.contiguous().numpy().tobytes() for x in v)
    check(len(station) == 4 * STATION, "Unregistered station projection")
    try:
        local = boundary.localize(o)
    except ValueError:
        return b"", station
    batch = net.predict(local, PANEL)
    check(
        batch.indices == tuple(range(7))
        and batch.goals.numpy().tobytes() == b"".join(local.goal(a) for a in PANEL),
        "Argument substitution",
    )
    # No global recurrent summary common to the ablated effect paths.
    pred = np.asarray([[r["arms"][k] for k in MODES] for r in batch.predictions], dtype="<f4")
    prefix = (
        batch.key.contiguous().numpy().tobytes() + batch.goals.numpy().tobytes() + pred.tobytes()
    )
    unpack_prefix(prefix)
    return prefix, station


def serve(fd):
    link = Connection(fd)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    net = Predictor()
    torch.einsum("ij,jk->ik", torch.ones(1, 1), torch.ones(1, 1))
    check(
        not any(
            s.startswith(FORBIDDEN) and s not in ("sim.workspace_mount", "sim.wrist_mount")
            for s in sys.modules
        ),
        "Unlawful model dependency",
    )
    sys.addaudithook(guard)
    link.send_bytes(net.identity.encode())
    while True:
        wire = link.recv_bytes(MAX_PACKET)
        if not wire:
            return
        check(len(wire) == MAX_PACKET, "Unexpected input field")
        o = unpack(wire, None)
        a, b = observation(net, o)
        link.send_bytes(bytes.fromhex(o.key()) + a)
        link.send_bytes(b)


if __name__ == "__main__":
    serve(int(sys.argv[1]))
