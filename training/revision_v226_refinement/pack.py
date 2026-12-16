"""Replay only the sealed A inputs to materialize the primary predictor weights."""

import sys
from multiprocessing.connection import Connection
import numpy as np
import torch
from training.revision_v2.contracts import check, digest, serial
from training.revision_v226_release.worker import guard
from training.revision_v226_transfer.pickup import warm, ROW, HAND_SIZE
from training.revision_v226_transfer.reader import HAND, widths, nbytes
from training.revision_v226_transfer.export import LAYERS
from . import conditional, support

SIZE = 6 * 4 * sum(int(np.prod(s)) for s in LAYERS)


def extract(params):
    _, _, members = params
    return b"".join(
        w.numpy().tobytes()
        for m in members
        for key in ("prior", "scene")
        for w in m[key].parameters()
    )


def restore(raw, hashes):
    check(len(raw) == SIZE and len(hashes) == 3, "Extra data or missing models")
    pos = 0
    members = []
    with torch.random.fork_rng(devices=[]):
        for i, seed in enumerate(conditional.SEEDS):
            nets = []
            for j in range(2):
                net = conditional.network(seed).eval().requires_grad_(False)
                first = pos
                for w, shape in zip(net.parameters(), LAYERS, strict=True):
                    count = int(np.prod(shape))
                    x = np.frombuffer(raw, "<f4", count, offset=pos).copy().reshape(shape)
                    check(np.isfinite(x).all(), "Invalid parameters")
                    w.copy_(torch.from_numpy(x))
                    pos += 4 * count
                check(digest(raw[first:pos]) == hashes[i][j], "Detached learner")
                nets.append(net)
            members.append(tuple(nets))
    check(pos == len(raw), "Unexpected model input")
    return members


def serve(fd):
    link = Connection(fd)
    warm()
    sys.addaudithook(lambda event, args: None if link.closed else guard(event, args))
    try:
        link.send_bytes(b"READY")
        data = [
            link.recv_bytes(n)
            for n in (
                nbytes(widths(HAND)),
                42 * 4 * HAND_SIZE,
                42,
                28 * 4 * HAND_SIZE,
                28,
                28 * 4 * ROW,
                28,
            )
        ]
        info = support.decode(data)
        params, trace = conditional.learn(data[-2], info, data[4])
        n = params[0]
        normal = digest(
            b"".join(x.tobytes() for x in (*n.eye.means, *n.eye.basis, n.mean, n.slope))
        )
        link.send_bytes(
            serial(
                dict(inputs=list(map(digest, data)), dictionary=info, trace=trace, normal=normal)
            )
        )
        link.send_bytes(extract(params))
    finally:
        link.close()


if __name__ == "__main__":
    serve(int(sys.argv[1]))
