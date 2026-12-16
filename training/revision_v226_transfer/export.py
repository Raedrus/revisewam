"""Reproduce a committed A learner inside the same stripped process, export only fitted maps."""

from multiprocessing.connection import Connection
import sys
import numpy as np
import torch
from training.revision_v2.contracts import check, digest, serial
from training.revision_v226_release.worker import guard
from training.revision_v226_release.model import Encoder, SEEDS
from .reader import HAND, nbytes, widths
from .forecast import Standard, mlp
from .pickup import warm, train, HAND_SIZE, ROW

STATS = ((12288,), (12288, 4), (3, 5, 22), (3, 5, 22), (4,), (4,))
LAYERS = ((32, 22), (32,), (32, 32), (32,), (8, 32), (8,))
LENGTH = nbytes(STATS) + 6 * sum(int(np.prod(s)) * 4 for s in LAYERS)


def export(fit, info):
    norm, models, mean, std = fit
    arrays = (*norm.eye.means, *norm.eye.basis, norm.mean, norm.slope, mean, std)
    check(tuple(x.shape for x in arrays) == STATS, "Unexpected A projection")
    check(digest(b"".join(v.tobytes() for v in arrays)) == info["standard"], "Normalization drift")
    parts = [x.astype("<f8").tobytes() for x in arrays]
    for base, variants in models:
        for net in (base, variants["combined"]):
            parts.extend(w.numpy().tobytes() for w in net.parameters())
    result = b"".join(parts)
    check(len(result) == LENGTH, "Unexpected A payload")
    return result


def restore(data, proof):
    check(len(data) == LENGTH, "No lookup bank or surplus parameters")
    pos = 0

    def array(shape, dtype):
        nonlocal pos
        count = int(np.prod(shape))
        x = np.frombuffer(data, dtype, count, offset=pos).copy().reshape(shape)
        pos += x.nbytes
        check(np.isfinite(x).all(), "Nonfinite weight")
        return x

    mu, eye, mean, scale, center, std = [array(s, "<f8") for s in STATS]
    check(
        digest(
            b"".join(
                v.tobytes() for v in (mu, eye, mean, scale, center.astype("<f4"), std.astype("<f4"))
            )
        )
        == proof["standard"],
        "Invalid scale",
    )
    standard = Standard(Encoder((mu,), (eye,)), mean, scale)
    networks = []
    with torch.random.fork_rng(devices=[]):
        for member, seed in enumerate(SEEDS):
            pair = []
            for arm in ("command", "combined"):
                net = mlp(seed, arm == "combined").eval().requires_grad_(False)
                for w, s in zip(net.parameters(), LAYERS, strict=True):
                    w.copy_(torch.from_numpy(array(s, "<f4")))
                check(
                    digest(b"".join(w.numpy().tobytes() for w in net.parameters()))
                    == proof["seeds"][member]["trace"][arm]["state"],
                    "Incorrect endpoint",
                )
                pair.append(net)
            networks.append(tuple(pair))
    check(pos == len(data), "Surplus training evidence")
    return standard, tuple(networks)


def serve(fd):
    channel = Connection(fd)
    warm()
    sys.addaudithook(lambda event, args: None if channel.closed else guard(event, args))
    try:
        channel.send_bytes(b"READY")
        sizes = (
            nbytes(widths(HAND)),
            42 * 4 * HAND_SIZE,
            42,
            28 * 4 * HAND_SIZE,
            28,
            28 * 4 * ROW,
            28,
        )
        report, fit = train([channel.recv_bytes(n) for n in sizes])
        data = export(fit, report)
        restore(data, report)
        channel.send_bytes(serial(report))
        channel.send_bytes(data)
    finally:
        channel.close()


if __name__ == "__main__":
    serve(int(sys.argv[1]))
