"""Replay the exact frozen B folds, with separate fixed-size hand and station exports."""

import sys
from multiprocessing.connection import Connection
import numpy as np
import torch

from training.revision_v2.contracts import check, serial, digest
from training.revision_v226_release.model import Suite, Interaction, ARMS, Encoder, SHAPES
from training.revision_v226_release.worker import batch, TRAIN, HELD, guard, FORBIDDEN

HAND = SHAPES[:3]
VISION = SHAPES[3:]


def widths(shapes):
    sizes = [int(np.prod(s)) for s in shapes]
    return [(d,) for d in sizes] + [(d, 4) for d in sizes]


def nbytes(shapes):
    return 8 * sum(int(np.prod(s)) for s in shapes)


def encode(arrays):
    return b"".join(np.asarray(x, dtype="<f8").tobytes() for x in arrays)


def unpack(raw, shapes):
    check(type(raw) is bytes and len(raw) == nbytes(shapes), "Out-of-domain transmission")
    x = np.frombuffer(raw, "<f8")
    check(np.isfinite(x).all(), "Nonfinite model state")
    splits = np.cumsum([np.prod(s) for s in shapes])[:-1]
    return tuple(v.reshape(s) for v, s in zip(np.split(x, splits), shapes, strict=True))


def decode_hand(raw):
    values = unpack(raw, widths(HAND))
    return Encoder(values[:3], values[3:])


def export(s):
    hand = encode((*s.hand.means, *s.hand.basis))
    response = encode(
        (
            *s.station.means,
            *s.station.basis,
            *s.weights.values(),
            *(w.detach().numpy() for h in s.members for w in h.parameters()),
        )
    )
    check(
        len(hand) == nbytes(widths(HAND)) and digest(hand + response) == s.fingerprint(),
        "Incorrect split",
    )
    return hand, response


def restore(h, other, expected):
    check(digest(h + other) == expected, "Unbound reader")
    s = Suite.__new__(Suite)
    s.hand = decode_hand(h)
    with torch.random.fork_rng(devices=[]):
        s.members = tuple(Interaction().double().eval().requires_grad_(False) for _ in range(3))
    params = [w for m in s.members for w in m.parameters()]
    shapes = widths(VISION) + [(l, 2) for l in (1, 5, 5, 9, 25)] + [tuple(w.shape) for w in params]
    arrays = unpack(other, shapes)
    s.station = Encoder(arrays[:2], arrays[2:4])
    s.weights = dict(zip(ARMS[:-1], arrays[4:9], strict=True))
    for w, a in zip(params, arrays[9:], strict=True):
        w.copy_(torch.from_numpy(a.copy()))
    check(s.fingerprint() == expected, "Restoration drift")
    return s


def serve(fd):
    link = Connection(fd)
    torch.set_num_threads(1)
    torch.manual_seed(0)
    check(not any(name.startswith(FORBIDDEN) for name in sys.modules), "External task source")
    sys.addaudithook(guard)
    link.send_bytes(b"READY")
    fit, y, token = batch(link, TRAIN, True)
    s = Suite(fit, y)
    del fit, y
    h, v = export(s)
    link.send_bytes(serial(dict(fit=token, state=s.fingerprint(), loss=s.losses)))
    inputs, no_labels, token = batch(link, HELD, False)
    check(no_labels.size == 0, "Held label")
    reference = s.grid(inputs)
    check(
        restore(h, v, s.fingerprint()).grid(inputs) == reference, "Changed reconstructed response"
    )
    link.send_bytes(serial(dict(inputs=token, grid=reference, state=s.fingerprint())))
    link.send_bytes(h)
    link.send_bytes(v)


if __name__ == "__main__":
    serve(int(sys.argv[1]))
