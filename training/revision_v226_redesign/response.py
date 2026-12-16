"""Isolated frozen release map. Only a station projection and hypothetical hold codes enter."""

from multiprocessing.connection import Connection
import sys
import numpy as np
from training.revision_v2.contracts import check, digest
from training.revision_v226_transfer.reader import VISION, widths, unpack, nbytes
from training.revision_v226_release.model import Encoder, design
from training.revision_v226_release.worker import guard, FORBIDDEN

FIELDS = widths(VISION) + [(25, 2)]
FRAME = sum(int(np.prod(s)) for s in VISION) * 4


def score(parameters, station, h):
    check(
        h.shape == (2, 7, 4, 3, 18, 4) and len(parameters) == 4 and np.isfinite(h).all(),
        "Only hypothetical grip codes allowed",
    )
    v = np.frombuffer(station, "<f4").reshape(1, -1)
    check(len(station) == FRAME and np.isfinite(v).all(), "Invalid station data")
    v = np.split(v, [int(np.prod(VISION[0]))], axis=1)
    answer = []
    for k, (project, w) in enumerate(parameters):
        context = project(v)
        hand = h[:, :, k].reshape(-1, 4)
        z = design(hand, np.repeat(context, len(hand), axis=0), "bilinear") @ w
        conditional = np.exp(-np.logaddexp(0.0, -z)).prod(-1).reshape(2, 7, 3, 18)
        answer.append(conditional)
    value = np.mean(answer, axis=(0, 3))
    check(
        value.shape == (2, 7, 18) and ((value >= 0) & (value <= 1)).all(),
        "Unbounded release readout",
    )
    return value


def serve(fd):
    pipe = Connection(fd)
    check(not any(k.startswith(FORBIDDEN) for k in sys.modules), "Unexpected observer")
    sys.addaudithook(lambda event, args: None if pipe.closed else guard(event, args))
    try:
        pipe.send_bytes(b"READY")
        params = []
        for k in range(4):
            raw = pipe.recv_bytes(nbytes(FIELDS))
            values = unpack(raw, FIELDS)
            params.append((Encoder(values[:2], values[2:4]), values[4]))
            pipe.send_bytes(bytes.fromhex(digest(raw)))
        while True:
            frame = pipe.recv_bytes(FRAME)
            if not frame:
                return
            packet = pipe.recv_bytes(2 * 7 * 4 * 3 * 18 * 4 * 8)
            code = np.frombuffer(packet, "<f8").reshape(2, 7, 4, 3, 18, 4)
            result = score(params, frame, code)
            pipe.send_bytes(bytes.fromhex(digest(frame + packet)) + result.tobytes())
    finally:
        pipe.close()


if __name__ == "__main__":
    serve(int(sys.argv[1]))
