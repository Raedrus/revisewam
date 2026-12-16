"""Separate fit and prediction lifetimes, CPU only. Signed host controls the fixed packet order."""

from multiprocessing.connection import Connection
import sys
import numpy as np
import torch
from training.revision_v2.contracts import check, digest, serial
from training.revision_v226_transfer.pickup import warm
from training.revision_v226_release.worker import guard
from . import codec, learn, visual as vis

DENY = (
    "isaaclab",
    "training.fixture_seat_evaluation",
    "training.revision_v226_support.",
    "training.revision_v226_redesign.registration",
    "training.revision_v226_redesign.capture",
    "training.revision_v226_redesign.protocol",
    "training.revision_v226_redesign.lineage",
    "training.revision_v225.practice",
    "training.revision_v226_camera.protocol",
    "training.revision_v22.registry",
    "training.revision_v2.evaluate",
    "training.revision_v2.demonstrator",
    "training.rack_skills",
)
OUT_SIZE = 8 * 7 * int(np.prod(vis.HISTORY) + np.prod(vis.DISCRETE))


def train(link):
    n = int.from_bytes(link.recv_bytes(2), "little")
    check(42 <= n <= 56 and n % 2 == 0, "Unexpected training budget")
    chunks = [
        link.recv_bytes(length) for length in (4 * n * vis.WIDTH, 8 * n * 4 * 4, n, 8 * 4 * 5 * 4)
    ]
    x = np.frombuffer(chunks[0], "<f4").reshape(n, vis.WIDTH)
    codes = np.frombuffer(chunks[1], "<f8").reshape(n, 4, 4)
    owners = np.frombuffer(chunks[2], np.uint8)
    dictionary = np.frombuffer(chunks[3], "<f8").reshape(4, 5, 4)
    bank, trace = learn.fit(x, codes, owners, dictionary)
    raw = codec.encode(bank)
    restored = codec.decode(raw)
    check(raw == codec.encode(restored), "Export drift")
    for p, q in zip(learn.predict(bank, x), learn.predict(restored, x), strict=True):
        check(np.array_equal(p, q), "Changed fitted outputs")
    link.send_bytes(
        serial(dict(inputs=list(map(digest, chunks)), size=n, sha=digest(raw), trace=trace))
    )
    link.send_bytes(raw)


def evaluate(link):
    raw = link.recv_bytes(codec.SIZE)
    bank = codec.decode(raw)
    link.send_bytes(bytes.fromhex(digest(raw)))
    while True:
        raw = link.recv_bytes(7 * 4 * vis.WIDTH)
        if not raw:
            return
        x = np.frombuffer(raw, "<f4").reshape(7, vis.WIDTH)
        key, z, goals, _ = vis.unpack(x)
        check(
            np.all(key == key[:1])
            and np.all(z == z[:1])
            and len(np.unique(goals[:, -2:], axis=0)) == 7,
            "Mixed observations or missing arguments",
        )
        codes, law = learn.predict(bank, x)
        packet = codes.tobytes() + law.tobytes()
        check(len(packet) == OUT_SIZE, "Changed output width")
        link.send_bytes(bytes.fromhex(digest(raw)) + packet)


def serve(fd, mode):
    link = Connection(fd)
    check(mode in ("fit", "predict"), "Unregistered call")
    warm()
    torch.set_num_threads(1)
    np.linalg.eigh(np.eye(3))
    np.linalg.solve(np.eye(2), np.eye(2))
    check(not any(s.startswith(DENY) for s in sys.modules), "Forbidden module")
    sys.addaudithook(lambda kind, args: None if link.closed else guard(kind, args))
    try:
        link.send_bytes(b"READY")
        (train if mode == "fit" else evaluate)(link)
    finally:
        link.close()


if __name__ == "__main__":
    serve(int(sys.argv[1]), sys.argv[2])
