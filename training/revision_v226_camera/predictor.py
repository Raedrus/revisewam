"""Only a typed fixed-size sensor sequence enters this worker. No motor or training interface."""

from copy import deepcopy
from multiprocessing.connection import Connection
import sys

import cv2
import numpy as np
import torch

from training.revision_v22.contracts import PANEL, check, digest, serial
from training.revision_v22.controller import MAX_PACKET, unpack
from training.revision_v225.sensors import fixture
from training.revision_v226 import boundary
from training.revision_v226.prediction import Predictor
from training.revision_v226.reset import PARENT, load_frozen, release_scores
from training.revision_v226.planner import Prospect
from training.revision_v226_integration.fixture import convert
from training.revision_v226_integration.pooling import migrate

ARMS = ("legacy", "i01_content", "i01_fresh", "i01_locked", "i02_fresh", "i02_locked")


def variants(old):
    one, two = deepcopy(old), deepcopy(old)
    one.core = convert(old.core)
    two.core = migrate(old.core)
    return one, two


def query(head, codes, v):
    return head.query(codes, tuple(x.expand(len(codes), *x.shape[1:]) for x in v))[0]


def responses(head, variants, codes, image, cache):
    one, two = variants
    x, t = image
    inputs = (x - head.background) * 4.0, t - head.reference
    base = head.fixture(x, t)
    a = one.core.fixture.observe(*inputs)
    b, gain = two.core.fixture.observe(*inputs)
    first = (a, b) if cache is None else cache
    check(
        torch.equal(gain, torch.ones_like(gain))
        and torch.equal(b.content, base[0])
        and torch.equal(b.pooled, base[1]),
        "Non-neutral pooling",
    )
    v = {
        "legacy": query(head, codes, base),
        "i01_content": query(one, codes, a.read(mode="content")),
        "i01_fresh": query(one, codes, a.read(mode="refreshed")),
        "i01_locked": query(one, codes, a.read(first[0])),
        "i02_fresh": query(two, codes, b.read(mode="refreshed")),
        "i02_locked": query(two, codes, b.read(first[1])),
    }
    check(
        all(k.shape == (len(codes), 2) and torch.isfinite(k).all() for k in v.values()),
        "Response shape",
    )
    return v, first


def scores(p, s, q):
    tensor = release_scores(p, s, q)
    factors = tuple(map(tuple, q.tolist()))
    out = [
        float(t) * Prospect(tuple(row), factors).value(2)
        for row, t in zip(p.tolist(), s, strict=True)
    ]
    check(np.allclose(out, tensor.tolist(), rtol=0, atol=1e-6), "Integrated backup mismatch")
    return out


def member(g, h, alternatives, i, effects, views, cache):
    p = g(effects.prefix(i))
    s = g.survival
    logits, first = responses(h, alternatives, g.centres, views, cache)
    ow = {a: v.sigmoid() for a, v in logits.items()}
    return (
        dict(
            p=p.tolist(),
            s=s.tolist(),
            q={a: q.tolist() for a, q in ow.items()},
            values={a: scores(p, s, q) for a, q in ow.items()},
            migration_max=float((logits["legacy"] - logits["i02_fresh"]).abs().max()),
        ),
        first,
    )


class Screen:
    def __init__(self):
        self.engine = Predictor()
        self.models = load_frozen()
        self.alternatives = [variants(head) for _, head in self.models]
        self.identity = digest(
            serial([PARENT, self.engine.identity, ARMS, [[a.x, a.z] for a in PANEL]])
        )
        self.reset()

    def reset(self):
        self.cache = [None] * 3
        self.body = None
        self.n = 0
        self.first = None
        self.failed = False

    @torch.inference_mode()
    def observe(self, o):
        check(o.tick == o.exposure == 0 and self.n < 3, "Only stationary exposures")
        key = o.key()
        body = digest(o.history.tobytes() + o.previous.tobytes())
        if self.n == 0:
            self.body = body
        check(self.body == body, "Unacknowledged robot motion")
        self.n += 1
        try:
            pickup = boundary.localize(o)
        except ValueError:
            self.failed = True
        if self.failed:
            return dict(observation=key, reason="unsupported", members=[])
        if self.n == 1:
            self.first = key
        eff = self.engine.predict(pickup, PANEL)
        check(eff.indices == tuple(range(7)), "Changed candidate support")
        image = tuple(x[None] for x in fixture(self.engine.net, o.workspace))
        members = []
        for i, (g, h) in enumerate(self.models):
            row, self.cache[i] = member(g, h, self.alternatives[i], i, eff, image, self.cache[i])
            members.append(row)
        return dict(
            observation=key,
            first=self.first,
            reason=None,
            goals=eff.goals.tolist(),
            members=members,
        )


FORBIDDEN = (
    "isaaclab",
    "sim.",
    "training.fixture_seat_evaluation",
    "training.rack_skills",
    "training.revision_v2.evaluate",
    "training.revision_v2.visual_judge",
    "training.revision_v2.demonstrator",
    "training.revision_v225.practice",
    "training.revision_v225.live",
    "training.revision_v22.release_ledger",
    "training.revision_v226_camera.sources",
    "training.revision_v226_camera.protocol",
    "training.revision_v226_camera.capture",
)


def guard(event, args):
    if event in (
        "open",
        "os.listdir",
        "os.scandir",
        "os.system",
        "subprocess.Popen",
        "socket.connect",
        "socket.__new__",
        "os.exec",
        "os.posix_spawn",
        "os.fork",
        "ctypes.dlopen",
    ):
        raise PermissionError("No inference-time external access")
    if event == "import" and args[0].startswith(FORBIDDEN):
        raise PermissionError("Host-only module")


def serve(fd):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    pipe = Connection(fd)
    screen = Screen()
    torch.einsum("ij,jk->ik", torch.ones(1, 1), torch.ones(1, 1))
    check(
        not any(
            name.startswith(FORBIDDEN) and name not in ("sim.workspace_mount", "sim.wrist_mount")
            for name in sys.modules
        ),
        "Unexpected host dependency",
    )
    sys.addaudithook(guard)
    pipe.send_bytes(screen.identity.encode())
    while True:
        msg = pipe.recv_bytes(MAX_PACKET)
        if not msg:
            return
        if msg == b"R":
            check(screen.n in (0, 3), "Partial sensor group")
            screen.reset()
            pipe.send_bytes(b"OK")
        else:
            check(len(msg) == MAX_PACKET, "Unexpected fields")
            pipe.send_bytes(serial(screen.observe(unpack(msg, None))))


if __name__ == "__main__":
    serve(int(sys.argv[1]))
