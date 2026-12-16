"""Single-observation restricted GRASP forecast. Only the primary heads are present."""

from multiprocessing.connection import Connection
import json
import math
import sys
import cv2
import numpy as np
import torch

from training.revision_v2.contracts import check, digest, serial
from training.revision_v22.controller import unpack as observation, MAX_PACKET
from training.revision_v22.contracts import PANEL
from training.revision_v226.prediction import Predictor
from training.revision_v226_camera.predictor import guard, FORBIDDEN
from training.revision_v226_release.model import Encoder, design
from . import export
from .forecast import blocks
from .reader import unpack, widths, nbytes, VISION
from .sense import observation as sense, unpack_prefix, MODES

FIELDS = widths(VISION) + [(25, 2), (4, 4), (1,)]


def expectation(p, q):
    # The centered sum independently checks the vectorized correction in stable.py.
    check(
        len(p) == len(q) == 4 and all(math.isfinite(x) and 0 <= x <= 1 for x in (*p, *q)),
        "Unsupported probability",
    )
    denom = math.fsum(p)
    check(abs(denom - 1.0) < 1e-6, "Unnormalized arrival law")
    a = next(value for value, mass in zip(q, p, strict=True) if mass > 0)
    return a + math.fsum((v - a) * w for w, v in zip(p, q, strict=True)) / denom


class Restricted:
    def __init__(self, proof, params, station):
        self.normal, self.approach = export.restore(params, proof)
        fields = unpack(station, FIELDS)
        self.visual = Encoder(fields[:2], fields[2:4])
        self.weights, self.centres, survival = fields[4:]
        self.survival = float(survival[0])
        check(0 < self.survival <= 1, "Survival prior")

    def read(self, view):
        context = self.visual(view)
        z = design(self.centres, np.repeat(context, 4, axis=0), "bilinear") @ self.weights
        return np.exp(-np.logaddexp(0.0, -z))

    @torch.inference_mode()
    def forward(self, prefix, view):
        key, goals, dyn = prefix
        x = self.normal.apply(np.tile(key, (7, 1)), goals, dyn.transpose(2, 0, 1, 3))
        q = self.read(view)
        payoff = q.prod(1).tolist()
        predictions = []
        for s, (base, combined) in enumerate(self.approach):
            first = base(blocks(x[:, s, 0], "command"))
            refined = combined(blocks(x[:, s, MODES.index("combined")], "combined"))
            p = (first + refined)[:, :4].softmax(-1).tolist()
            values = [self.survival * expectation(w, payoff) for w in p]
            predictions.append(dict(p=p, values=values))
        return dict(response=q.tolist(), survival=self.survival, predictors=predictions)


def decide(models, net, o):
    early, station = sense(net, o)
    if not early:
        return dict(observation=o.key(), supported=False)
    prefix = unpack_prefix(early)
    view = tuple(
        v[None] for v in np.split(np.frombuffer(station, "<f4"), [int(np.prod(VISION[0]))])
    )
    details = [m.forward(prefix, view) for m in models]
    scores = [
        math.fsum(x["values"][a] for fold in details for x in fold["predictors"]) / 12
        for a in range(7)
    ]
    return dict(
        observation=o.key(),
        supported=True,
        goal_bytes=prefix[1].tobytes().hex(),
        scores=scores,
        prefix=digest(early),
        station=digest(station),
        details=details,
    )


def serve(fd):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    pipe = Connection(fd)
    net = Predictor()
    torch.einsum("ij,jk->ik", torch.ones(1, 1), torch.ones(1, 1))
    check(
        not any(
            name.startswith(FORBIDDEN) and name not in ("sim.workspace_mount", "sim.wrist_mount")
            for name in sys.modules
        ),
        "Unapproved task dependency",
    )
    sys.addaudithook(guard)
    pipe.send_bytes(net.identity.encode())
    models = []
    token = [net.identity]
    for _ in range(4):
        proof = pipe.recv_bytes(32768)
        w = pipe.recv_bytes(export.LENGTH)
        s = pipe.recv_bytes(nbytes(FIELDS))
        models.append(Restricted(json.loads(proof), w, s))
        token.append(digest(proof + w + s))
    pipe.send_bytes(digest(serial(token)).encode())
    while True:
        raw = pipe.recv_bytes(MAX_PACKET)
        if not raw:
            return
        check(len(raw) == MAX_PACKET, "Only native sensor packets")
        pipe.send_bytes(serial(decide(models, net, observation(raw, None))))


if __name__ == "__main__":
    serve(int(sys.argv[1]))
