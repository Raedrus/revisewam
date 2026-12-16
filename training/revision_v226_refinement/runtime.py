"""The I-06 sensor port with an old-coordinate conditional grip distribution at reset."""

from multiprocessing.connection import Connection
import sys, json, math
import cv2
import torch
import numpy as np
from training.revision_v2.contracts import check, digest, serial
from training.revision_v226_release.model import design
from training.revision_v226_transfer import runtime as base
from . import pack, conditional


class Refined(base.Restricted):
    def __init__(self, proof, w, station, config, raw):
        super().__init__(proof, w, station)
        meta = json.loads(config)
        check(set(meta) == {"valid", "codes", "hashes"}, "Unknown fields")
        self.support = torch.tensor(meta["valid"])
        self.reps = np.asarray(meta["codes"], dtype=float)
        check(
            self.support.dtype == torch.bool
            and self.support.shape == (4, 2)
            and self.support[:, 0].all()
            and self.reps.shape == (4, 2, 4)
            and np.isfinite(self.reps).all(),
            "Wrong support",
        )
        self.revision = pack.restore(raw, meta["hashes"])

    @torch.inference_mode()
    def forward(self, prefix, view):
        key, goals, dynamics = prefix
        features = self.normal.apply(np.tile(key, (7, 1)), goals, dynamics.transpose(2, 0, 1, 3))
        v = self.visual(view)
        # One query per real representative, before any candidate weights are applied.
        z = design(self.reps.reshape(8, 4), np.repeat(v, 8, axis=0), "bilinear") @ self.weights
        q = np.exp(-np.logaddexp(0.0, -z))
        payoff = q.prod(-1)
        records = []
        for s, ((original, delta), (prior, tilt)) in enumerate(
            zip(self.approach, self.revision, strict=True)
        ):
            x = features[:, s, base.MODES.index("combined")]
            logits = original(base.blocks(features[:, s, 0], "command")) + delta(
                base.blocks(x, "combined")
            )
            p = logits[:, :4].softmax(-1).double().numpy()
            r = conditional.apply(prior, conditional.select(x, "prior"), self.support)
            refined = conditional.apply(tilt, x, self.support, r).double().numpy()
            combined = (p / p.sum(-1, keepdims=True))[..., None] * (
                refined / refined.sum(-1, keepdims=True)
            )
            check(
                np.allclose(combined.sum(-1), p, rtol=0, atol=1e-6)
                and (combined[:, ~self.support.numpy()] == 0).all(),
                "Conditional update changed group mass",
            )
            mix = combined.reshape(7, 8)
            score = [
                self.survival * math.fsum(w * j for w, j in zip(row, payoff, strict=True))
                for row in mix
            ]
            records.append(dict(p=mix.tolist(), values=score))
        return dict(response=q.tolist(), survival=self.survival, predictors=records)


def serve(fd):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    cv2.setNumThreads(1)
    net = base.Predictor()
    pipe = Connection(fd)
    torch.einsum("ij,jk->ik", torch.ones(1, 1), torch.ones(1, 1))
    check(
        not any(
            name.startswith(base.FORBIDDEN)
            and name not in ("sim.workspace_mount", "sim.wrist_mount")
            for name in sys.modules
        ),
        "Unexpected task data import",
    )
    sys.addaudithook(base.guard)
    pipe.send_bytes(net.identity.encode())
    keys = [net.identity]
    models = []
    for _ in range(4):
        a, w, v, meta, coeff = [
            pipe.recv_bytes(n)
            for n in (32768, base.export.LENGTH, base.nbytes(base.FIELDS), 4096, pack.SIZE)
        ]
        models.append(Refined(json.loads(a), w, v, meta, coeff))
        keys.append(digest(a + w + v + meta + coeff))
    pipe.send_bytes(digest(serial(keys)).encode())
    while True:
        wire = pipe.recv_bytes(base.MAX_PACKET)
        if not wire:
            return
        check(len(wire) == base.MAX_PACKET, "Unexpected sensor fields")
        pipe.send_bytes(serial(base.decide(models, net, base.observation(wire, None))))


if __name__ == "__main__":
    serve(int(sys.argv[1]))
