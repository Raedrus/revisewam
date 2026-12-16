"""Isolated frozen grip readout. The packet contains all seven proposals and no assigned index."""

import json, sys
from multiprocessing.connection import Connection
import numpy as np
import torch
from training.revision_v2.contracts import check, digest
from training.revision_v226_release.worker import guard
from training.revision_v226_transfer import export, forecast
from training.revision_v226_transfer.sense import unpack_prefix, N
from training.revision_v226_refinement import conditional, pack

NAMES = ("command", "combined", "coarse", "refined")
SHAPE = (4, 3, 4, 7, 4)
DENY = (
    "isaaclab",
    "training.revision_v226_support.registration",
    "training.revision_v226_support.capture",
    "training.revision_v226_support.measure",
    "training.revision_v226_support.sources",
    "training.revision_v225.practice",
    "training.fixture_seat_evaluation",
    "training.revision_v226_transfer.protocol",
    "training.revision_v226_camera.protocol",
)


class Readout:
    def __init__(self, proof, raw, details, tilt):
        self.normal, self.old = export.restore(raw, json.loads(proof))
        # The last two blocks of the exported normalizer store the target transform.
        offset = 8 * sum(int(np.prod(s)) for s in export.STATS[:-2])
        self.mu, self.sd = np.frombuffer(raw, "<f8", 8, offset).astype("<f4").reshape(2, 4)
        meta = json.loads(details)
        check(set(meta) == {"valid", "codes", "hashes", "centres"}, "Unexpected fields")
        self.valid = torch.tensor(meta["valid"])
        self.codes = np.asarray(meta["codes"], float)
        self.coarse = np.asarray(meta["centres"], float)
        check(
            self.valid.shape == (4, 2)
            and self.valid.dtype == torch.bool
            and self.valid[:, 0].all()
            and self.codes.shape == (4, 2, 4)
            and self.coarse.shape == (4, 4)
            and (self.sd > 0).all(),
            "Unsupported dictionary",
        )
        self.children = pack.restore(tilt, meta["hashes"])

    @torch.inference_mode()
    def predict(self, raw):
        key, goals, dyn = unpack_prefix(raw)
        x = self.normal.apply(np.tile(key, (7, 1)), goals, dyn.transpose(2, 0, 1, 3))
        out = []
        for i, ((cmd, delta), (prior, adjust)) in enumerate(
            zip(self.old, self.children, strict=True)
        ):
            a = cmd(forecast.blocks(x[:, i, 0], "command"))
            v = x[:, i, forecast.EFFECTS.index("combined")]
            full = a + delta(v)
            points = self.mu + self.sd * torch.stack([a[:, 4:], full[:, 4:]]).numpy()
            p = full[:, :4].softmax(-1).double().numpy()
            p = p / p.sum(-1, keepdims=True)
            anchor = conditional.apply(prior, conditional.select(v, "prior"), self.valid)
            r = conditional.apply(adjust, v, self.valid, anchor).double().numpy()
            nested = p[..., None] * (r / r.sum(-1, keepdims=True))
            check(
                (nested[:, ~self.valid.numpy()] == 0).all()
                and np.allclose(nested.sum(-1), p, rtol=0, atol=1e-12),
                "Changed parent mass",
            )
            out.append(
                np.stack((*points, p @ self.coarse, np.einsum("agk,gkd->ad", nested, self.codes)))
            )
        return np.stack(out)


def predict(models, raw):
    check(len(models) == 4 and len(raw) == N * 4, "Incomplete observation or excess fields")
    values = np.stack([m.predict(raw) for m in models])
    check(values.shape == SHAPE and np.isfinite(values).all(), "Missing grasp")
    return values


def serve(fd):
    link = Connection(fd)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    check(not any(n.startswith(DENY) for n in sys.modules), "Host modules in predictor")
    sys.addaudithook(lambda event, args: None if link.closed else guard(event, args))
    try:
        link.send_bytes(b"READY")
        models = []
        for _ in range(4):
            bundle = [link.recv_bytes(n) for n in (32768, export.LENGTH, 4096, pack.SIZE)]
            models.append(Readout(*bundle))
            link.send_bytes(bytes.fromhex(digest(b"".join(bundle))))
        while True:
            raw = link.recv_bytes(N * 4)
            if not raw:
                return
            result = predict(models, raw)
            link.send_bytes(bytes.fromhex(digest(raw)) + result.astype("<f8").tobytes())
    finally:
        link.close()


if __name__ == "__main__":
    serve(int(sys.argv[1]))
