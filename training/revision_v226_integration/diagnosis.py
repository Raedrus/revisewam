"""Exploratory path attribution. Never install or choose a crossed model."""

from training.revision_v226.reset import load_frozen
from training.revision_v2.contracts import ROOT, digest, load, check
from .station_replay import (
    index,
    paired,
    inputs,
    tensor_response,
    slots,
    summarize,
    fixture_batch,
    dino,
)
from .scope import PIN
import torch

ADD = ROOT / "plans/revision-v226-integration-audit.json"


def verify():
    check(
        digest(ADD) == "516883bb03a647b9a49861bd03fa6c0de1bd5431316701dfbc0f33878c1211d2"
        and load(ADD)["predecessor"] == PIN,
        "Changed analysis contract",
    )


@torch.inference_mode()
def audit():
    verify()
    rows = index("B_old_fit")
    net = dino()
    models = paired(load_frozen())
    store = {name: [] for name in ("original", "keys_only", "pool_only", "both")}
    error = []
    for row in rows:
        views = [tuple(t.cpu() for t in fixture_batch(net, [img])) for img in inputs(row)]
        per = {k: [] for k in store}
        for network, old, new in models:
            a, b = [slots(new, x) for x in views]
            uses = {k: [] for k in per}
            for sensor, current in zip(views, (a, b), strict=True):
                legacy, g = old.fixture(*sensor)
                check(torch.equal(legacy, current.content), "Another value path changed")
                expected = tensor_response(old, network.centres, (legacy, g))
                for k in per:
                    key = a.address if k in ("both", "keys_only") else current.content
                    pool = current.pooled if k in ("both", "pool_only") else g
                    res = tensor_response(
                        new, network.centres, (torch.cat((key, current.content), -1), pool)
                    )
                    if k == "original":
                        error.append(float((res - expected).abs().max()))
                    uses[k].append(res)
            for k in per:
                per[k].append(torch.stack(uses[k]))
        for k in store:
            store[k].append(torch.stack(per[k]))
    check(max(error) <= 1.0e-6, "Unreproduced original")
    return dict(
        scope="Exploratory key and global pooling substitution on recorded fit sensors. No fit or selection.",
        rows=len(rows),
        max_original_error=max(error),
        physical_starts=0,
        scores={k: summarize(torch.stack(v)) for k, v in store.items()},
    )
