"""CPU-only synthetic public tensors through the historical control pair."""
import json
import torch

from training.revision_qualification import old_heads as old
from training.revision_study.contracts import Start


def test_shared_historical_forecast():
    assert all(p.is_absolute() and p.is_file() for p in old.sources())
    old._verify()
    models = old._models(0)
    assert all(not m.training and all(not p.requires_grad and p.device.type == "cpu"
                                      for p in m.parameters()) for m in models)
    image = torch.zeros(3, 128, 128)
    start = Start(image, image, torch.zeros(9), torch.zeros(3), torch.tensor([.34, .115, 0]), image)
    seen = []
    hooks = [h.register_forward_pre_hook(lambda _, args: seen.append(args)) for h in models[2:]]
    try:
        ranks = old._score(models, start)
    finally:
        for hook in hooks:
            hook.remove()
    assert len(seen) == 2 and all(a is b for a, b in zip(*seen, strict=True))
    a, b = (ranks[k] for k in old.ARMS)
    assert a["transport"] == b["transport"]
    assert a["commands_mm"] == b["commands_mm"] == [-12, 12, 32]
    assert a["logits"] != b["logits"]
    json.dumps(ranks, allow_nan=False)
