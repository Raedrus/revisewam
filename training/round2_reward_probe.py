"""Read back the two class means behind the selected checkpoint's balanced Brier error."""
import json
import torch
from .round2 import Replay, RUN, make


@torch.no_grad()
def main():
    val = Replay("validation",64,31)
    selected = json.loads((RUN / "selected.json").read_text())
    agent = make(val.meta,256)
    agent.load(str(RUN / selected["checkpoint"]))
    from common.math import two_hot_inv
    # Reuse val_metrics' probe sampling and exact RNG sequence, including augmentation.
    from .round2 import val_metrics
    with torch.random.fork_rng(devices=[0]):
        captured = []
        def hook(module, inputs, output):
            captured.append(output.detach())
        handle = agent.model._reward.register_forward_hook(hook)
        try:
            measured = val_metrics(agent, val)
        finally:
            handle.remove()
        assert abs(measured["selection"]-selected["selection"]) < 1e-6 and len(captured)==1
        prob = two_hot_inv(captured[0],agent.cfg).flatten().clamp(0,1)
    end = torch.tensor(val.term_indices,device="cuda")
    truth = val.rewards[torch.cat((end,end-30))]
    report = {}
    for key, value in (("negative", 0),("positive",1)):
        subset = prob[truth == value]
        report[key] = dict(n=len(subset), mean=float(subset.mean()), lowest=float(subset.min()), highest=float(subset.max()))
    report.update(balanced_brier=measured["balanced_reward_brier"], constant_half_balanced_brier=.25)
    (RUN/"reward_probe.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__ == "__main__":
    main()
