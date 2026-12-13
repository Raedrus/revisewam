"""Read-only comparison of two historical heads with one shared v2 forecast."""
from pathlib import Path

import torch

from training.breakaway_hold_repair_v3 import pickup_policy as policy
from training.breakaway_hold_repair_v3.common import V2
from training.fixture_b_zeroshot.common import START_FILES
from training.revision_study.contracts import COMMANDS, check, command, load_start
from training.revision_study.decide import rank
from training.revision_study.receipts import verify
from training.revision_study.registry import ROOT, SEEDS, verify_parents

ARMS = ("rvq-v2", "vq-v3-frozen-r")
KNOWN_PIN = "aefb532c61dd8a66befa0a9ed1fbabf88e41a0b298f9e94433debfa62af3561c"


def sources() -> list[Path]:
    """Bind all checkpoints read by load_models, including unused model arms."""
    paths = [Path(__file__).resolve(), policy.KNOWN/"models/selection.json",
             ROOT/"outputs/wm-full-v1/checkpoint_verification.json"]
    for group, names in {
        "breakaway_hold_repair_v3": "pickup_policy fit_adapter fit_downstream protocol common",
        "breakaway_hold_repair_v2": "fit_downstream common",
        "known_geometry_vq": "fit protocol",
        "guide_reversal": "model_eval protocol",
        "world_model": "models eval_transfer dataset",
        "revision_study": "contracts decide receipts registry",
    }.items():
        paths.extend(ROOT/"training"/group/f"{name}.py" for name in names.split())
    for directory in (V2, policy.OUT):
        paths.extend(directory/"models"/name for name in
                     ("downstream-seal.json", "adapter-seal.json", "fit-sources.json"))
    for seed in SEEDS:
        paths.extend([ROOT/f"outputs/wm-full-v1/seed_{seed}/bundle.pt",
                      policy.KNOWN/f"models/vq/seed-{seed}.pt",
                      policy.OUT/f"models/{policy.CONTROL}/seed-{seed}.pt"])
        for directory in (V2/"models/rvq", policy.OUT/"models"/policy.MAIN):
            paths.extend(directory/f"{prefix}seed-{seed}.pt" for prefix in ("", "adapter-"))
    return sorted(paths)


def _verify():
    verify_parents()
    policy.verify_prior_models()
    verify(policy.KNOWN, {"models/selection.json": KNOWN_PIN})
    verify(policy.KNOWN, policy.read(policy.KNOWN/"models/selection.json")["files_sha256"])


def _models(seed):
    base, methods = policy.load_models(seed, "cpu")
    head, reader, adapter = methods[ARMS[0]]
    control, other_reader, other_adapter = methods[ARMS[1]]
    if reader is not other_reader or adapter is not other_adapter:
        raise ValueError("Historical controls must share v2 R and G")
    return tuple(m.eval().requires_grad_(False) for m in (base, adapter, head, control))


@torch.no_grad()
def _score(models, start):
    base, adapter, *heads = models
    ws, wr, q, tip, goal, nest = (x.expand(3, *x.shape) for x in (
        start.ws_pickup, start.wr_start, start.q_start, start.tip_start, start.carry_goal, start.nest_crop))
    cmd = torch.stack([command(mm) for mm in COMMANDS])
    z = base.encode_start(ws, wr, q, tip)
    forecast = base.rollout(z, cmd, goal)
    code = adapter.rollout(ws, wr, q, z, forecast["z_lift"], cmd, goal)["c_arr_hat"]
    check(code, (3, 4))
    transport = forecast["logit_lift"].sigmoid().flatten() * forecast["logit_arr"].sigmoid().flatten()
    return {arm: rank(COMMANDS, transport, head(code, nest))
            for arm, head in zip(ARMS, heads, strict=True)}


def fixed_controls(out: Path, manifest: dict) -> dict:
    if tuple(manifest["seeds"]) != SEEDS or tuple(manifest["commands"]) != COMMANDS:
        raise ValueError("Unexpected seeds or public commands")
    _verify()
    panel = {str(seed): _models(seed) for seed in SEEDS}
    results = {}
    for job in manifest["scenes"]:
        ident = job["scene_id"]
        if ident in results or Path(ident).name != ident or ident in ("", ".."):
            raise ValueError("Invalid or duplicate scene")
        folder = out/"starts"/ident
        receipt = policy.read(folder/"receipt.json")
        if set(receipt) != set(START_FILES):
            raise ValueError("Incorrect start membership")
        verify(folder, receipt)
        start = load_start(folder, job["carry_goal_pose"], folder)
        results[ident] = {seed: _score(models, start) for seed, models in panel.items()}
    return results
