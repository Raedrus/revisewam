"""Distill fresh G against the repaired reader on the published rack-free split."""
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader

from training.breakaway_hold_repair_v2.fit_adapter import CachedPoolA, published_data
from training.guide_reversal.model_eval import original_bundle
from training.world_model.train import TrainConfig, set_seed, train_grip_adapter

from .common import OUT, ROOT, SEEDS, digest, log, read, seal, verify, write
from .fit_downstream import MAIN, tensors
from .protocol import CODE, THRESHOLDS

CLOSE_PAIRS = ((-12, 12), (12, 32))


def reader_bundle(seed, device):
    bundle, checksum = original_bundle(seed, device)
    model = torch.load(OUT / "models" / MAIN / f"seed-{seed}.pt", map_location="cpu", weights_only=True)
    if (model["seed"], model["arm"], model["base_bundle_sha256"]) != (seed, MAIN, checksum):
        raise ValueError("R/V/Q checkpoint and base differ")
    bundle["reader"].load_state_dict(model["reader"])
    return bundle, checksum, model


@torch.no_grad()
def diagnostics(adapter, base, reader, loader, meta, device):
    cells, close = defaultdict(list), defaultdict(dict)
    rows = []
    for batch in loader:
        ws, wrist, q, tip, cmd, goal = (batch[k].to(device) for k in
                                      ("ws_pickup", "wr_start", "q_start", "tip_start", "grasp_cmd", "carry_goal"))
        start = base.encode_start(ws, wrist, q, tip)
        lift, _ = base.step_grasp(start, cmd)
        predicted = adapter.rollout(ws, wrist, q, start, lift, cmd, goal)["c_arr_hat"]
        observed = reader(batch["wr_arr"].to(device), batch["finger_arr"].to(device))
        for tid, p, o in zip(batch["trial_id"], predicted, observed, strict=True):
            row = meta[tid]
            condition, command = row["stop_condition"], row["grasp_offset_mm"]
            error = float((p - o).norm())
            cells[condition, command].append(error)
            rows.append(dict(trial_id=tid, stop_condition=condition, command=command, observed=o.tolist(),
                             predicted=p.tolist(), error_l2=error))
            if condition == "stop_close":
                close[row["session_id"], row["side"]][command] = (p, o, row["reset_jitter"])
    if len(rows) != 36 or len(close) != 4:
        raise ValueError("Pool A must contain four matched session/side close sets")
    separations = {}
    for a, b in CLOSE_PAIRS:
        comparisons = []
        for (session, side), coded in sorted(close.items()):
            p, q = coded[a], coded[b]
            comparisons.append(dict(session_id=session, side=side, predicted_l2=float((p[0] - q[0]).norm()),
                                    observed_l2=float((p[1] - q[1]).norm()), reset_jitter=[p[2], q[2]]))
        separations[f"{a}:{b}"] = dict(predicted_l2=float(np.mean([r["predicted_l2"] for r in comparisons])),
                                        observed_l2=float(np.mean([r["observed_l2"] for r in comparisons])),
                                        pairs=comparisons)
    return dict(per_cell=[dict(condition=c, command=cmd, n=len(v), mean_l2=float(np.mean(v)))
                          for (c, cmd), v in sorted(cells.items())], stop_close=separations, trials=rows)


def passes(row):
    return (row["arr_cos"] >= THRESHOLDS["adapter_cos"] and row["arr_mse"] <= THRESHOLDS["adapter_mse"]
            and all(s["predicted_l2"] >= THRESHOLDS["adapter_min_distance"] for s in row["stop_close"].values()))


def run(device):
    verify(OUT, read(OUT / "models/downstream-seal.json"))
    verify(ROOT, read(OUT / "models/fit-sources.json"))
    if not read(OUT / "results/dev-downstream.json")["passed"]:
        raise ValueError("Stage 3 did not pass")
    train, dev, meta, membership = published_data()
    write(OUT / "models/pool-a-membership.json", membership)
    rows = {}
    for seed in SEEDS:
        bundle, checksum, _ = reader_bundle(seed, device)
        base, reader = bundle["base_model"], bundle["reader"]
        before = tensors(("base_model", base), ("reader", reader))
        set_seed(seed)
        train_loader = DataLoader(CachedPoolA(train, seed), batch_size=16, shuffle=True)
        dev_loader = DataLoader(CachedPoolA(dev), batch_size=36, shuffle=False)
        adapter, metrics = train_grip_adapter(train_loader, dev_loader, base, reader,
                                               TrainConfig(adapter_epochs=45, batch_size=16, lr=1e-3), device)
        after = tensors(("base_model", base), ("reader", reader))
        if before != after:
            raise ValueError(f"Frozen base or reader changed during adapter distillation for seed {seed}")
        details = diagnostics(adapter, base, reader, dev_loader, meta, device)
        rows[str(seed)] = dict(metrics, **details, frozen_before=before, frozen_after=after)
        base_path = OUT / "models" / MAIN
        with (base_path / f"adapter-seed-{seed}.pt").open("xb") as stream:
            torch.save(dict(seed=seed, base_bundle_sha256=checksum,
                            reader_checkpoint_sha256=digest(base_path / f"seed-{seed}.pt"),
                            adapter=adapter.state_dict()), stream)
        print(seed, metrics, {pair: row["predicted_l2"] for pair, row in details["stop_close"].items()}, flush=True)
    passing = [seed for seed in SEEDS if passes(rows[str(seed)])]
    write(OUT / "results/adapter-val.json", dict(passed=len(passing) >= THRESHOLDS["passing_seeds"],
                                                 passing_seeds=passing, seeds=rows))
    names = ["results/adapter-val.json", "models/pool-a-membership.json", "models/downstream-seal.json",
             *[f"models/{MAIN}/adapter-seed-{seed}.pt" for seed in SEEDS]]
    write(OUT / "models/adapter-seal.json", dict(outputs=seal(OUT, names),
          sources=seal(ROOT, [str((CODE / "fit_adapter.py").relative_to(ROOT)),
                             "training/breakaway_hold_repair_v2/fit_adapter.py",
                             "training/world_model/train.py", "training/world_model/dataset.py"])))


if __name__ == "__main__":
    log("fit_adapter")
    torch.set_num_threads(1)
    run(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
