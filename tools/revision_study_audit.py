"""Rebuild development metrics from sealed files in a fresh process, without an optimizer."""
import argparse
from dataclasses import replace
from itertools import groupby
import json
from statistics import mean

import torch

from training.revision_study.batches import Examples, chunks
from training.revision_study.decide import score
from training.revision_study.fit import (
    ARMS, BATCH, SEEDS, configure, directory, load_teacher, named_hashes, pairs, read,
    require_gate, sources, validate,
)
from training.revision_study.receipts import digest, verify
from training.revision_study.students import make_student


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit(run_id):
    folder = directory(run_id)
    receipt = read(folder / "complete.json")
    require(receipt["stage"] == "pilot", "Not a completed development pilot")
    verify(folder, receipt["files"])
    verify(folder, read(folder / "planned.json"))
    protocol = read(folder / "protocol.json")
    device = protocol["device"]
    configure(device)
    source = sources()
    require(source == read(folder / "sources.json"), "Source mismatch")
    require(require_gate(directory(protocol["parent"]), source, device) == protocol["parent_digest"],
            "Gate seal mismatch")
    data = pairs.inventory()
    support = pairs.support(data)
    require(support["digest"] == protocol["support"], "Support mismatch")
    result = dict(pilot=run_id, complete_sha256=digest(folder / "complete.json"),
                  protocol_sha256=digest(folder / "protocol.json"), gate_sha256=protocol["parent_digest"],
                  source_index_sha256=protocol["sources"], seconds=receipt["seconds"],
                  counts=support["counts"], seeds={})
    for seed in SEEDS:
        teacher = load_teacher(seed)
        root = folder / f"seed-{seed}"
        record = read(root / "result.json")
        require(record["before"] == record["after"] == teacher.hashes(), "Parent tensors differ")
        for split, epochs in (("train", 45), ("development", 1)):
            plan = pairs.schedule(data, support, split=split, epochs=epochs, seed=seed,
                                  teacher_digest=teacher.digest)
            require(plan["digest"] == read(root / f"{split}.json")["digest"], "Schedule mismatch")
        train = read(root / "train.json")
        expected = [[data.pickups[r["pickup_id"]].group for r in rows]
                    for _, epoch in groupby(train["rows"], key=lambda r: r["epoch"])
                    for rows in chunks(list(epoch), BATCH)]
        dev = Examples(data, teacher, plan["rows"], "development")
        metrics = {}
        reference = None
        forecasts = []
        for arm in ARMS:
            model = make_student(arm)
            checkpoint = torch.load(root / f"models/{arm}.pt", map_location="cpu", weights_only=True)
            model.load_state_dict(checkpoint["weights"])
            log = read(root / f"{arm}-optimizer.json")
            info = record["arms"][arm]
            require(train["digest"] == checkpoint["schedule"] == info["schedule"], "Different schedules")
            require(info["final"] == named_hashes(model), "Endpoint tensor hash mismatch")
            require(checkpoint["updates"] == info["steps"] == len(log) == train["steps"], "Step mismatch")
            require([r["groups"] for r in log] == expected, "Optimizer order mismatch")
            rows = read(root / f"{arm}-development.json")
            require(validate(root, teacher, dev, plan, arm, device) == rows, "Endpoint replay mismatch")
            shared = [(r["pickup_id"], r["nest_id"], r["transport"], r["teacher"]) for r in rows]
            if reference is not None:
                require(shared == reference, "Development inputs or labels differ")
            reference = shared
            item = {k: info[k] for k in ("steps", "examples", "parameters", "seconds", "peak_allocated_bytes")}
            for side in ("all", "left", "right"):
                subset = [r for r in rows if side=="all" or r["side"] == side]
                item[side] = dict(n=len(subset), soft_bce=mean(r["soft_bce"] for r in subset),
                                  mse=mean((r["seat"]-r["teacher"])**2 for r in subset),
                                  weighted_mse=mean((r["weighted"]-r["transport"]*r["teacher"])**2 for r in subset))
            # Synthetic developer queries only. One recorded offset has an
            # observed hand. None of the three crossed commands has a seat label.
            model.eval()
            diagnostic = []
            for r in rows:
                start = replace(dev.starts[r["pickup_id"]], nest_crop=dev.nests[r["nest_id"]])
                branches = score(start, model, teacher, arm)
                idx = branches["commands_mm"].index(r["command_mm"])
                require(abs(branches["seat"][idx]-r["seat"]) <= 1e-5,
                        "CPU candidate and CUDA endpoint disagree")
                diagnostic.append(dict(pickup_id=r["pickup_id"], nest_id=r["nest_id"],
                                       recorded_command=r["command_mm"], teacher=r["teacher"],
                                       **branches))
            item["choices"] = diagnostic
            forecasts.append(diagnostic)
            metrics[arm] = item
        for control in ARMS[1:]:
            metrics[control]["agreement_with_structured"] = {
                mode: sum(a["choices"][mode] == b["choices"][mode]
                          for a,b in zip(forecasts[0],metrics[control]["choices"], strict=True))
                for mode in ("seat", "weighted")}

        result["seeds"][seed] = dict(arms=metrics, shared_cost=record["cost"])
    result["seed_means"] = {arm: {k: mean(v["arms"][arm]["all"][k] for v in result["seeds"].values())
                                   for k in ("soft_bce", "mse", "weighted_mse")} for arm in ARMS}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    print(json.dumps(audit(parser.parse_args().run_id), indent=2, allow_nan=False))
