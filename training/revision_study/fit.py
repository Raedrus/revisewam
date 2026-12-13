"""§§14, 17–18. One paired update first, then a separate fixed-budget offline pilot."""
import argparse
import io
from itertools import groupby
import json
import os
import platform
import re
import resource
from time import perf_counter

import cv2
import numpy as np
import torch

from . import objectives, pairs
from .batches import Examples, TRANSFORM, chunks
from .receipts import digest, publish, verify, write
from .registry import ROOT, SEEDS, load_teacher, tensor_hash
from .students import make_student, parameter_counts

ARMS = ("structured", "direct", "direct_aux")
PACKAGE = ROOT / "training/revision_study"
BASELINE = ROOT / "outputs/revision-study-baseline-20261212/REVISEWAM_ARCHITECTURE_MASTER.md"
SPEC = "73b9cc996e9071e84ff8f9a0051b09515caf1d00f0fce76747c86b959ac81609"
BATCH = 16
OPT = dict(lr=0.001, weight_decay=0.0001)


def configure(device):
    if device == "cuda" and os.getenv("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise ValueError("Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before CUDA initialization")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def sources():
    files = [*PACKAGE.rglob("*.py"), ROOT / "plans/revision-study-build.md",
             ROOT / "training/world_model/train.py", ROOT / "training/world_model/dataset.py",
             ROOT / "training/world_model/models.py", ROOT / "training/guide_reversal/model_eval.py",
             ROOT / "training/rack_skills.py", BASELINE]
    if digest(BASELINE) != SPEC:
        raise ValueError("Changed master baseline")
    return {str(p.relative_to(ROOT)): digest(p) for p in files}


def directory(run_id):
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", run_id):
        raise ValueError("Invalid run ID")
    return ROOT / f"outputs/revision-study-{run_id}"


def read(path):
    return json.loads(path.read_bytes())


def require_gate(folder, source, device):
    receipt = read(folder / "complete.json")
    verify(folder, receipt["files"])
    if (receipt["stage"] != "gate" or read(folder / "sources.json") != source
            or read(folder / "protocol.json")["device"] != device):
        raise ValueError("A matching paired-update gate is required")
    for seed in SEEDS:
        record = read(folder / f"seed-{seed}/result.json")
        if (record["before"] != record["after"] or set(record["arms"]) != set(ARMS)
                or len(record["parity"]) != 2 or any(x["steps"] != 1 for x in record["arms"].values())):
            raise ValueError("Incomplete gradient or composition gate")
    return digest(folder / "complete.json")


def named_hashes(model):
    return {k: tensor_hash(v) for k, v in model.state_dict().items()}


def update(model, opt, arm, batch):
    opt.zero_grad(set_to_none=True)
    out = model(*batch.inputs) if arm == "structured" else model(*batch.inputs, batch.nest)
    components = {}
    if arm in ("structured", "direct_aux"):
        observed = model.observed_lift(batch.lift_code, batch.lift_observed, batch.inputs[-1])
        components["grip"] = objectives.structured_loss(out, batch.code, batch.lift_code, observed)
    if arm in ("direct", "direct_aux"):
        components["soft_bce"] = objectives.direct_loss(out["logit"], batch.soft)
    loss = sum(components.values())
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite loss")
    loss.backward()
    if any(p.grad is None for p in model.parameters()):
        raise ValueError("Untrained head or missing gradient")
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
    opt.step()
    return dict(loss=float(loss.detach()), gradient_norm=norm.item(),
                components={k: v.detach().item() for k, v in components.items()})


def train_arm(folder, teacher, examples, schedule, arm, device, gate):
    torch.manual_seed(teacher.seed)
    model = make_student(arm).to(device).train()
    initial = named_hashes(model)
    opt = torch.optim.AdamW(model.parameters(), **OPT)
    frozen = {id(p) for m in (teacher.base, teacher.reader, teacher.head) for p in m.parameters()}
    owned = {id(p) for g in opt.param_groups for p in g["params"]}
    if frozen & owned or owned != {id(p) for p in model.parameters() if p.requires_grad}:
        raise ValueError("Wrong optimizer ownership")
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    log = []
    for epoch, epoch_rows in groupby(schedule["rows"], key=lambda r: r["epoch"]):
        for rows in chunks(list(epoch_rows), BATCH):
            t0 = perf_counter()
            stats = update(model, opt, arm, examples.batch(rows, device))
            log.append(dict(step=len(log)+1, epoch=epoch, lr=OPT["lr"], **stats,
                            seconds=perf_counter()-t0, n=len(rows),
                            groups=[examples.data.pickups[r["pickup_id"]].group for r in rows]))
            if gate:
                break
        if gate:
            break
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = perf_counter() - start
    teacher.assert_frozen()
    final = named_hashes(model)
    if (not all(torch.isfinite(w).all() for w in model.state_dict().values())
            or any(initial[k] == final[k] for k, _ in model.named_parameters())
            or len(log) != (1 if gate else schedule["steps"])):
        raise ValueError("Invalid or incomplete learner update")
    write(folder / f"{arm}-optimizer.json", log)
    checkpoint = io.BytesIO()
    torch.save(dict(arm=arm, seed=teacher.seed, teacher_digest=teacher.digest,
                    schedule=schedule["digest"], updates=len(log), weights=model.state_dict()), checkpoint)
    checkpoint_hash = publish(folder / f"models/{arm}.pt", checkpoint.getvalue())
    n = sum(row["n"] for row in log)
    frozen_modules = [teacher.base] + ([teacher.head] if arm == "structured" else [])
    parameters = parameter_counts(model)
    parameters["with_frozen_inference_modules"] = parameters["total"] + sum(
        p.numel() for m in frozen_modules for p in m.parameters())
    return dict(steps=len(log), examples=n, parameters=parameters, model_sha256=checkpoint_hash,
                trainable_names=[k for k, _ in model.named_parameters()], initial=initial, final=final,
                seconds=elapsed, examples_per_second=n/elapsed,
                peak_allocated_bytes=torch.cuda.max_memory_allocated() if device=="cuda" else None,
                process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                schedule=schedule["digest"])


@torch.no_grad()
def validate(folder, teacher, examples, schedule, arm, device):
    """Read back fixed endpoints. No optimization, checkpoint choice or execution."""
    state = torch.load(folder / f"models/{arm}.pt", map_location=device, weights_only=True)
    if (state["teacher_digest"], state["arm"], state["seed"]) != (teacher.digest, arm, teacher.seed):
        raise ValueError("Checkpoint lineage mismatch")
    model = make_student(arm).to(device).eval()
    model.load_state_dict(state["weights"])
    results = []
    for rows in chunks(schedule["rows"], BATCH):
        batch = examples.batch(rows, device)
        if arm == "structured":
            code = model(*batch.inputs)["c_arr_hat"].cpu()
            logit = teacher.head(code, batch.nest.cpu()).reshape(-1, 1)
        else:
            logit = model(*batch.inputs, batch.nest)["logit"].cpu()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, batch.soft.cpu(), reduction="none")
        for k, r in enumerate(rows):
            p = examples.data.pickups[r["pickup_id"]]
            seat, target, transport = logit[k].sigmoid().item(), batch.soft[k].item(), batch.transport[k].item()
            results.append(dict(pickup_id=p.trial_id, nest_id=r["nest_id"], side=p.side,
                                session=p.session, command_mm=p.command, teacher=target, logit=logit[k].item(),
                                seat=seat, transport=transport, weighted=seat*transport, soft_bce=loss[k].item(),
                                squared_error=(seat-target)**2))
    return results


def run(run_id, device, parent=None):
    configure(device)
    started = perf_counter()
    source = sources()
    gate = parent is None
    stage = "gate" if gate else "pilot"
    parent_digest = None if gate else require_gate(directory(parent), source, device)
    folder = directory(run_id)
    folder.mkdir(exist_ok=False)
    write(folder / "sources.json", source)
    data = pairs.inventory()
    support = pairs.support(data)
    write(folder / "inventory.json", data.summary())
    write(folder / "support.json", support)
    if any(not r["retained"] for r in support["exclusions"] if r["pool"] == "pickups"):
        raise ValueError("Missing side/command stratum, stop for coverage review")
    teachers = [load_teacher(s) for s in SEEDS]
    plans = {}
    for t in teachers:
        for split in (("train",) if gate else pairs.SPLITS):
            sch = pairs.schedule(data, support, seed=t.seed, teacher_digest=t.digest, split=split,
                                 epochs=1 if gate or split=="development" else 45, batch_size=BATCH)
            plans[t.seed, split] = sch
            write(folder / f"seed-{t.seed}/{split}.json", sch)
    protocol = dict(stage=stage, baseline=SPEC, sources=digest(folder / "sources.json"),
                    parent=parent, parent_digest=parent_digest, inventory=data.summary()["digest"],
                    support=support["digest"], device=device, cpu_teacher=True, arms=ARMS, seeds=SEEDS,
                    teacher_provenance=[t.provenance for t in teachers], transform=TRANSFORM,
                    steps_per_arm_seed=1 if gate else plans[0, "train"]["steps"],
                    sampling="first batch only" if gate else "all epochs, fixed final endpoints",
                    optimizer="AdamW", **OPT, max_gradient_norm=5, batch_size=BATCH,
                    validation="none" if gate else "one development pass per seed after all its endpoints",
                    budget=dict(simulator_attempts=0, confirmation_access=False, new_recordings=0),
                    stop="abort on any integrity, nonfinite, coverage or isolation failure",
                    environment=dict(python=platform.python_version(), torch=str(torch.__version__),
                                     numpy=np.__version__, opencv=cv2.__version__,
                                     gpu=torch.cuda.get_device_name() if device=="cuda" else None))
    write(folder / "protocol.json", protocol)
    planned = {str(f.relative_to(folder)):digest(f) for f in folder.rglob("*.json")}
    write(folder / "planned.json", planned)
    print(stage, support["counts"], protocol["steps_per_arm_seed"], flush=True)
    for t in teachers:
        root = folder / f"seed-{t.seed}"
        sch = plans[t.seed, "train"]
        before = t.hashes()
        train = Examples(data, t, sch["rows"][:BATCH] if gate else sch["rows"], "train")
        parity = train.parity()
        arms = {}
        for arm in ARMS:
            arms[arm] = train_arm(root, t, train, sch, arm, device, gate)
            print(t.seed, arm, arms[arm]["steps"], round(arms[arm]["seconds"], 2), flush=True)
        cost = [train.cost]
        if not gate:
            dev = plans[t.seed, "development"]
            validation = Examples(data, t, dev["rows"], "development")
            cost.append(validation.cost)
            for arm in ARMS:
                predictions = validate(root, t, validation, dev, arm, device)
                write(root / f"{arm}-development.json", predictions)
        t.assert_frozen()
        write(root / "result.json", dict(arms=arms, before=before, after=t.hashes(), parity=parity, cost=cost))
    verify(folder, planned)
    verify(ROOT, source)
    index = {str(f.relative_to(folder)):digest(f) for f in folder.rglob("*") if f.is_file()}
    write(folder / "complete.json", dict(stage=stage, files=index, seconds=perf_counter()-started))
    print("Completed", folder, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    parser.add_argument("--pilot-after", metavar="GATE_ID", help="Otherwise run only one paired update")
    args = parser.parse_args()
    run(args.run_id, args.device, args.pilot_after)
