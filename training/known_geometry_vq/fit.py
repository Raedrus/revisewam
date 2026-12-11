"""Run the three paired warm starts with frozen E/F/R/G on the approved splits."""
import argparse
import hashlib
import sys

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from training.guide_reversal.fit import batch_inputs
from training.guide_reversal.model_eval import Samples, SeatingHead, branch_scores, metrics, original_bundle, score
from training.world_model.train import _augment_tensor_batch, set_seed

from .protocol import (ARMS, CODE, ORIGINAL, OUT, PRACTICE, PYTHON, ROOT, SEEDS,
                       digest, load_stage, read, record_command, seal, verify, write)

FROZEN = ("base_model", "reader", "adapter")
STEPS = tuple(range(0, 301, 50))


def tensor_hashes(bundle):
    result = {}
    for module in FROZEN:
        if bundle[module].training or any(parameter.requires_grad for parameter in bundle[module].parameters()):
            raise ValueError(f"{module} must be frozen and in evaluation mode")
        for name, value in bundle[module].state_dict().items():
            hasher = hashlib.sha256(str((tuple(value.shape), value.dtype)).encode())
            hasher.update(value.detach().cpu().contiguous().numpy().tobytes())
            result[f"{module}.{name}"] = hasher.hexdigest()
    return result


def hold_geometry_diagnostic(study, samples, codes, scored):
    rows = {row["trial_id"]: row for row in study["trials"]}
    distances = {}
    for block in scored["blocks"]:
        sid = block["session_id"]
        distances[sid] = {}
        for src, values in block["scoring"].items():
            pair = {row["grasp_offset_mm"]:codes[samples.index[tid]] for tid,row in rows.items()
                    if row["session_id"]==sid and row["setting"]==src}
            d = float(torch.linalg.vector_norm(pair[-12]-pair[12]).item())
            delta_oi = values["margin_X"]
            delta_io = -values["margin_Y"]
            distances[sid][src] = dict(hold_code_l2=d, negative_minus_positive_OI=delta_oi,
                                       negative_minus_positive_IO=delta_io, nest_change_in_margin=delta_io-delta_oi)
    return distances


def train_one(seed, arm, device, data, study, codes):
    bundle, source = original_bundle(seed, device)
    before = tensor_hashes(bundle)
    if bundle["config"]["v_dim"] != 32:
        raise ValueError("Expected 32-dimensional fixture code")
    set_seed(seed)
    head = SeatingHead(bundle, nest_only=arm=="nest-only").to(device)
    trainable = arm != "original"
    if trainable:
        head.requires_grad_(True)
        optimizer = torch.optim.AdamW(head.parameters(), lr=.0003, weight_decay=.0001)
    old_train, new_train, old_dev, new_dev = data
    oc, nc, odc, ndc = codes
    other, other_codes = (old_train,oc) if arm=="original-only" else (new_train,nc)
    old_idx = [i for i,y in enumerate(old_train.labels) if y is not None]
    other_idx = [i for i,y in enumerate(other.labels) if y is not None]
    draws_a = np.random.default_rng([seed,0]).choice(old_idx,size=(300,8))
    draws_b = np.random.default_rng([seed,2 if arm=="original-only" else 1]).choice(other_idx,size=(300,8))
    best = None
    history = []
    losses = []
    for step in range(301 if trainable else 1):
        if step in STEPS:
            prior = metrics(old_dev.labels, branch_scores(head, old_dev, odc))
            fresh = score(head,study,new_dev,ndc)
            if arm=="nest-only":
                assert_ties(fresh)
            criterion = .5*(prior["brier"]+fresh["branch_metrics"]["brier"])
            key = (-fresh["joint_reversals"],criterion,step)
            history.append(dict(step=step, old_development=prior, new_development=fresh, mean_brier=criterion))
            if best is None or key < best:
                best = key
                selected = {name: value.detach().cpu().clone() for name,value in head.state_dict().items()}
        if trainable and step < 300:
            head.train()
            nx,cx,yx = batch_inputs(old_train,oc,draws_a[step])
            ny,cy,yy = batch_inputs(other,other_codes,draws_b[step])
            logits = head(torch.cat((cx,cy)), _augment_tensor_batch(torch.cat((nx,ny)),strong=True))
            loss = binary_cross_entropy_with_logits(logits, torch.tensor(yx+yy,device=device,dtype=logits.dtype))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().item()))
    after = tensor_hashes(bundle)
    if before != after:
        raise ValueError(f"A frozen tensor changed in seed {seed}, arm {arm}")
    dest = OUT / "models" / arm
    dest.mkdir(parents=True,exist_ok=True)
    path = dest / f"seed-{seed}.pt"
    with path.open("xb") as stream:
        torch.save(dict(seed=seed, arm=arm, source=source, state=selected),stream)
    chosen = next(row for row in history if row["step"]==best[2])
    receipt = dict(seed=seed, arm=arm, source_bundle_sha256=source, checkpoint_sha256=digest(path),
                   frozen_before=before, frozen_after=after, validation=history, selected=chosen,
                   grip_geometry=hold_geometry_diagnostic(study,new_dev,ndc,chosen["new_development"]), losses=losses)
    if trainable:
        receipt["draws"] = [[old_train.ids[i] for i in a]+[other.ids[i] for i in b]
                            for a,b in zip(draws_a, draws_b, strict=True)]
    write(dest / f"seed-{seed}.json",receipt)
    print(seed, arm, "step",best[2],"joint reversals",chosen["new_development"]["joint_reversals"],
          "original Pool B Brier before/selected",history[0]["old_development"]["brier"],chosen["old_development"]["brier"],
          flush=True)
    return receipt


def assert_ties(scored):
    if any(values["margin_X"] != 0 or values["margin_Y"] != 0
           for block in scored["blocks"] for values in block["scoring"].values()):
        raise ValueError("Nest-only scorer violated exact ties on paired inputs")


def load_head(seed, arm, device):
    model, sha = original_bundle(seed,device)
    state = torch.load(OUT / "models" / arm / f"seed-{seed}.pt",map_location="cpu",weights_only=True)
    if (state["seed"],state["arm"],state["source"]) != (seed,arm,sha):
        raise ValueError("Checkpoint seed or original bundle differs from selection")
    head = SeatingHead(model,nest_only=arm=="nest-only")
    head.load_state_dict(state["state"])
    return model,head.eval()


def run(device):
    physical = OUT / "results/development-physical.json"
    study = read(physical)
    if not study["passed"]:
        raise ValueError("Fresh development resets lack physical support")
    verify(ROOT,read(OUT / "precommit.json")["source_sha256"])
    splits = read(OUT / "splits.json")
    for hashes in splits["inputs_sha256"].values():
        verify(ROOT,hashes)
    folder, _, sessions = load_stage("development")
    trial_ids = [j["trial_id"] for session in sessions for j in session["jobs"]]
    if trial_ids != splits["development"] or [row["trial_id"] for row in study["trials"]] != trial_ids:
        raise ValueError("Development dataset membership differs from precommit")
    data = (Samples(ORIGINAL,splits["original_train"]),Samples(PRACTICE,splits["new_train"]),
            Samples(ORIGINAL,splits["original_development"]),Samples(folder,trial_ids))
    dest = OUT / "models"
    dest.mkdir()
    fitting_source = sorted(CODE.glob("*.py"))
    source_records = seal(ROOT,[str(p.relative_to(ROOT)) for p in fitting_source])
    write(dest / "fit-start.json", dict(development_sha256=digest(physical),
                                       settings=read(OUT / "precommit.json")["fitting"],
                                       splits_sha256=digest(OUT / "splits.json"), sources=source_records))
    arms = {arm:{} for arm in ARMS}
    for seed in SEEDS:
        bundle,_ = original_bundle(seed,device)
        codes = [ds.grip_codes(bundle["reader"],device) for ds in data]
        for arm in ARMS:
            result = train_one(seed,arm,device,data,study,codes)
            arms[arm][str(seed)] = dict(result["selected"], grip_geometry=result["grip_geometry"])
        for arm in ("vq","nest-only","original-only"):
            rows = read(dest / arm / f"seed-{seed}.json")["draws"]
            allowed = set(splits["original_train"])
            second = allowed if arm=="original-only" else set(splits["new_train"])
            if any(len(row)!=16 or not set(row[:8])<=allowed or not set(row[8:])<=second for row in rows):
                raise ValueError(f"Optimizer sample escaped approved split in {arm}")
        assert read(dest / "vq" / f"seed-{seed}.json")["draws"] == read(dest / "nest-only" / f"seed-{seed}.json")["draws"]
    passed = sum(result["new_development"]["joint_reversals"]>=3 for result in arms["vq"].values()) >= 2
    write(OUT / "results/development-scores.json",dict(passed=passed, arms=arms))
    names = [str(p.relative_to(OUT)) for p in sorted(dest.rglob("*")) if p.is_file()]
    names += ["results/development-scores.json","results/development-physical.json","precommit.json"]
    write(dest / "selection.json",dict(passed=passed,files_sha256=seal(OUT,names),source_sha256=source_records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    options = parser.parse_args()
    record_command(OUT, [PYTHON, "-m", "training.known_geometry_vq.fit", *sys.argv[1:]])
    torch.set_num_threads(1)
    run(torch.device(options.device))
