"""Paired 600-step fits on prepared Pool B data and the four-hold development gate."""
import hashlib

import numpy as np
import torch
from torch.nn import functional as F

from training.guide_reversal.model_eval import Samples, SeatingHead, branch_scores, metrics, original_bundle, score
from training.known_geometry_vq.fit import load_head
from training.world_model.train import _augment_tensor_batch, _covariance_penalty, _variance_hinge, set_seed

from .common import HOLDS, KNOWN, ORIGINAL, OUT, PREPARED, ROOT, SEEDS, SETTINGS, WINNERS, digest, log, read, seal, verify, write
from .protocol import CODE, THRESHOLDS, load_stage

ARMS = ("rvq", "vq-expanded", "nest-only")
STEPS = tuple(range(0,601,50))


def tensors(*modules):
    hashes = {}
    for label, module in modules:
        for name, value in module.state_dict().items():
            raw = value.detach().cpu().contiguous().numpy()
            fingerprint = hashlib.sha256(repr((raw.shape, str(raw.dtype))).encode())
            fingerprint.update(raw.tobytes())
            hashes[f"{label}.{name}"] = fingerprint.hexdigest()
    return hashes


def batches(seed, train):
    outputs=[]
    for k,(ds,n) in enumerate(zip(train,(8,4,4),strict=True)):
        known=[i for i,label in enumerate(ds.labels) if label is not None]
        draws=np.random.default_rng([seed,k]).choice(known,size=(600,n),replace=True)
        outputs.append(draws)
    return outputs


def pieces(step, train, draws, device):
    idx=[grid[step] for grid in draws]
    return (
        torch.cat([getattr(ds,key)[j] for ds,j in zip(train,idx,strict=True)]).to(device)
        for key in ("wrist","fingers","nest")
    ), torch.tensor([ds.labels[i] for ds,chunk in zip(train,idx,strict=True) for i in chunk],
                    dtype=torch.float32,device=device)


def vicreg(head, reader, wrist, fingers, nest, y):
    wr1 = _augment_tensor_batch(wrist, strong=False)
    nest1 = _augment_tensor_batch(nest, strong=True)
    wr2 = _augment_tensor_batch(wrist, strong=False)
    nest2 = _augment_tensor_batch(nest, strong=True)
    c1,c2 = reader(wr1,fingers), reader(wr2,fingers)
    v1,v2 = head.fixture(nest1), head.fixture(nest2)
    bce = F.binary_cross_entropy_with_logits(head.scorer(c1,v1).flatten(),y)
    var_reg = _variance_hinge(c1) + _variance_hinge(v1)
    cov_reg = _covariance_penalty(c1) + _covariance_penalty(v1)
    inv_reg = F.mse_loss(c1,c2) + F.mse_loss(v1,v2)
    var_reg2 = _variance_hinge(c2) + _variance_hinge(v2)
    return bce+.25*var_reg+.10*cov_reg+.75*(inv_reg+.5*var_reg2)


@torch.no_grad()
def evaluate(head, reader, old, new, study, device):
    head.eval()
    old_codes = old.grip_codes(reader,device)
    codes = new.grip_codes(reader,device)
    old_metrics = metrics(old.labels,branch_scores(head,old,old_codes))
    new_metrics = metrics(new.labels,branch_scores(head,new,codes))
    if old_metrics["brier"] is None or new_metrics["brier"] is None:
        raise ValueError("Both development splits need readable blind labels")

    trial_index = {(row["session_id"],row["setting"],row["grasp_offset_mm"]):new.index[row["trial_id"]]
                   for row in study["trials"]}
    trial_rows = {row["trial_id"]:row for row in study["trials"]}
    pair_indices = [i for i,tid in enumerate(new.ids) if trial_rows[tid]["grasp_offset_mm"] in (-12,12)]
    from types import SimpleNamespace
    pair_samples = SimpleNamespace(ids=[new.ids[i] for i in pair_indices],nest=new.nest[pair_indices],
                                   labels=[new.labels[i] for i in pair_indices])
    pair_samples.index = {tid:i for i,tid in enumerate(pair_samples.ids)}
    pair_rows = [trial_rows[tid] for tid in pair_samples.ids]
    comparison = []
    block_results = []
    for block in study["blocks"]:
        sid = block["session_id"]
        outcome = {s:[block["outcomes"][s][str(h)] for h in (-12,12)] for s in SETTINGS}
        comparable = all(block["arrival_matching"][str(h)]["comparable"] for h in (-12,12))
        direction = ["OI","IO"] if comparable and outcome=={"OI":["seated","missed"],"IO":["missed","seated"]} else None
        comparison.append(dict(session_id=sid,lip_x_mm=32,magnitude_set_mm=[24,35],
                               outcomes=outcome,direction=direction))
        margins, codes_dist, scores = {},{},{}
        for setting in SETTINGS:
            ix = [trial_index[sid,setting,hold] for hold in HOLDS]
            # Use each setting's arrival codes and average against all four common nest captures.
            crop = new.nest[ix].to(device).repeat(4,1,1,1)
            grip = codes[ix].repeat_interleave(4,dim=0)
            p = head(grip,crop).sigmoid().reshape(4,4).mean(dim=1).tolist()
            probs = dict(zip(HOLDS,p,strict=True))
            win = WINNERS[setting]
            margins[setting] = probs[win] - max(p for hold,p in probs.items() if hold!=win)
            codes_dist[setting] = float((codes[ix[0]]-codes[ix[1]]).norm().item())
            scores[setting] = probs
        block_results.append(dict(session_id=sid,physical_support=block["physical_support"],
                                  passed=block["physical_support"] and min(margins.values())>=THRESHOLDS["hold_margin"],
                                  margins=margins,minus34_minus12_l2=codes_dist,scores=scores))
    paired = score(head,dict(scheduled_resets=4, selection=dict(negative_wins="OI",positive_wins="IO"),
                             trials=pair_rows,comparison_results=comparison),pair_samples,codes[pair_indices])
    if head.nest_only:
        if any(value!=0 for block in block_results for value in block["margins"].values()) or any(
            row[k]!=0 for block in paired["blocks"] for row in block["scoring"].values()
            for k in ("margin_X","margin_Y")
        ):
            raise ValueError("Nest-only scores did not tie on common nest crops")
    return dict(old_development=old_metrics,new_development=new_metrics,
                mean_brier=.5*(old_metrics["brier"]+new_metrics["brier"]),
                old_dev_brier=old_metrics["brier"],
                full_4hold_passes=sum(block["passed"] for block in block_results),
                pair_reversals=paired["joint_reversals"],paired=paired,blocks=block_results,
                min_L2_minus34_vs_minus12=min(v for block in block_results for v in block["minus34_minus12_l2"].values()))


def fit(seed, arm, train, old, dev, study, draws, device):
    bundle,source = original_bundle(seed,device)
    reader = bundle["reader"]
    head = SeatingHead(bundle,nest_only=arm=="nest-only")
    parameters = list(head.parameters())
    head.requires_grad_(True)
    if arm=="rvq":
        reader.requires_grad_(True)
        parameters += list(reader.parameters())
    frozen=[("base_model",bundle["base_model"]),("adapter",bundle["adapter"])]
    if arm!="rvq":
        frozen.append(("reader",reader))
    before=tensors(*frozen)
    initial_reader=tensors(("reader",reader))
    set_seed(seed)
    optimizer=torch.optim.AdamW(parameters,lr=3e-4,weight_decay=1e-4)
    best=None
    validation=[]
    for step in range(601):
        if step in STEPS:
            report=evaluate(head,reader,old,dev,study,device)
            validation.append(dict(step=step,**report))
            rank=(-report["full_4hold_passes"],-report["pair_reversals"],report["mean_brier"],step)
            if best is None or rank<best:
                best=rank
                selected={key:{k:v.detach().cpu().clone() for k,v in module.state_dict().items()}
                          for key,module in (("head",head),("reader",reader))}
        if step==600:
            break
        (wrist,fingers,nest),y=pieces(step,train,draws,device)
        head.train()
        if arm=="rvq":
            reader.train()
            loss=vicreg(head,reader,wrist,fingers,nest,y)
        else:
            with torch.no_grad():
                codes=reader(wrist,fingers)
            loss=F.binary_cross_entropy_with_logits(head(codes,_augment_tensor_batch(nest,strong=True)),y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters,5.)
        optimizer.step()
    after=tensors(*frozen)
    if before!=after:
        raise ValueError(f"Frozen tensors changed in {arm} seed {seed}")
    dest=OUT/"models"/arm
    dest.mkdir(parents=True,exist_ok=True)
    file=dest/f"seed-{seed}.pt"
    with file.open("xb") as stream:
        torch.save(dict(seed=seed,arm=arm,base_bundle_sha256=source,**selected),stream)
    chosen=next(row for row in validation if row["step"]==best[3])
    record=dict(validation=validation,chosen=chosen,frozen_before=before,frozen_after=after,
                initial_reader=initial_reader,checkpoint_sha256=digest(file))
    write(dest/f"seed-{seed}.json",record)
    print(seed,arm,chosen["step"],{k:chosen[k] for k in (
        "full_4hold_passes","pair_reversals","old_dev_brier","min_L2_minus34_vs_minus12")},flush=True)
    return chosen


def passes(result):
    return (result["full_4hold_passes"]>=THRESHOLDS["full_model_blocks"]
            and result["old_dev_brier"]<=THRESHOLDS["old_brier"]
            and result["min_L2_minus34_vs_minus12"]>=THRESHOLDS["min_reader_distance"])


def run(device):
    pre=read(OUT/"precommit.json")
    verify(OUT,pre["outputs"])
    verify(ROOT,pre["sources"])
    for stage in ("extra_train","dev_4hold"):
        folder,_,_=load_stage(stage)
        joined=read(OUT/"results"/f"{stage}.json")
        verify(folder,joined["receipts"])
        if not joined["passed"]:
            raise ValueError("Physical gate 2 has not passed")
    splits=read(OUT/"splits.json")
    original=read(KNOWN/"splits.json")
    for split in ("original_train","original_development","existing_24_35_train"):
        for tid in splits[split]:
            verify(ROOT,original["inputs_sha256"][tid])
    train=[Samples(path,splits[split]) for path,split in
           ((ORIGINAL,"original_train"), (PREPARED,"existing_24_35_train"), (OUT/"extra_train","extra_train"))]
    old=Samples(ORIGINAL,splits["original_development"])
    dev=Samples(OUT/"dev_4hold",splits["dev_4hold"])
    study=read(OUT/"results/dev_4hold.json")
    arms={arm:{} for arm in (*ARMS,"prev-vq")}
    (OUT/"models").mkdir()
    sources=seal(ROOT,[str((CODE/f"{name}.py").relative_to(ROOT)) for name in
                       ("fit_downstream","review","protocol","common","collect")])
    write(OUT/"models/fit-sources.json",sources)
    for seed in SEEDS:
        frozen, head=load_head(seed,"vq",device)
        arms["prev-vq"][str(seed)]=dict(step=0,**evaluate(head,frozen["reader"],old,dev,study,device))
        draws=batches(seed,train)
        draw_ids=[[ [ds.ids[i] for i in part] for part,ds in zip(step,train,strict=True)]
                  for step in zip(*draws,strict=True)]
        write(OUT/"models"/f"seed-{seed}-draws.json",draw_ids)
        fingerprint=digest(OUT/"models"/f"seed-{seed}-draws.json")
        for arm in ARMS:
            arms[arm][str(seed)]=fit(seed,arm,train,old,dev,study,draws,device)
            if digest(OUT/"models"/f"seed-{seed}-draws.json")!=fingerprint:
                raise ValueError("Paired sampler changed across arms")
    passing=[seed for seed in SEEDS if passes(arms["rvq"][str(seed)])]
    write(OUT/"results/dev-downstream.json",dict(passed=len(passing)>=THRESHOLDS["passing_seeds"],
                                                 passing_seeds=passing,arms=arms))
    names=[str(path.relative_to(OUT)) for path in sorted((OUT/"models").rglob("*")) if path.is_file()]
    write(OUT/"models/downstream-seal.json",seal(OUT,[*names,"results/dev-downstream.json","precommit.json"]))
    print("Gate 3 passing seeds",passing,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    log("fit_downstream")
    run(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
