"""Distill a fresh adapter into each selected reader's coordinates using rack-free Pool A."""
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from training.guide_reversal.model_eval import original_bundle
from training.world_model.dataset import PoolADataset, _augment_rgb
from training.world_model.train import TrainConfig, full_pool_split, set_seed, train_grip_adapter

from .common import A, OUT, ROOT, SEEDS, digest, log, read, seal, verify, write
from .fit_downstream import tensors
from .protocol import CODE, THRESHOLDS

IMAGE_KEYS = ("ws_pickup", "wr_start", "wr_lift", "ws_arr", "wr_arr")
TRAIN_KEYS = ("trial_id","ws_pickup","wr_start","wr_lift","wr_arr","q_start","tip_start",
              "q_lift","tip_lift","finger_lift","finger_arr","grasp_cmd","carry_goal")


class CachedPoolA(Dataset):
    """Keep clean RGB tensors in memory and apply the published online augmentation."""
    def __init__(self, rows, seed=None):
        self.rows = rows
        self.rng = None if seed is None else np.random.default_rng(seed)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        selected = {key: row[key] for key in TRAIN_KEYS}
        if self.rng is not None:
            # Preserve the original PoolADataset RNG order, including the unused arrival workspace image.
            for key in IMAGE_KEYS:
                changed = _augment_rgb(row[key].numpy(), self.rng)
                if key in selected:
                    selected[key] = torch.from_numpy(changed)
        return selected


def published_data():
    references={}
    for tag in ("manifest.sha256","data.sha256"):
        for line in (A/tag).read_text().splitlines():
            checksum,name=line.split(maxsplit=1)
            references[name]=checksum
    verify(A,references)
    all_rows=PoolADataset(A,augment=False)
    _,_,membership=full_pool_split(all_rows,"session_group",.2)
    indices={rec["trial_id"]:i for i,(_,rec) in enumerate(all_rows.entries)}
    train=[all_rows[indices[tid]] for tid in membership["trial_ids"]["train"]]
    dev=[all_rows[indices[tid]] for tid in membership["trial_ids"]["development"]]
    if (len(train),len(dev))!=(144,36):
        raise ValueError("Pool A does not match the published 144/36 split")
    contract=read(A/"manifest.json")["contract"]
    images=contract["model_images"]
    if "prepickup-nest-crop.png" in images or any((path/"labels.json").exists() for path,_ in all_rows.entries):
        raise ValueError("Pool A must be fixture- and seating-label-free")
    metadata={j["trial_id"]:dict(j,session_id=s["session_id"]) for s in read(A/"audit/jobs.json")
              if s["split"]=="development" for j in s["jobs"]}
    if set(metadata)!={row["trial_id"] for row in dev}:
        raise ValueError("Pool A validation command metadata differs from the published split")
    return train,dev,metadata,membership


def reader_bundle(seed, device):
    bundle,sha = original_bundle(seed,device)
    path=OUT/"models/rvq"/f"seed-{seed}.pt"
    data=torch.load(path,map_location="cpu",weights_only=True)
    if (data["seed"],data["arm"],data["base_bundle_sha256"])!=(seed,"rvq",sha):
        raise ValueError("R/V/Q checkpoint has the wrong base bundle")
    bundle["reader"].load_state_dict(data["reader"])
    return bundle,sha,data


@torch.no_grad()
def diagnostics(adapter, base, reader, loader, meta, device):
    cells=defaultdict(list)
    close=defaultdict(dict)
    rows=[]
    for batch in loader:
        ws,wr,q,t,cmd,goal=(batch[name].to(device) for name in
                           ("ws_pickup","wr_start","q_start","tip_start","grasp_cmd","carry_goal"))
        z=base.encode_start(ws,wr,q,t)
        lift,_=base.step_grasp(z,cmd)
        predicted=adapter.rollout(ws,wr,q,z,lift,cmd,goal)["c_arr_hat"]
        observed=reader(batch["wr_arr"].to(device),batch["finger_arr"].to(device))
        for tid,p,o in zip(batch["trial_id"],predicted,observed,strict=True):
            row=meta[tid]
            condition,command=row["stop_condition"],row["grasp_offset_mm"]
            error=float((p-o).norm())
            cells[condition,command].append(error)
            rows.append(dict(trial_id=tid,stop_condition=condition,command=command,observed=o.tolist(),
                             predicted=p.tolist(),error_l2=error))
            if condition=="stop_close" and command in (-12,12):
                close[row["session_id"],row["side"]][command]=(p,o,row["reset_jitter"])
    separations=[]
    for (session,side), data in sorted(close.items()):
        neg,pos=data[-12],data[12]
        separations.append(dict(session_id=session,side=side,predicted_l2=float((neg[0]-pos[0]).norm()),
                                observed_l2=float((neg[1]-pos[1]).norm()),reset_jitter=[neg[2],pos[2]]))
    assert len(separations)==4 and len(rows)==36
    return dict(per_cell=[dict(condition=cond,command=cmd,n=len(v),mean_l2=float(np.mean(v)))
                          for (cond,cmd),v in sorted(cells.items())],
                stop_close_pairs=separations,predicted_stop_close_l2=float(np.mean([r["predicted_l2"] for r in separations])),
                observed_stop_close_l2=float(np.mean([r["observed_l2"] for r in separations])),trials=rows)


def passes(data):
    return (data["arr_cos"]>=THRESHOLDS["adapter_cos"] and data["arr_mse"]<=THRESHOLDS["adapter_mse"]
            and data["predicted_stop_close_l2"]>=THRESHOLDS["adapter_min_distance"])


def run(device):
    verify(OUT,read(OUT/"models/downstream-seal.json"))
    verify(ROOT,read(OUT/"models/fit-sources.json"))
    if not read(OUT/"results/dev-downstream.json")["passed"]:
        raise ValueError("Adapter fitting requires a passed downstream gate")
    train,dev,meta,membership=published_data()
    write(OUT/"models/pool-a-membership.json",membership)
    results={}
    for seed in SEEDS:
        bundle,sha,_=reader_bundle(seed,device)
        base,reader=bundle["base_model"],bundle["reader"]
        before=tensors(("base_model",base),("reader",reader))
        set_seed(seed)
        loader=DataLoader(CachedPoolA(train,seed),batch_size=16,shuffle=True)
        validation=DataLoader(CachedPoolA(dev),batch_size=36,shuffle=False)
        adapter,validation_metrics=train_grip_adapter(loader,validation,base,reader,
                                                       TrainConfig(adapter_epochs=45,batch_size=16,lr=1e-3),device)
        after=tensors(("base_model",base),("reader",reader))
        if before!=after:
            raise ValueError(f"Frozen base/reader changed during adapter fitting for seed {seed}")
        targeted=diagnostics(adapter,base,reader,validation,meta,device)
        results[str(seed)]=dict(validation_metrics,**targeted,frozen_before=before,frozen_after=after)
        target=OUT/"models/rvq"/f"adapter-seed-{seed}.pt"
        with target.open("xb") as stream:
            torch.save(dict(seed=seed,base_bundle_sha256=sha,
                            reader_checkpoint_sha256=digest(OUT/"models/rvq"/f"seed-{seed}.pt"),
                            adapter=adapter.state_dict()),stream)
        print(seed,validation_metrics,targeted["predicted_stop_close_l2"],targeted["observed_stop_close_l2"],flush=True)
    accepted=[seed for seed in SEEDS if passes(results[str(seed)])]
    write(OUT/"results/adapter-val.json",dict(passed=len(accepted)>=THRESHOLDS["passing_seeds"],
                                             passing_seeds=accepted,seeds=results))
    names=["results/adapter-val.json","models/pool-a-membership.json","models/downstream-seal.json",
           *[f"models/rvq/adapter-seed-{seed}.pt" for seed in SEEDS]]
    write(OUT/"models/adapter-seal.json",dict(outputs=seal(OUT,names),
            sources=seal(ROOT,[str((CODE/"fit_adapter.py").relative_to(ROOT)),
                               "training/world_model/train.py","training/world_model/dataset.py"])))


if __name__=="__main__":
    torch.set_num_threads(1)
    log("fit_adapter")
    run(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
