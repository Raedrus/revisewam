"""Conditional 12-scene test of the frozen pre-pickup grip forecaster."""
import argparse
import fcntl
import os
import shutil
import subprocess
import sys
import traceback

import numpy as np
import torch

from training.guide_reversal.collector import check_start
from training.guide_reversal.prepickup_scene import PrepickupRunner
from training.guide_reversal.review import pool_review, terminal_paths
from training.world_model.dataset import (GRASP_SCALE_MM, PICKUP_WS_CROP_FRAC, WRIST_HAND_CROP_FRAC,
                                          WRIST_START_CROP_FRAC, _finger_features_seq, _load_rgb)

from .collect import gate
from .fit import load_head
from .locked import reserve
from .protocol import (CODE, COMMANDS, GOAL, OUT, PYTHON, ROOT, SEEDS, digest,
                       load_stage, pickup_grid, read, record_command, seal, verify, write)

DEST = OUT / "prepickup"


def init():
    gate("locked")
    locked = read(OUT / "results/locked-scores.json")
    if not locked["passed"]:
        raise ValueError("Pre-pickup testing requires a passed locked observed-grip score")
    verify(OUT,read(OUT / "precommit.json")["files_sha256"])
    grid = read(OUT / "prepickup-grid.json")
    if grid != pickup_grid():
        raise ValueError("Changed pickup grid")
    for name in ("logs","starts","scoring","audit"):
        (DEST / name).mkdir(parents=True)
    _, manifest, _ = load_stage("locked")
    write(DEST / "manifest.json", dict(grid,randomization_seed=grid["seed"],capture=manifest["capture"],
                                       breakaway=manifest["breakaway"]))
    write(DEST / "freeze.json", dict(
        outputs=seal(OUT,["prepickup/manifest.json","prepickup-grid.json","locked-predictions.sha256.json",
                          "results/locked-scores.json","models/selection.json"]),
        code=seal(ROOT,[str((CODE / "pickup.py").relative_to(ROOT)), "training/guide_reversal/prepickup_scene.py"])))
    read_frozen()


def read_frozen():
    freeze = read(DEST / "freeze.json")
    verify(OUT,freeze["outputs"])
    verify(ROOT,freeze["code"])
    gate("locked")
    return read(DEST / "manifest.json")


def one(phase, index):
    import cv2
    manifest = read_frozen()
    job = manifest["scenes"][index]
    ident = job["scene_id"]
    number = (DEST / "logs" / f"{ident}.lock").open("a")
    fcntl.flock(number,fcntl.LOCK_EX | fcntl.LOCK_NB)
    slot = None
    for i in range(2):
        candidate = (OUT / f".isaac-{i}.lock").open("a")
        try:
            fcntl.flock(candidate,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            candidate.close()
        else:
            slot=candidate
            break
    if slot is None:
        raise RuntimeError("Both Isaac slots occupied")
    common = DEST / "starts" / ident
    receipt = common / "receipt.json"
    if phase=="capture" and receipt.exists():
        verify(common,read(receipt))
        return
    if phase=="execute":
        verify(DEST,read(DEST / "decisions.sha256.json"))
        verify(common,read(receipt))
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    app = check_start()
    runner = PrepickupRunner(manifest,job)
    if phase=="capture":
        if common.exists():
            count=len(list(common.parent.glob(f"{ident}-partial-*")))
            common.rename(common.with_name(f"{ident}-partial-{count+1}"))
        runner.start(job,common)
        write(receipt,seal(common,sorted(p.name for p in common.iterdir())))
        return
    for offset in job["order"]:
        tid = job["branches"][str(offset)]
        lineage = DEST / "audit/attempts" / tid
        lineage.mkdir(parents=True,exist_ok=True)
        published = lineage / "receipt.json"
        if published.exists():
            verify(DEST,read(published)["files_sha256"])
            continue
        folders = {key:DEST / name / tid for key,name in
                   (("public","trials"),("audit","audit/trials"),("terminal","scoring"))}
        attempts = sorted(p for p in lineage.iterdir() if p.is_dir())
        previous = attempts[-1] if attempts else None
        for key,folder in folders.items():
            if folder.exists() and previous:
                shutil.move(folder,previous / f"partial-{key}")
            folder.mkdir(parents=True)
        attempt=lineage / f"{len(attempts)+1:03d}"
        attempt.mkdir()
        write(attempt / "start.json",dict(retries=previous.name if previous else None,
                                          scene_id=ident,branch_id=tid,offset=offset,
                                          decisions_sha256=digest(DEST / "decisions.sha256.json")))
        runner.execute(job,offset,folders["public"],folders["audit"],folders["terminal"],common)
        write(folders["public"] / "record.json",dict(trial_id=tid,scene_group=ident,
                                                     grasp_offset_mm=offset,carry_goal_pose=GOAL))
        names=[str(p.relative_to(DEST)) for folder in folders.values() for p in sorted(folder.iterdir())]
        write(published,dict(attempt=attempt.name,files_sha256=seal(DEST,names)))


def launch(phase):
    from concurrent.futures import ThreadPoolExecutor
    manifest=read_frozen()
    extra=dict(PYTHONPATH=str(ROOT),OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
    if phase=="execute":
        verify(DEST,read(DEST / "decisions.sha256.json"))

    def run(index):
        ident=manifest["scenes"][index]["scene_id"]
        argv=[PYTHON,"-u","-m","training.known_geometry_vq.pickup",phase,"--scene",str(index)]
        record_command(OUT,["env",*[f"{k}={v}" for k,v in extra.items()],*argv])
        with (DEST / "logs" / f"{ident}-{phase}.log").open("a") as log:
            subprocess.run(argv,cwd=ROOT,env=os.environ|extra,stdout=log,stderr=subprocess.STDOUT,check=True)

    with ThreadPoolExecutor(max_workers=2) as ex:
        list(ex.map(run,range(len(manifest["scenes"]))))


def batch(value, device):
    return torch.as_tensor(value,dtype=torch.float32,device=device).unsqueeze(0)


def image(path, device, crop=None):
    return batch(_load_rgb(path,crop),device)


def choice(values):
    return max((str(c) for c in COMMANDS),key=values.__getitem__)


@torch.no_grad()
def decide(device):
    manifest=read_frozen()
    if (DEST / "audit/attempts").exists():
        raise ValueError("A branch already attempted before choice sealing")
    reserve(DEST / "decisions-issued.json")
    result={}
    for scene in manifest["scenes"]:
        ident=scene["scene_id"]
        path=DEST / "starts" / ident
        verify(path,read(path / "receipt.json"))
        ws=image(path / "start-workspace.png",device,PICKUP_WS_CROP_FRAC)
        wr=image(path / "start-wrist.png",device,WRIST_START_CROP_FRAC)
        nest=image(path / "prepickup-nest-crop.png",device)
        with np.load(path / "encoders.npz",allow_pickle=False) as a:
            q,t=(batch(a[k],device) for k in ("q_start","tip_start"))
        goal=batch(GOAL,device)
        seed_rows={}
        for seed in SEEDS:
            source,original=load_head(seed,"original",device)
            _,repair=load_head(seed,"vq",device)
            base,adapter=source["base_model"],source["adapter"]
            z0=base.encode_start(ws,wr,q,t)
            branches={}
            for offset in COMMANDS:
                cmd=batch([offset/GRASP_SCALE_MM],device)
                prediction=base.rollout(z0,cmd,goal)
                grip=adapter.rollout(ws,wr,q,z0,prediction["z_lift"],cmd,goal)["c_arr_hat"]
                lift,arrive=(float(prediction[key].sigmoid().item()) for key in ("logit_lift","logit_arr"))
                seat={arm:float(head(grip,nest).sigmoid().item()) for arm,head in (("original",original),("vq",repair))}
                branches[str(offset)]=dict(lift=lift,arrival=arrive,seat=seat,
                                            weighted={arm:p*lift*arrive for arm,p in seat.items()})
            seed_rows[str(seed)]=dict(branches=branches,choices={
                arm:choice({c:row["weighted"][arm] for c,row in branches.items()}) for arm in ("original","vq")})
        result[ident]=dict(start_receipt_sha256=digest(path / "receipt.json"),seeds=seed_rows)
    write(DEST / "decisions.json",result)
    names=["decisions.json","decisions-issued.json","freeze.json"]+[
        f"starts/{j['scene_id']}/receipt.json" for j in manifest["scenes"]]
    write(DEST / "decisions.sha256.json",seal(DEST,names))


def checked_receipts():
    manifest=read_frozen()
    verify(DEST,read(DEST / "decisions.sha256.json"))
    for scene in manifest["scenes"]:
        for tid in scene["branches"].values():
            verify(DEST,read(DEST / "audit/attempts" / tid / "receipt.json")["files_sha256"])
    return manifest


def review():
    checked_receipts()
    pool_review.stage(DEST)
    panels=[str(path.relative_to(DEST)) for path in sorted((DEST / "scoring/blind-review").glob("panel-*.png"))]
    write(DEST / "terminal-input.sha256.json",seal(DEST,panels+["scoring/blind-review-key.json"]))


@torch.no_grad()
def score(device):
    manifest=checked_receipts()
    verify(DEST,read(DEST / "terminal-input.sha256.json"))
    reserve(DEST / "scoring-issued.json")
    pool_review.publish(DEST,terminal_paths(DEST))
    decisions=read(DEST / "decisions.json")
    combined={}
    for scene in manifest["scenes"]:
        ident=scene["scene_id"]
        branches={}
        for c,tid in scene["branches"].items():
            trial=DEST / "trials" / tid
            branches[c]=dict(trial_id=tid,label=read(trial / "labels.json")["visual_seat"],
                             **read(DEST / "audit/trials" / tid / "outcomes.json"))
        combined[ident]=dict(scene,branches_scored=branches,seeds={})
    for seed in SEEDS:
        source,repair=load_head(seed,"vq",device)
        for ident,scene in combined.items():
            nest=image(DEST / "starts" / ident / "prepickup-nest-crop.png",device)
            fixture=repair.fixture(nest)
            outcomes=scene["branches_scored"]
            sealed=decisions[ident]["seeds"][str(seed)]
            rows={}
            for c,outcome in outcomes.items():
                ti=DEST / "trials" / outcome["trial_id"]
                sealed_branch=sealed["branches"][c]
                probs={"forecast":sealed_branch["seat"]["vq"]}
                with np.load(ti / "encoders.npz",allow_pickle=False) as enc:
                    if outcome["arrived"]:
                        wr=image(ti / "arrival-wrist.png",device,WRIST_HAND_CROP_FRAC)
                        c_arr=source["reader"](wr,batch(_finger_features_seq(enc["q_arrival_hist"]),device))
                        probs["observed_arrival"]=float(repair.scorer(c_arr,fixture).sigmoid().item())
                    if outcome["lifted"]:
                        wr=image(ti / "lift-wrist.png",device,WRIST_HAND_CROP_FRAC)
                        q,t=(batch(enc[key],device) for key in ("q_lift","tip_lift"))
                        c_lift=source["reader"](wr,batch(_finger_features_seq(enc["q_lift"])[0],device))
                        z_lift=source["base_model"].encode_lift(wr,q,t)
                        pred=source["adapter"].carry_from_lift_code(c_lift,z_lift,batch(GOAL,device))
                        probs["observed_lift_imagined_carry"]=float(repair.scorer(pred,fixture).sigmoid().item())
                weight=sealed_branch["lift"]*sealed_branch["arrival"]
                rows[c]={"seat":probs,"weighted":{key:p*weight for key,p in probs.items()}}
            ranking={}
            for mode in ("seat","weighted"):
                ranking[mode]={}
                for point in ("forecast","observed_arrival","observed_lift_imagined_carry"):
                    if all(point in row[mode] for row in rows.values()):
                        values={c:row[mode][point] for c,row in rows.items()}
                        ranking[mode][point]=sorted(values,key=values.__getitem__,reverse=True)
            original,repaired=(sealed["choices"][arm] for arm in ("original","vq"))
            observed=ranking["weighted"].get("observed_arrival")
            if ranking["weighted"]["forecast"][0] != repaired:
                raise ValueError("Diagnostic forecast weighting differs from the sealed choice")
            scene["seeds"][str(seed)]=dict(scores=rows,rankings=ranking,sealed_choices=sealed["choices"],
                                           original_label=outcomes[original]["label"], repair_label=outcomes[repaired]["label"],
                                           forecast_attributed_loss=(bool(observed)
                                               and outcomes[observed[0]]["label"]=="seated"
                                               and outcomes[repaired]["label"]=="missed"))
    counts={}
    for seed in SEEDS:
        values=[scene["seeds"][str(seed)] for scene in combined.values()]
        a=[val["original_label"]=="seated" for val in values]
        b=[val["repair_label"]=="seated" for val in values]
        counts[str(seed)]=dict(original=sum(a), repair=sum(b), gains=sum(y and not x for x,y in zip(a,b,strict=True)),
                               losses=sum(x and not y for x,y in zip(a,b,strict=True)),
                               forecast_attributed_losses=sum(v["forecast_attributed_loss"] for v in values),
                               selected_plus32=sum(v["sealed_choices"]["vq"]=="32" for v in values))
    constants={str(c):{label:sum(s["branches_scored"][str(c)]["label"]==label for s in combined.values())
                       for label in ("seated","missed","unknown")} for c in COMMANDS}
    achievable=sum(any(branch["label"]=="seated" for branch in scene["branches_scored"].values())
                   for scene in combined.values())
    plus32_unique=sum(scene["branches_scored"]["32"]["label"]=="seated" and
                      all(scene["branches_scored"][c]["label"]!="seated" for c in ("-12","12"))
                      for scene in combined.values())
    write(OUT / "results/prepickup.json",dict(scenes=combined,constants=constants,best_executed=achievable,
                                              no_successful_branch=12-achievable,seeds=counts,
                                              plus32_unique_successes=plus32_unique))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("init","capture","decide","execute","review","score"))
    parser.add_argument("--scene",type=int)
    parser.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    args=parser.parse_args()
    if args.scene is not None:
        try:
            one(args.phase,args.scene)
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    record_command(OUT,[PYTHON,"-m","training.known_geometry_vq.pickup",*sys.argv[1:]])
    torch.set_num_threads(1)
    if args.phase=="init":
        init()
    elif args.phase in ("capture","execute"):
        launch(args.phase)
    elif args.phase=="decide":
        decide(torch.device(args.device))
    elif args.phase=="review":
        review()
    else:
        score(torch.device(args.device))
