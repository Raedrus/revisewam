"""Custodian only. Replay the rack-free sensor stream before publishing minimal packets."""
import math,time,io,sys
import numpy as np
from .protocol import (RUN,PRACTICE as P,OUT,FIT,POOL,COMMANDS,ROOT,registered,archive_ids,read,
                       hashes,verify,digest,write,publish,require,ledger)
from .motor import original,execute
from .guard import no_files,camera
from .practice import geometry
from training.world_model.dataset import _load_rgb,PICKUP_WS_CROP_FRAC,WRIST_START_CROP_FRAC,WRIST_HAND_CROP_FRAC

FIELDS=("ws","wr","q","hand","fingers")


def setup(b,j):
    expected=geometry(b["jitter"],j)
    path=P/"audit/setup"/(j.get("trial",j["scene"])+".json")
    record=read(path)
    angle=expected["yaw"]
    quat=[math.cos(angle/2),0,0,math.sin(angle/2)]
    for k in ("stop","support","rear"):
        v=record[k]
        require(all(np.max(abs(np.subtract(x,expected[k])))<1e-6 for x in [v["visual"],v["physical"][:3]])
            and abs(abs(np.dot(v["physical"][3:],quat))-1)<1e-6 and
            abs(math.radians(v["angle"])-angle)<1e-6,"Static setup error")
    return path


def seal_starts():
    registered()
    require(not (P/"trials").exists() and not OUT.exists(),"Practice already started")
    loc=original()
    files=[]
    for b in read(RUN/"practice-plan.json")["blocks"]:
        j,=b["starts"]
        folder=P/"starts"/j["scene"]
        files.extend([folder/"receipt.json",setup(b,j)])
        verify(folder,read(folder/"receipt.json"))
        views=[camera(folder/f"start-{k}.png") for k in ("workspace","wrist")]
        with np.load(folder/"encoders.npz",allow_pickle=False) as z:
            q=z["q_start"]
        with no_files():
            x,d=loc.table_tab_pose(*views,q)
            require(np.isfinite(x).all() and np.isfinite(d).all(),"Unusable camera")
    write(P/"issued.sha256.json",hashes(files,P))
    print("Verified and sealed six practice starts")


def replay(motor,cfg,folder,views,q,cmd):
    rec=read(folder/"record.json")
    with np.load(folder/"encoders.npz",allow_pickle=False) as z:
        h,t=z["history"],z["targets"]
        require(np.array_equal(h[0],q) and np.array_equal(h[-4:],z["q_arrival_hist"])
                and np.array_equal(z["q_start"],q) and len(h)==len(t)+1==rec["commands"]+1,"Joint stream")
    wrist=camera(folder/"lift-wrist.png")
    boundary=[]
    i=0
    def sense():
        return None,None,h[i]
    def step(x):
        nonlocal i
        require(i<len(t) and np.array_equal(x,t[i]),"Practice command replay")
        i+=1
    def lift():
        boundary.append(i)
        return wrist,h[i]
    with no_files():
        result=execute(motor,views,q,step,sense,lift,cfg,cmd)
    require(result==rec["motor"] and result["arrived"] and result["lifted"]
            and boundary==rec["lift"] and i==len(t),"Incomplete arrival")
    return boundary[0],i-boundary[0]


def pack(start,arrival):
    with np.load(start/"encoders.npz",allow_pickle=False) as z:
        q=z["q_start"]
    with np.load(arrival/"encoders.npz",allow_pickle=False) as z:
        f=z["q_arrival_hist"][-4:,7:9]
    return (_load_rgb(start/"start-workspace.png",PICKUP_WS_CROP_FRAC),
            _load_rgb(start/"start-wrist.png",WRIST_START_CROP_FRAC),q,
            _load_rgb(arrival/"arrival-wrist.png",WRIST_HAND_CROP_FRAC),f)


def prepare():
    registered()
    require(not FIT.exists() and not OUT.exists(),"Fit or evaluation exists")
    spec=read(RUN/"practice-plan.json")
    files=[P/"issued.sha256.json",RUN/"precommit.json"]
    verify(P,read(P/"issued.sha256.json"))
    seal=digest(P/"issued.sha256.json")
    files.extend((P/"logs").glob("*"))
    logs=[read(p) for p in (P/"logs").glob("*.json")]
    require(len(logs)==12 and all(x["code"]==0 for x in logs),"Practice sessions")
    require({p.name for p in (P/"trials").iterdir()}=={j["trial"] for b in spec["blocks"] for j in b["trials"]},
            "Practice population")
    motor=original()
    counts=np.zeros(2,int)
    bank={c:[] for c in COMMANDS}
    ids={c:[] for c in COMMANDS}
    checks=ledger(POOL/"data.sha256")
    arch=read(RUN/"archive.json")
    require(arch==archive_ids(),"Archive membership")
    for j in arch:
        path=POOL/"trials"/j["id"]
        for filename in ("start-workspace.png","start-wrist.png","arrival-wrist.png","encoders.npz"):
            verify(path,{filename:checks[f'trials/{j["id"]}/{filename}']})
        bank[j["command"]].append(pack(path,path))
        ids[j["command"]].append(j["id"])
    for b in spec["blocks"]:
        log=next(r for r in logs if r["phase"]=="execute" and r["index"]==b["index"])
        previous=log["start"]
        require(previous>=(P/"issued.sha256.json").stat().st_mtime_ns,"Early practice")
        start=P/"starts"/b["starts"][0]["scene"]
        verify(start,read(start/"receipt.json"))
        views=[camera(start/f"start-{k}.png") for k in ("workspace","wrist")]
        with np.load(start/"encoders.npz") as z:
            q=z["q_start"]
        for j in b["trials"]:
            t=P/"trials"/j["trial"]
            verify(t,read(t/"receipt.json"))
            files.extend([t/"receipt.json",setup(b,j)])
            a=read(t/"attempt.json")
            end=read(t/"record.json")["end"]
            require(all(j[k]==a[k] for k in ("trial","scene","command","source")) and a["seal"]==seal and
                    previous<=a["started"]<=end<=log["end"],"Practice lineage")
            previous=end
            c=j["command"]
            counts+=replay(motor,spec["breakaway"],t,views,q,c)
            bank[c].append(pack(start,t))
            ids[c].append(j["trial"])
    for c in COMMANDS:
        require(len(bank[c])==42 and len(set(ids[c]))==42,"Missing sensor row")
        arrays={k:np.stack(v) for k,v in zip(FIELDS,zip(*bank[c]))}
        f=io.BytesIO()
        np.savez(f,**arrays)
        publish(FIT/"packets"/f"{c}.npz",f.getvalue())
    write(P/"verification.json",dict(files=hashes(files),ids=ids,grasp=int(counts[0]),carry=int(counts[1]),
                                     starts=6,arrivals=54,placements=0))
    write(FIT/"input.json",hashes((FIT/"packets").glob("*.npz"),FIT))
    print("54/54 practice arrivals. Replayed GRASP/CARRY",counts)


if __name__=="__main__":
    (seal_starts if sys.argv[1]=="seal" else prepare)()
