"""Recover legal sensor measurements and replay the prior frozen readers."""
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from training.revision_stage2.predict import _arrival,load_panel
from training.revision_study.contracts import image,COMMANDS,GOALS,PICKUP_WS_CROP_FRAC,WRIST_START_CROP_FRAC
from training.revision_study.fit import named_hashes
from training.revision_encoders import features as enc
from training.revision_blueprint.discovery import wrist
from training.revision_sliding.audit import camera,no_files
from training.revision_redesign.model import Detail,norm
from .geometry import points,invert,crop,POSE,CROP
from .common import (OUT,PRIOR,POOL,ROOT,HERE,PLAN,REPORT,N,STOPS,read,table,require,load,
                    verify_sources,hashes,store)

FINGERS=("gap_mm","asymmetry_mm")


def inventory(meta):
    groups=read(POOL/"groups.json")
    sessions={}
    for split,n in (("train",8),("development",2)):
        require(len(groups[split])==n,"Session count")
        for s in groups[split]:
            require(len(s["trial_ids"])==18 and len(s["groups"])==6,"Unbalanced session")
            for t in s["trial_ids"]:
                require(t not in sessions,"Overlapping splits")
                sessions[t]=(split,s["session_id"],s["groups"])
    # Stop membership validates matched controls only. No layout or reset coordinates.
    stops={j["trial_id"]:j["stop_condition"].removeprefix("stop_")
           for s in read(POOL/"audit/jobs.json") for j in s["jobs"]}
    rows=[]
    for i,t in enumerate(meta["pickup_ids"]):
        record=read(POOL/"trials"/t/"record.json")
        split,session,gs=sessions[t]
        goal=tuple(record["carry_goal_pose"])
        cell=GOALS.index(goal)*3+COMMANDS.index(record["grasp_offset_mm"])
        require(record["trial_id"]==t and record["session_group"] in gs and
                session==meta["pickup_sessions"][i] and split==("train" if i<N else "development")
                and stops[t]==STOPS[i%3] and record["arrived_encoder"] and record["lifted_encoder"],"Lineage mismatch")
        rows.append(dict(trial=t,session=session,split=split,group=record["session_group"],
                         station=("left","right")[cell//3],command=COMMANDS[cell%3],cell=cell,stop=stops[t]))
    require(len({r["group"] for r in rows})==60 and len({(r["session"],r["cell"],r["stop"]) for r in rows})==180,
            "Incomplete matched cells")
    for i in range(0,180,3):
        require(len({(r["session"],r["group"],r["cell"]) for r in rows[i:i+3]})==1,"Broken triplet")
    return rows


def measures(folder,hand):
    raw=camera(folder/"arrival-wrist.png")
    lift=camera(folder/"lift-wrist.png")
    small=(hand.wrist.permute(1,2,0).numpy()*255).round().astype(np.uint8)
    f=hand.fingers.numpy().astype(float)*1000
    ticks=np.stack([f[:,2],f[:,0]-f[:,1]],1)
    fields={**dict(zip(FINGERS,ticks.mean(0))),**dict(zip(CROP,crop(small)))}
    fields.update({"tick_range_"+k:v for k,v in zip(FINGERS,np.ptp(ticks,axis=0))})
    fields.update({"strict_"+k:v for k,v in zip(CROP,crop(small,True))})
    for key,src,strict in (("",raw,False),("strict_",raw,True),("lift_",lift,False)):
        values,info=invert(points(src,strict)[0])
        fields.update({key+k:v for k,v in (dict(zip(POSE,values))|info).items()})
    return fields


def correlation(rows,pack):
    data=pack["archive"]
    result=[]
    for t in "AB":
        for enc_name in ("dino","hybrid"):
            for s in range(3):
                state=load(PRIOR/f"{t}/seed-{s}/{enc_name}/export.pt")
                for mode in ("coupled2","detached2"):
                    layer=Detail(2,"joint")
                    layer.load_state_dict(state["heads"][mode])
                    layer.eval().requires_grad_(False)
                    y=layer.hand(norm(data["hand"],state["scales"]["hand"]),
                                 norm(data["f"],state["scales"]["f"])).numpy()
                    for split,sl in (("train",slice(N)),("development",slice(N,None))):
                        c=data["cell"][sl].numpy()
                        z=y[sl].astype(float)
                        centered=z-np.stack([z[c==k].mean(0) for k in range(6)])[c]
                        triples=z.reshape(-1,3,2)
                        within=(triples-triples.mean(1,keepdims=True)).reshape(-1,2)
                        result.append(dict(track=t,encoder=enc_name,seed=s,arm=mode,split=split,
                           std0=z[:,0].std(),std1=z[:,1].std(),cell_correlation=np.corrcoef(centered.T)[0,1],
                           triplet_correlation=np.corrcoef(within.T)[0,1]))
    table("redundancy.csv",result)


@torch.no_grad()
def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    meta=verify_sources()
    rows=inventory(meta)
    pack=load(PRIOR/"cache.pt")
    a=pack["archive"]
    require(np.array_equal(a["cell"].numpy(),[r["cell"] for r in rows]),"Inconsistent cell order")
    ws,wr,w,f,q=[],[],[],[],[]
    for i,r in enumerate(rows):
        folder=POOL/"trials"/r["trial"]
        ws.append(image(folder/"start-workspace.png",PICKUP_WS_CROP_FRAC))
        wr.append(image(folder/"start-wrist.png",WRIST_START_CROP_FRAC))
        h=_arrival(folder)
        w.append(h.wrist)
        f.append(h.fingers)
        with np.load(folder/"encoders.npz",allow_pickle=False) as z:
            q.append(np.r_[z["q_start"],z["tip_start"]])
        r.update(measures(folder,h))
        if i%30==29:
            print("Measured",i+1,flush=True)
    ws,wr,w,f=map(torch.stack,(ws,wr,w,f))
    require(torch.equal(f,a["f"]) and np.array_equal(q,a["joints"].numpy()),"Encoder mismatch")
    panel=load_panel()
    metrics={}
    def check(name,obs,ref):
        torch.testing.assert_close(obs,ref,rtol=1e-5,atol=1e-5)
        metrics[name]=float((obs-ref).abs().max())
    for s,e in panel.items():
        with no_files():
            code=e.teacher.reader(w,f)
        check(f"v3_{s}",code,pack["hybrid"][s]["archive"])
        e.assert_frozen()
    check("rgb",torch.cat([F.avg_pool2d(x,8).flatten(1) for x in (ws,wr)],1),a["rgb"])
    enc.configure("cuda")
    net=enc.vit()
    before=named_hashes(net)
    for k,x in (("ws",ws),("wr",wr)):
        check(k,F.avg_pool2d(enc.extract(net,x)[0],4).flatten(1),a[k])
    check("arrival",wrist(net,w),a["hand"])
    require(before==named_hashes(net) and before==read(enc.OUT/"features.json")["weights"][0],"Backbone mismatch")
    correlation(rows,pack)
    table("measurements.csv",rows)
    sources=[HERE/"measure.py",HERE/"geometry.py",HERE/"common.py",PLAN,PRIOR/"cache.json",
             POOL/"data.sha256",POOL/"manifest.sha256",REPORT/"parent-v1.21.sha256",
             REPORT/"redundancy.csv",REPORT/"measurements.csv"]
    store(OUT/"measured.json",dict(files=hashes(sources),count=len(rows),max_delta=metrics,
          start_joint_ranges=np.ptp(np.stack(q),axis=0).tolist(),dino=enc.SHA))
    print(metrics)


if __name__=="__main__":
    run()
