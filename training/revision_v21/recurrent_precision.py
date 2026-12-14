"""Numerical decomposition of the closed P1 PLACE recurrence probe.

Compare joint-to-pose implementations, paired vs batched DINOv2 and
sequential vs batched GRU decoding. No change to the existing tolerance.
"""
import cv2
import numpy as np
import torch
from training.revision_v2.features import robot,vision,dino
from training.revision_v2.contracts import digest,load,check
from .contracts import HERE,OUT,REPORT,once
from .roles import schedule,ROLES
from .recurrent_probe import actor_bank,decode,tensor,sensor_features,read,packets,LOG,PandaFK
from .rollout import proposal,guard,State21


def single_visual(obs,actor,net):
    v=[]
    for p in obs:
        if p.observed==p.tick:
            d,c=vision(net,np.asarray([[p.workspace,p.wrist]]))
            feature=actor.encode_vision(tensor(d),tensor(c))[0]
        v.append(feature)
    return torch.stack(v)


def live_pose(obs,pixel,actor,goal):
    xyz=tensor([robot(p.q[-1])[0] for p in obs])
    dv=torch.diff(xyz,dim=0,prepend=xyz[:1])
    context=actor.context(tensor([pixel]),xyz[:1],goal[:1]).expand(len(obs),-1)
    return xyz,dv,context


def recurrent(actors,fk,data):
    history,goal,args,phase=data
    q,prev,xyz,vel,dq,age,v,ctx,flag=args
    states=[]
    for actor in actors:
        h=None
        outputs=[]
        for i in range(len(history)):
            b,h=actor.observe(*(a[i:i+1,None] for a in args),hidden=h)
            outputs.append(b[0,0])
        states.append(torch.stack(outputs))
    b=torch.stack(states,1)
    z=torch.zeros_like(phase,dtype=torch.long)
    s=State21(2,b,history,prev,age.long(),phase.long(),v,ctx,goal,
              torch.zeros(len(history),4,dtype=torch.bool,device=q.device),z,~z.bool(),z.bool(),
              torch.zeros_like(b[:,0]))
    cmd,event,_=proposal(actors,fk,s)
    u,_,_,_=guard(q,cmd,event,z)
    return u.cpu().numpy()


def summarize(target,pred):
    err=abs(pred-target)
    jaw=err[:,7:].max(1)
    arm=err[:,:7].max(1)
    disagreement=(arm>.0001)|(jaw>.00002)
    return dict(n=len(jaw),miss=int(disagreement.sum()),
          max_jaw_um=float(jaw.max()*1.e6),max_arm_urad=float(arm.max()*1.e6),
          changed_request=int(((target[:,7:].sum(1)>=.045)!=(pred[:,7:].sum(1)>=.045)).sum()),
          ticks=np.flatnonzero(disagreement).tolist())


@torch.inference_mode()
def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    closed=load(REPORT/"recurrent-probe.json")
    screen=load(REPORT/"place-screen.json")
    actor=actor_bank(closed["arm"])[2]
    net=dino()
    fk=PandaFK().cuda()
    rows=[]
    for r in schedule(ROLES[1]):
        if r["arm"]!=closed["arm"]:
            continue
        p=OUT/"slots"/r["slot"]
        m=read(r,screen["authority"])
        samples=[z for z in packets(p,*m) if z[0].stage==2]
        if not samples:
            continue
        obs=[z[0] for z in samples]
        pixel=samples[0][1]
        history,goal,args,phase=sensor_features(obs,pixel,actor[0],net,fk)
        log=np.fromfile(p/"motor.bin",dtype=LOG)
        target=log[log["stage"]==2]["target"]
        xyz,dv,ctx=live_pose(obs,pixel,actor[0],goal)
        cam=single_visual(obs,actor[0],net)
        metrics={}
        for strict_image in (False,True):
            for strict_pose in (False,True):
                variant=list(args)
                if strict_image:
                    variant[6]=cam
                if strict_pose:
                    variant[2],variant[3],variant[7]=xyz,dv,ctx
                data=(history,goal,variant,phase)
                key=("single" if strict_image else "batch")+"_"+("cpu" if strict_pose else "gpu")
                metrics[key]=summarize(target,decode(actor,fk,data,True)[0])
                if strict_image and strict_pose:
                    metrics["single_cpu_serial"]=summarize(target,recurrent(actor,fk,data))
        rows.append(dict(slot=r["slot"],seal=digest(p/"seal.json"),metrics=metrics))
        print("NUMERIC",len(rows),flush=True)
    totals={}
    for method in rows[0]["metrics"]:
        v=[row["metrics"][method] for row in rows]
        totals[method]={k:sum(a[k] for a in v) for k in ("n","miss","changed_request")}
        totals[method].update({k:max(a[k] for a in v) for k in ("max_jaw_um","max_arm_urad")})
    check(totals["batch_gpu"]["n"]==closed["aggregate"]["place"]["continuous"]["n"],"Coverage change")
    once(REPORT/"recurrent-precision.json",dict(prior=digest(REPORT/"recurrent-probe.json"),
        code=digest(HERE/"recurrent_precision.py"),rows=rows,totals=totals))
    print(totals)


if __name__=="__main__":
    run()
