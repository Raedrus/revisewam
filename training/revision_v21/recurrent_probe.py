"""A factual sequence check on the locked development screen, no optimizer."""
from pathlib import Path
import cv2
import numpy as np
import torch
from training.revision_v2.contracts import ROOT,check,digest,load,verify,SKILLS
from training.revision_v2.features import dino,vision
from training.revision_v2.policy import models
from training.revision_v2.actuator import event
from .contracts import REPORT,HERE,OUT,PARENT,once
from .rollout import PandaFK,pose,State21,proposal,guard
from .actors import PlaceActor21
from .roles import schedule,ROLES
from .executor import LOG
from .instrument import packets,read
from .events import OpeningMemory

PLAN=ROOT/"plans/revision-v21-recurrent.json"


def actor_bank(arm):
    base=models(PARENT)
    path=OUT/"actors"
    seal=load(path/"bundle.json")
    verify(path,seal)
    place=[]
    for name in sorted(seal):
        if name.split("-")[0]==arm:
            net=PlaceActor21(arm)
            net.load_state_dict(torch.load(path/name,map_location="cpu",weights_only=True))
            place.append(net.eval().requires_grad_(False).cuda())
    check(len(place)==3 and not any(a.memory.bidirectional for a in [*base,*place]),"Bad recurrence")
    return [[base[0]],[base[1]],place]


def tensor(x):
    return torch.tensor(np.asarray(x),dtype=torch.float32,device="cuda")


def opened(obs):
    m=OpeningMemory()
    values=[]
    for i,p in enumerate(obs):
        if i:
            m.step(p.q[-2,7:].sum(dtype=float),p.previous[7:].sum(dtype=float),p.q[-1,7:].sum(dtype=float))
        values.append(float(m.opened_once))
    return values


def sensor_features(obs,pixel,actor,net,fk):
    check(obs and obs[0].tick==obs[0].observed,"Incomplete invocation")
    frames={}
    indices=[]
    lookup={}
    for i,p in enumerate(obs):
        check(p.tick==obs[0].tick+i and p.stage==actor.skill and np.array_equal(obs[0].goal,p.goal),
              "Discontinuous packet history")
        if p.observed==p.tick:
            lookup[p.tick]=len(lookup)
            frames[p.tick]=(p.workspace,p.wrist)
        indices.append(lookup[p.observed])
    d,c=vision(net,np.asarray(list(frames.values())))
    v=actor.encode_vision(tensor(d),tensor(c))[indices]
    history=tensor([p.q for p in obs])
    prev=tensor([p.previous for p in obs])
    goal=tensor([p.goal for p in obs])
    q=history[:,-1]
    xyz=pose(fk,q)
    ctx=actor.context(tensor([pixel]),xyz[:1],goal[:1]).expand(len(obs),-1)
    vel=torch.diff(xyz,dim=0,prepend=xyz[:1])
    age=tensor([p.tick-p.observed for p in obs])
    phase=tensor([p.tick%3 for p in obs])
    args=(q,prev,xyz,vel,q-history[:,-2],age,v,ctx)
    if actor.skill==2:
        args=(*args,tensor(opened(obs)))
    return history,goal,args,phase


def decode(actors,fk,data,continuity):
    history,goal,args,phase=data
    n=len(history)
    clock=args[5].long()
    zeros=torch.zeros_like(clock)
    which=actors[0].skill
    def compute(actor):
        if continuity:
            b,_=actor.observe(*(x[None] for x in args))
            return b[0]
        b,_=actor.observe(*(x[:,None] for x in args))
        return b[:,0]
    b=torch.stack([compute(m) for m in actors],dim=1)
    s=State21(which,b,history,args[1],clock,phase.long(),args[6],args[7],goal,
           torch.zeros(n,4,dtype=torch.bool,device=goal.device),zeros,~zeros.bool(),zeros.bool(),
           torch.zeros_like(b[:,0]))
    cmd,scores,_=proposal(actors,fk,s)
    targets,codes,_,_=guard(s.q,cmd,scores,zeros)
    return targets.cpu().numpy(),codes.cpu().numpy(),b.cpu().numpy()


def compare(truth,targets,codes,b):
    n=len(b)
    raw=truth["raw"]
    expected=np.array([event(v[64:67]) for v in raw])
    delta=np.abs(np.subtract(truth["target"],targets))
    mem=raw[:,88:88+64*b.shape[1]].reshape(b.shape)
    ok=(delta<=np.array([.0001]*7+[.00002]*2)).all(1)
    return dict(n=n,match=int(ok.sum()),event=int((codes==expected).sum()),
        later_match=int(ok[1:].sum()),later_event=int((codes[1:]==expected[1:]).sum()),
        entry_match=int(ok[0]),entry_event=int(codes[0]==expected[0]),
        max_arm_rad=float(delta[:,:7].max()),max_jaw_m=float(delta[:,7:].max()),
        mean_arm_rad=float(delta[:,:7].mean()),max_hidden=float(abs(mem[:,:,:40]-b[:,:,:40]).max()))


@torch.inference_mode()
def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    screen=REPORT/"place-screen.json"
    record=load(screen)
    proof=load(REPORT/"screen-policy-replay.json")
    selected=record["decision"]["candidate"]
    check(proof["screen"]==digest(screen) and selected=="P1" and
          record["bundle"]==digest(OUT/"actors/bundle.json"),"Unsealed actor")
    actors=actor_bank(selected)
    fk=PandaFK().cuda()
    net=dino()
    rows=[]
    for r in schedule(ROLES[1]):
        if r["arm"]!=selected:
            continue
        path=OUT/"slots"/r["slot"]
        values=list(packets(path,*read(r,record["authority"])))
        log=np.fromfile(path/"motor.bin",dtype=LOG)
        check(len(log)==len(values),"Missing motor receipt")
        scores={}
        for j,k in enumerate(SKILLS):
            ids=[i for i,(p,_,_) in enumerate(values) if p.stage==j]
            if not ids:
                continue
            inputs=sensor_features([values[i][0] for i in ids],values[ids[0]][1],actors[j][0],net,fk)
            scores[k]={name:compare(log[ids],*decode(actors[j],fk,inputs,keep))
                       for name,keep in (("continuous",True),("reset",False))}
        rows.append(dict(slot=r["slot"],seal=digest(path/"seal.json"),metrics=scores))
        print("RECURRENCE",len(rows),flush=True)
    aggregate={}
    for k in SKILLS:
        aggregate[k]={}
        for method in ("continuous","reset"):
            m=[r["metrics"][k][method] for r in rows if k in r["metrics"]]
            total=sum(v["n"] for v in m)
            stats={key:sum(v[key] for v in m) for key in ("n","match","event","entry_match","entry_event",
                                                           "later_match","later_event")}
            stats.update(invocations=len(m),later_n=total-len(m),
               mean_arm_rad=sum(v["mean_arm_rad"]*v["n"] for v in m)/total)
            stats.update({key:max(v[key] for v in m) for key in ("max_arm_rad","max_jaw_m","max_hidden")})
            aggregate[k][method]=stats
    check(len(rows)==24 and sum(v["continuous"]["n"] for v in aggregate.values())==
          proof["totals"][selected]["decisions"],"Incomplete development panel")
    once(REPORT/"recurrent-probe.json",dict(arm=selected,program=digest(HERE/"recurrent_probe.py"),
         plan=digest(PLAN),screen=digest(screen),actor=record["bundle"],aggregate=aggregate,rows=rows))
    print(aggregate)


if __name__=="__main__":
    run()
