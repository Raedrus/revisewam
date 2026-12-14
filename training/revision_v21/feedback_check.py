"""Measured-input diagnostic for recurrent feedback, clock, FK and dispatch.

Use only the actor training role. Feed each next measured packet to the
prediction software for alignment testing. This does not train D or measure
a free-running prediction. Verification uses labels from the policy log only.
"""
from collections import defaultdict
import cv2
import numpy as np
import torch
from training.revision_v2.contracts import ROOT,check,digest,load,SKILLS
from training.revision_v2.policy import models
from training.revision_v2.features import dino,vision,robot
from training.revision_v2.actuator import dispatch,event
from .roles import schedule,ROLES
from .recovery import SLOT
from .contracts import OUT,REPORT,HERE,PARENT,once
from .instrument import packets,read,LOG
from .rollout import State21,PandaFK,pose,observe,proposal,guard


def tensor(x):
    return torch.as_tensor(np.stack(x),dtype=torch.float32,device="cuda")


def tally(masks,validity):
    return {k:dict(n=int(v.sum()),matched=int((v&validity).sum())) for k,v in masks.items()}


@torch.inference_mode()
def trajectory(path,fk,actors,net,record):
    log=np.fromfile(path/"policy.bin",dtype=LOG)
    p=list(packets(path,*record))
    check(len(p)==len(log),"Incomplete policy")
    result={}
    for j,actor in enumerate(actors):
        ids=[i for i,(packet,_,_) in enumerate(p) if packet.stage==j]
        if not ids:
            continue
        check(ids==list(range(ids[0],ids[-1]+1)),"Nonconsecutive actor")
        obs=[p[i][0] for i in ids]
        fresh={v.observed:(v.workspace,v.wrist) for v in obs}
        keys=list(fresh)
        lookup={k:i for i,k in enumerate(keys)}
        desc,rgb=vision(net,np.asarray(list(fresh.values())))
        visual=actor.encode_vision(tensor(desc),tensor(rgb))[[lookup[v.observed] for v in obs]]
        n=len(ids)
        history=tensor([v.q for v in obs])
        previous=tensor([v.previous for v in obs])
        goal=tensor([v.goal for v in obs])
        age=torch.tensor([v.tick-v.observed for v in obs],device="cuda")
        phase=torch.tensor([v.tick%3 for v in obs],device="cuda")
        q=history[:,-1]
        px=tensor([p[ids[0]][1]])
        context=actor.context(px,pose(fk,q[:1]),goal[:1]).expand(n,-1).contiguous()
        z=torch.zeros(n,dtype=torch.long,device="cuda")
        flags=torch.zeros(n,4,dtype=torch.bool,device="cuda")
        actual=tensor(log["values"][ids])
        prior=torch.cat((torch.zeros_like(actual[:1,88:]),actual[:-1,88:]),0)
        # Restore the previously observed memory, never the target memory.
        state=State21(j,prior[:,None],history,previous,age,phase,visual,context,goal,flags,z,
                 ~z.bool(),z.bool(),torch.zeros_like(prior))
        from dataclasses import replace
        last=torch.cat([history[:,:-1],history[:,-2:-1]],1)
        last[0,-1]=q[0]
        state0=replace(state,history=last)
        xyz=pose(fk,q)
        vel=xyz-pose(fk,last[:,-1])
        # The first invocation uses the measured encoder difference, with a
        # zero Cartesian velocity as in the actual live controller.
        b,_=actor.observe(q[:,None],previous[:,None],xyz[:,None],vel[:,None],
                (q-history[:,-2])[:,None],age[:,None].float(),visual[:,None],context[:,None],
                hidden=prior[:,:40].contiguous()[None])
        coupled=observe([actor],fk,state0,q,previous,visual,age,flags)
        check(torch.equal(coupled[1:],b[1:]),"Not using the frozen recurrence")
        cmd,evt,_=proposal([actor],fk,replace(state,actor=b))
        targets,codes,_,_=guard(q,cmd,evt,z)
        expected=np.stack([dispatch(v.q[-1],log["values"][i,:8]) for v,i in zip(obs,ids)])
        expected_event=torch.tensor([event(log["values"][i,64:67]) for i in ids],device="cuda")
        error=(targets-tensor(expected)).abs()
        agrees=(error<=error.new_tensor([1e-4]*7+[2e-5]*2)).all(1)
        one=torch.ones_like(agrees)
        masks=dict(all=one,new=age==0,held=age>0,invocation=torch.arange(n,device="cuda")==0)
        mem=(b[:,0,:40]-actual[:,88:128]).abs()
        max_pose=float((xyz-tensor([robot(v.q[-1])[0] for v in obs])).abs().max())
        result[SKILLS[j]]=dict(commands=tally(masks,agrees),events=tally(masks,codes==expected_event),
            memory_abs_max=float(mem.max()),kinematic_abs_max=max_pose,arm_max_rad=float(error[:,:7].max()),
            jaw_max_m=float(error[:,7:].max()))
    return result


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    actors=models(PARENT)
    net=dino()
    fk=PandaFK().cuda()
    rows=[]
    auth=digest(REPORT/"actor_rollin_fit-authority.json")
    for row in schedule(ROLES[0]):
        if row["slot"]==SLOT:
            continue
        p=OUT/"slots"/row["slot"]
        stats=trajectory(p,fk,actors,net,read(row,auth))
        rows.append(dict(slot=row["slot"],seal=digest(p/"seal.json"),stats=stats))
        print("VERIFIED",len(rows),flush=True)
    totals={}
    for k in SKILLS:
        group=[r["stats"][k] for r in rows if k in r["stats"]]
        def sums(t):
            return {m:{a:sum(r[t][m][a] for r in group) for a in ("n","matched")} for m in group[0][t]}
        totals[k]=dict(commands=sums("commands"),events=sums("events"),
          maxima={a:max(r[a] for r in group) for a in ("memory_abs_max","kinematic_abs_max","arm_max_rad","jaw_max_m")})
    once(REPORT/"feedback-check.json",dict(assigned=32,partial=SLOT,role=ROLES[0],parent=digest(PARENT/"bundle.json"),
        scope="Measured-input recurrent alignment. Previous recorded memory, actual current RGB and q. Diagnostic only. No predicted joints and no success evidence.",
        source={str(p.relative_to(ROOT)):digest(p) for p in (HERE/"feedback_check.py",HERE/"rollout.py")},
        totals=totals,rows=rows))
    print(totals)


if __name__=="__main__":
    run()
