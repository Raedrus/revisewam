"""Frozen parameter provenance and matched sensor-substitution diagnostics."""
import numpy as np
import torch
from training.revision_v2.contracts import OUT,SKILLS,check,load,digest,serial,DEST as GOAL
from training.revision_v2.actors import SkillActor
from training.revision_v2.policy import models
from training.revision_v2.features import dino,vision,robot
from training.revision_v2.control_data import align,views
from training.revision_v2.replay import unpack
from training.revision_v2.dataset import read,RECORD
from training.revision_v2.cohorts import locked
from training.revision_v2.fit import observed_code
from training.revision_v2.targets import downstream
from .fixture import pair_indices,SEEDS,delta,validate,load_core
from .provenance import DEST


def weights():
    root=OUT/"actors"
    src=load(root/"bc04/fit.json")
    child=load(root/"bc05/fit.json")
    check(child["inputs"]==src["inputs"] and child["parent"]==digest(root/"bc04/bundle.json"),"Wrong actor parent")
    pa=models(root/"bc04","cpu")
    ch=models(root/"bc05","cpu")
    report={}
    for j,name in enumerate(SKILLS):
        torch.manual_seed(src["params"]["seed"]+j)
        init=SkillActor(j)
        def diff(a,b):
            v=dict(a.named_parameters())
            w=dict(b.named_parameters())
            return dict(tensors=len(v),changed=sum(not torch.equal(v[k],w[k]) for k in v),
                   params=sum(x.numel() for x in v.values()),
                   delta_norm=float(torch.cat([(v[k]-w[k]).flatten() for k in v]).norm()))
        log=load(root/("bc04/"+name+".json"))
        report[name]=dict(start=log[0]["train"],finish=log[-1]["train"],
                   from_init=diff(init,pa[j]),after_correction=diff(pa[j],ch[j]))
    return dict(skills=report,demos=len(src['inputs']),corrections=len(child['queries']),
        params=[src["params"],child["params"]],last=load(root/"bc05/place.json")[-1])


def tensor(x):
    return torch.as_tensor(x,dtype=torch.float32,device="cuda")


def sequence(r,actor,net):
    f=OUT/"slots"/r["slot"]
    seal=load(f/'seal.json')
    for name in ('motion.npz','images.npz','policy.bin'):
        check(digest(f/name)==seal[name],"Tampered trace")
    m=unpack(f/"motion.npz")
    lo,hi,ids,age,hist,prev=align(m,2)
    frames,idx=np.unique(ids,return_inverse=True)
    img=views(2,unpack(f/"images.npz")["crops"][frames])
    desc,spatial=[np.concatenate(a) for a in zip(*(vision(net,z[None]) for z in img))]
    q=m['q'][lo:hi]
    raw=np.fromfile(f/"policy.bin",dtype=RECORD)["values"][lo:hi]
    kinematics=[robot(t) for t in q]
    pose=np.stack([v[0] for v in kinematics])
    return dict(desc=tensor(desc)[idx],spatial=tensor(spatial)[idx],pose=tensor(pose),
       inverse=tensor(np.stack([v[2] for v in kinematics])),age=tensor(age),q=tensor(q),
       prev=tensor(prev),dq=tensor(q-hist[:,-2]),vel=tensor(np.diff(pose,axis=0,prepend=pose[:1])),
       ref=tensor(raw.copy()),slot=r["slot"])


def decode(actor,s,donor,n,swap):
    desc=s['desc'][:n].clone()
    spatial=s['spatial'][:n].clone()
    if swap:
        i=0 if swap=="rack" else 1
        desc[:,i*384:(i+1)*384]=donor['desc'][:n,i*384:(i+1)*384]
        spatial[:,i*3:(i+1)*3]=donor['spatial'][:n,i*3:(i+1)*3]
    ctx=actor.context(tensor(np.zeros((1,7))),s['pose'][:1],tensor([GOAL]))
    h=None
    parts=[]
    for t in range(n):
        if float(s["age"][t])==0:
            z=actor.encode_vision(desc[t:t+1],spatial[t:t+1])
        q,prev,xyz,vel,dq,age=[s[k][None,t:t+1] for k in ("q","prev","pose","vel","dq","age")]
        b,h=actor.observe(q,prev,xyz,vel,dq,age,z[:,None],ctx[:,None],h)
        u,event=actor.decode(b[:,0],tensor([GOAL]),s["inverse"][t:t+1])
        parts.append((u[0,0],event[0,0],b[0,0]))
    return [torch.stack(v) for v in zip(*parts)]


def compare(actor,s,donor):
    n=min(len(s['q']),len(donor['q']))
    u,event,b=decode(actor,s,donor,n,None)
    diff=float((u-s['ref'][:n,:8]).abs().max())
    check(diff==0 and torch.equal(b,s["ref"][:n,88:]) and torch.equal(event,s["ref"][:n,64:67]),"PLACE replay "+str(diff))
    report=dict(slot=s["slot"],donor=donor["slot"],n=n,max_cmd_discrepancy=diff)
    for k in ("rack","wrist"):
        v,e,w=decode(actor,s,donor,n,k)
        a=(u-v).abs()*1000
        report[k]=dict(arm_mrad=float(a[:,:7].mean()),per_jaw_mm=float(a[:,7].mean()),
          first_arm_mrad=float(a[0,:7].mean()),first_jaw_mm=float(a[0,7]),
          event_flips=int((event.argmax(1)!=e.argmax(1)).sum()),
          requested_gap_crossings=int(((u[:,7]>=.0225)!=(v[:,7]>=.0225)).sum()),
          ever_request_changed=(bool((u[:,7]>=.0225).any())!=bool((v[:,7]>=.0225).any())))
    return report


def channels(rows,ix):
    d=downstream([read("archive",r) for r in rows],"cpu")
    out={}
    for seed in SEEDS:
        m,_,_=load_core(validate(seed),"cpu")
        v=m["fixture"](d["nest"])
        def result(a):
            c=observed_code(m["reader"],a)
            return m["score"](c,v,d["g"])["logits"]
        y=result(d)
        out[seed]={k:delta(y,result(dict(d,**{k:d[k][ix]}))) for k in ('hand','finger','patch')}
    return out


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    rows=[r for r in locked("archive")["rows"] if r["role"]=="B_old_valid"]
    ix=pair_indices(rows)
    out=dict(training=weights(),reader=channels(rows,ix))
    actor=models(OUT/'actors/bc05')[2]
    net=dino()
    seq=[sequence(r,actor,net) for r in rows]
    out["actor"]=[compare(actor,s,seq[j]) for s,j in zip(seq,ix,strict=True)]
    (DEST/"actor.json").write_bytes(serial(out))


if __name__=="__main__":
    main()

