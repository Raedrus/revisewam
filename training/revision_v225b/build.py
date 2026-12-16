"""Fit-only support for a prospective old-task release comparison."""
from collections import Counter
import time
import torch
from training.revision_v21.pools import allow_fit
from training.revision_v225 import packets,port as prior,models,learn,fit
from .common import *
from . import kernel as k


def pairs(x,y):
    return k.distance(x,y)/k.scale(y)


def training(role):
    check(role in ('A_fit','B_old_fit','route_fit'),'Fit only')
    rows=packets.get(role)
    check(all(r['role']==role for r,x in rows),'Unexpected records')
    if role!='route_fit':allow_fit([learn.line(r) for r,x in rows],role)
    return rows


def score_labels(y):
    o,w=y.tolist()
    if o==0 or (o==1 and w==0):return 0.
    if o==1 and w==1:return 1.
    return None


def stack(xs,key):
    return torch.stack([x[key] for x in xs])


def local_study(samples,obs,bank,private):
    # Descriptive training ablation only. Reader weights previously saw these groups.
    n=len(samples)
    mask=torch.tensor([[a['parent']!=b['parent'] for b in samples] for a in samples])
    visual=pairs(bank['fixture'],bank['fixture'])
    rgb=pairs(obs[0],obs[0])
    learned=pairs(private,private)
    out={}
    for kind,cost in [('hand',2.5*(rgb.square()+learned.square())),
            ('fixture',4*visual.square()),('paired',4*visual.square()+2.5*(rgb.square()+learned.square()))]:
        p=(-cost.masked_fill(~mask,torch.inf)).softmax(1)@bank['outcome']
        out[kind]=dict(brier=float((p-bank['outcome']).square().mean()),
                    correct=int(((p>=.5)==bank['outcome'].bool()).sum()),n=n)
    return out


def assemble():
    torch.set_num_threads(1)
    A=training('A_fit')
    B=training('B_old_fit')
    R=training('route_fit')
    check([len(A),len(B),len(R)]==[28,56,42] and
          len({r['parent'] for r,x in A+B+R})==11,'Fit coverage changed')
    b=[(r,x) for r,x in B if x['admitted'] and score_labels(x['target']) is not None]
    x=[v for r,v in A if v['survived']]
    check(len(x)==28 and all(set(v['menu'])=={'intent','predictions','key','input'} for v in x),
          'Unavailable hand evidence')
    ah=learn.stack([v['hand'] for v in x],'cpu')
    bh=learn.stack([v['hand'] for _,v in b],'cpu')
    inputs=[v['menu'] for v in x]
    scene=stack(inputs,'key')
    action=torch.tensor([v['chosen'] for v in x])
    check(action.bincount().tolist()==[4]*7,'Support mismatch')
    effects=[torch.stack([models.prefix(v['menu'],i).lift_summary[v['chosen']] for v in x])
             for i in range(3)]
    pa=dict(scene=scene,scene_scale=k.scale(scene),actions=action,effect=effects,
            effect_scale=[k.scale(f) for f in effects])
    V=torch.stack([v['fixture'][0] for _,v in b])
    pb=dict(fixture=V,scale=k.scale(V),outcome=torch.tensor([score_labels(v['target']) for _,v in b]))
    vr=torch.stack([z['station'][0] for _,z in R])
    baseline=dict(fixture=vr,scale=k.scale(vr),outcome=torch.tensor([v['branch']['clear'] for _,v in R]),
             intent=torch.tensor([v['chosen'] for _,v in R]))
    codes=[]
    inspection=[]
    for path in prior.production()[1]['weights']:
        weights=packets.read(path)
        reader=learn.ReaderOnly(models.frozen(models.Response,weights['response']['both']))
        code=reader(bh)
        codes.append(pairs(reader(ah),code))
        inspection.append(local_study([r for r,_ in b],bh,pb,code))
    # B has no preparation, grouping, action, intended placement or scene tag.
    data=dict(A=pa,B=pb,direct=baseline,appearance_dist=pairs(ah[0],bh[0]),code_dist=codes)
    return data,dict(reader_inspection=inspection,observed=len(b),assigned=len(B),
         holds=len(x),direct=len(R),support=action.bincount().tolist(),
         opening_and_withdrawal=int(pb['outcome'].sum()))


def build():
    lock=load(AUTH)
    check(lock['plan']==digest(PLAN) and not BUNDLE.exists() and not STORE.exists(),'Study already active')
    verify(ROOT,lock['sources'])
    fit.checkpoints()
    data,stats=assemble()
    if not MEMORY.exists():packets.save(MEMORY,data)
    else:check(packets.equal(data,packets.read(MEMORY)),'Different bank')
    publish(BUNDLE,dict(parent=digest(prior.BUNDLE),memory=digest(MEMORY),scope=digest(AUTH),
              inspection=stats,qualified=False,promoted=False,created=time.time_ns()))


if __name__=='__main__':build()
