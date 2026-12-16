"""One fit budget, no evaluation path. A completion file seals all models before readout."""
from collections import defaultdict
import time
import io
import sys
import numpy as np
import torch
from torch.nn import functional as F
from training.revision_v2.policy import models
from training.revision_v21 import effects,rollout
from training.revision_v21.relabel import fingerprint
from training.world_model.models_v2 import PandaFK
from . import sources as d
from .sources import data,check,publish,digest,load,Lineage,allow_fit
from .responses import Response


def validate(parts,expected,j):
    check(j in (0,1) and parts and len({s.record.slot for s in parts})==len(parts) and
          all(s.skill==j and s.draw in d.FIT and expected.get(s.record.slot)==(s.record,s.draw)
              for s in parts) and set(s.draw for s in parts)==set(d.FIT),'Unregistered fit record')
    allow_fit([s.record for s in parts],'A_fit')


def balanced(parts):
    groups=defaultdict(list)
    for s in parts:groups[s.record.parent].append(s)
    def concat(field):
        return torch.cat([s.data[field] for s in parts])
    mass=torch.cat([torch.full((len(s),),1./(len(s)*len(groups[s.record.parent])),dtype=torch.float64)
                    for s in parts])
    return groups,(concat('history'),concat('previous'),concat('issued'),concat('post'),mass)


def train(actor,parts,expected,c,seed,blind):
    j=actor.skill
    validate(parts,expected,j)
    check(seed in c['seeds'] and not actor.training and not any(p.requires_grad for p in actor.parameters()),
          'Actor update or wrong seed')
    groups,identification=balanced(parts)
    rng=np.random.default_rng(seed+1000*j)
    torch.manual_seed(seed+1000*j)
    model=Response(j,blind)
    initial=fingerprint(model)
    model.initialize(*identification,c['ridge'],c['robust_iterations'])
    fk=PandaFK()
    opt=torch.optim.AdamW(model.parameters(),lr=c['lr'])
    stats=[]
    batches=[]
    pool={k:i for i,k in enumerate(sorted(s.record.slot for s in parts))}
    for i in range(c['budget']['updates_per_fit']):
        h=1+i%3
        choices=[]
        for parent in sorted(groups):
            group=groups[parent]
            for _ in range(c['budget']['per_parent']):
                s=group[int(rng.integers(len(group)))]
                choices.append((s,int(rng.integers(len(s)-h+1))))
        batches.append([(pool[s.record.slot],start) for s,start in choices])
        w=data.windows(actor,choices,h)
        opt.zero_grad(set_to_none=True)
        terms,counts=effects.objective([actor],fk,model,w,i%2==0)
        # A separate factual query. Never pair a free-decoded alternative with this target.
        dq=model(w.initial,w.issued[:,0])[0]
        scale=dq.new_tensor([3e-5]*7+[1e-5]*2)
        precision=F.smooth_l1_loss((dq-(w.q[:,0]-w.initial.q))/scale,torch.zeros_like(dq))
        loss=sum(terms.values())+precision
        check(torch.isfinite(loss),'Nonfinite fit')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if i in (0,1,2,c['budget']['updates_per_fit']-1):
            stats.append(dict(update=i+1,window=h,recorded=i%2==0,prefix=counts['prefix'],
                              total=float(loss.detach()),precision=float(precision.detach())))
    return model.eval().requires_grad_(False),dict(initial=initial,samples=digest(d.serial(batches)),trace=stats)


def run():
    torch.set_num_threads(1)
    a=d.auth()
    c=d.cfg()
    check(not any(x.exists() for x in (d.LOCK,d.INDEX,d.CACHE,d.RESULT)),'No refit after seal')
    actors=models(d.roles.ACTOR,device='cpu')[:2]
    expected={r['lineage']['slot']:(Lineage(**r['lineage']),r['draw']) for r in a['fit']}
    output={}
    for j,actor in enumerate(actors):
        before=fingerprint(actor)
        parts=data.segments(d.old.verify_enrollment(),d.FIT,j)
        validate(parts,expected,j)
        check({s.record.slot for s in parts}=={slot for slot in expected if
                 load(d.old.PACKETS)['rows'][slot]['lengths'][j]},'Lost training trajectory')
        for seed in c['seeds']:
            for name in ('corrected','masked'):
                key=f'{j}-{seed}-{name}'
                file=d.WEIGHTS/(key+'.pt')
                note=file.with_suffix('.json')
                if not note.exists():
                    model,extras=train(actor,parts,expected,c,seed,name=='masked')
                    check(fingerprint(actor)==before,'Frozen actor changed')
                    buf=io.BytesIO()
                    torch.save(model.state_dict(),buf)
                    if not file.exists():publish(file,buf.getvalue())
                    check(digest(file)==digest(buf.getvalue()),'Unbound weights')
                    publish(note,dict(**extras,arm=name,skill=j,seed=seed,authority=digest(d.AUTH),sha=digest(file),
                         model=fingerprint(model),actor=before,episodes=len(parts),ticks=sum(map(len,parts))))
                row=load(note)
                check(row['authority']==digest(d.AUTH) and row['sha']==digest(file) and row['actor']==before
                      and (row['arm'],row['seed'],row['skill'])==(name,seed,j),'Invalid resume')
                output[key]=row
                print('Sealed',key,row['episodes'],flush=True)
            ref,other=[output[f'{j}-{seed}-{k}'] for k in ('corrected','masked')]
            check(all(ref[k]==other[k] for k in ('initial','samples','actor','episodes','ticks')),'Unpaired comparison')
    check(len(output)==c['budget']['neural_fits'],'Fit budget')
    publish(d.LOCK,dict(time=time.time_ns(),authority=digest(d.AUTH),models=output,
                        live=False,external=False,promotion=False))


if __name__=='__main__':
    check(sys.argv[1:]==['run'],'Unknown operation')
    run()
