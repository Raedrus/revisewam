"""For each practice parent, compute what a model fitted without it would request."""
from collections import Counter
import sys
import time
import numpy as np
import cv2
import torch
from training.revision_v2.replay import unpack,camera
from training.revision_v2.features import robot
from training.revision_v2.policy import models,tensor
from training.revision_v2.contracts import DEST
from training.revision_v21 import opening,executor
from . import carry_range as t,carry_range_fit as fit,carry_range_model as proposal,carry_range_forecast as fc
from . import identified,carry_range_audit as audit
from .contracts import check,digest,verify,hashes,load,HERE,ROOT,DESIGN,publish

PLAN=ROOT/'plans/revision-v22-carry-choice.json'
AUTH=t.REPORT/'choice-authority.json'
RESULT=t.REPORT/'choice.json'
ARMS=(*proposal.CONTROLS,'previous')


def register():
    cfg=load(PLAN)
    check(cfg['design']==digest(DESIGN) and tuple(cfg['arms'])==ARMS and cfg['role']=='actor_rollin_fit' and
          not any(cfg[k] for k in ('external','live','confirmation','promotion')),'Wrong scope')
    doc=load(fit.RESULT)
    check(doc['trained'] and doc['stats']['eligible'] and digest(fit.MODEL)==doc['model']
          and fit.ensure_gate(load(t.RESULT)),'Unqualified fit')
    files=[PLAN,DESIGN,t.AUTH,t.SCHEDULE,t.RESULT,audit.LOCK,fit.AUTH,fit.PLAN,fit.RESULT,fit.MODEL,fc.LOCK,
           fc.RESULT,HERE/'carry_choice.py',HERE/'tests/test_carry_choice.py',HERE/'carry_range_model.py',
           HERE/'carry_range_fit.py',HERE/'identified.py',HERE/'carry_adapter.py',HERE/'motor.py',
           t.roll.calibrate.RESULT,t.roll.WEIGHTS]
    publish(AUTH,dict(sources=hashes(files),time_ns=time.time_ns(),live=False,external=False,retrospective=True))


def cross_fit(data,held,prior):
    x,z,u,y,parents,sources=data
    mask=parents!=held
    check(len(set(parents[mask]))==17 and set(sources[~mask])=={'actor_rollin_fit'} and
          len(set(parents[mask & (sources=='actor_rollin_fit')]))==5,'Child leakage or wrong fold')
    x,z,u,y,parents=[a[mask] for a in (x,z,u,y,parents)]
    b,ok=fit.fit_block(x,z,u,y,parents)
    check(ok,'Unstable response')
    const=proposal.inverse(b[-2:,:2].T,y[(u==0).all(1),:2].mean(0))
    return dict(original=prior['coefficient'],original_support=prior['support'],radius=prior['radius'],
                coefficient=b.tolist(),endpoint=prior['endpoint'],constant=const.tolist(),
                delta=load(opening.FIT)['delta_mm']['arrival'],commands=u.tolist(),support=x.tolist(),
                block=np.unique(parents,return_inverse=True)[1].tolist())


def options(model,old,w,s,h):
    base=t.reference(w)
    if not executor.lift_ok(h[-1]) or not np.isfinite(base) or abs(base)>12:
        return dict(reason='invalid_lift_or_range')
    result=identified.prediction(old,w,s,h,'both')
    if 'reason' in result:return dict(reason=result['reason'])
    lookup={a:proposal.predict(model,w,s,h,a) for a in proposal.CONTROLS}
    lookup['previous']=result
    for a,p in lookup.items():
        if 'reason' in p:continue
        extra=np.array(p['extra'],np.float32).astype(float)
        if abs(base+extra[0])>12:
            check(a=='previous','Projection outside total guard')
            lookup[a]=dict(reason='range_stop')
        else:
            check(abs(extra[0])<=10. and abs(extra[1])<=8.,'Unbounded intervention')
            p['extra']=extra.tolist()
    return dict(zero=result['prediction'],arms=lookup)


@torch.inference_mode()
def first_action(decoder,raw,q,extra):
    belief=tensor(raw[88:152].copy())[None]
    pinv=tensor(robot(q)[2])[None]
    decoder.set_goal(*extra)
    chunk,evt=decoder.decode(belief,tensor(np.array(DEST,np.float32))[None],pinv)
    out=torch.cat([chunk.ravel(),evt.ravel(),belief.ravel()]).cpu().numpy()
    u,code,why,_,override=executor.guarded(q,out,1,'P1',0)
    check(not override and np.isfinite(u).all(),'Forbidden intervention')
    return out,u,code,why


def screen(item,decoder,gain,budget):
    f=t.STORE/item['slot']
    verify(f,load(f/'seal.json'))
    check(digest(f/'seal.json')==item['seal'],'Wrong practice source')
    m=unpack(f/'motion.npz')
    tick=load(f/'outcome.json')['boundaries'].get('lift')
    if tick is None:return dict(reason='missing_lift')
    h=m['q'][tick-4:tick+1]
    w,s=camera(f/'lift-wrist.png'),camera(f/'lift-workspace.png')
    folded,old=decoder[:2]
    spec=options(folded,old,w,s,h)
    if 'reason' in spec:return spec
    call=np.fromfile(f/'motor.bin',executor.LOG)[tick]
    check(call['stage']==1,'Unverified CARRY entry')
    actor=decoder[2]
    raw,actual,_,_=first_action(actor,call['raw'],h[-1],item['extra'])
    check(np.array_equal(raw,call['raw'][:152]) and np.array_equal(actual,call['target']),'Decoder mismatch')
    _,origin,_,_=first_action(actor,raw,h[-1],(0.,0.))
    for k,p in spec['arms'].items():
        if 'reason' in p:continue
        u=p['extra']
        _,applied,code,why=first_action(actor,raw,h[-1],u)
        expected=np.asarray(spec['zero'])+gain@u
        p.update(x=float(expected[0]),pitch=float(expected[1]),possible=bool(abs(expected[0])<=budget and code!=2),
                 first_change_rad=float(abs(applied[:7]-origin[:7]).max()),first_guard=int(why))
    return spec


def reduce(rows):
    check(len(rows)==len({r['slot'] for r in rows})==96,'Missing opportunities')
    def option(r,a):return r.get('arms',{}).get(a,{})
    def possible(r,a):return option(r,a).get('possible',False)
    def counts(part,a):
        scored=[option(r,a) for r in part if 'x' in option(r,a)]
        def med(k):return float(np.median([abs(q[k]) for q in scored])) if scored else None
        return dict(assigned=len(part),requests=len(scored),possible=sum(possible(r,a) for r in part),
            median_abs_x_mm=med('x'),median_abs_pitch_deg=med('pitch'),
            changed=sum(p['first_change_rad']>1.e-6 for p in scored),
            clipped=sum(bool(p['first_guard']&3) for p in scored),
            constrained=sum(p.get('constrained',False) for p in scored))
    totals={a:counts(rows,a) for a in ARMS}
    per_goal={f'{x}_{z}':{a:counts([r for r in rows if r['goal']==[x,z]],a) for a in ARMS} for x,z in t.GOALS}
    gains=[r for r in rows if r['goal']==[32,13] and possible(r,'both') and not possible(r,'previous')]
    losses=[r for r in rows if r['goal']!=[32,13] and not possible(r,'both') and possible(r,'previous')]
    primary=per_goal['32_13']
    ok=primary['both']['possible']>primary['previous']['possible'] and len({r['layout'] for r in gains})==2 and not losses
    return dict(totals=totals,by_goal=per_goal,low_gains=len(gains),other_losses=len(losses),
           gain_parents=len({r['group'] for r in gains}),gain_layouts=dict(Counter(r['layout'] for r in gains)),
           necessary_screen=ok,unavailable=dict(Counter(r['reason'] for r in rows if 'reason' in r)))


def assess():
    verify(ROOT,load(AUTH)['sources'])
    verify(ROOT,load(fit.AUTH)['sources'])
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    records=load(t.RESULT)
    data=fit.examples(records)
    prior=load(t.roll.WEIGHTS)
    gain=np.asarray(prior['coefficient'])[-2:].T
    budget=10.-min(v['radius'] for v in load(t.roll.calibrate.RESULT)['radius'].values() if v['eligible'])
    actor=audit.CarryGoal(models(opening.folder('arrival'))[1])
    out=[]
    for group in sorted({r['group'] for r in records['records']}):
        fold=cross_fit(data,group,prior)
        for r in records['records']:
            if r['group']!=group:continue
            res=screen(r,(fold,prior,actor),gain,budget)
            out.append(dict(res,slot=r['slot'],goal=r['goal'],layout=r['layout'],group=r['group']))
        print('CROSS-FITTED',len(out),flush=True)
    return dict(rows=out,summary=reduce(out),authority=digest(AUTH),budget_mm=budget,
                external=False,live=False,confirmation=False,promotion=False,task_credit=False)


if __name__=='__main__':
    if sys.argv[1:]==['register']:register()
    elif sys.argv[1:]==['assess']:publish(RESULT,assess())
    elif sys.argv[1:]==['verify']:check(assess()==load(RESULT),'Different model requests')
    else:raise ValueError('Wrong operation')
