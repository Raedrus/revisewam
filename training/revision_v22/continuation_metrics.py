"""Per-prefix observations only. Never translate a hypothetical command to a seating score."""
import numpy as np
import torch
from . import continuation_data as states,coord_data as data
from .contracts import check


def first(mask):
    at=np.flatnonzero(mask)
    return int(at[0]) if len(at) else None


def measure(a,e,phase,opened,z,teacher,j):
    check(a.shape==teacher.shape==(len(phase),8) and e.shape==(len(a),3) and
          all(np.isfinite(x).all() for x in (a,e,z,teacher,j)),'Malformed scores')
    code=2-np.argmax(e[:,::-1],1)
    stop=first(code!=0)
    opening=first(opened)
    release=first(a[:,7]>=.0225)
    pause=(phase==states.WAIT)
    withdraw=np.flatnonzero(phase==states.WITHDRAW)[:9]
    post=opened & (phase!=states.ABORT)
    def vertical(cmd):return 1000.*np.sum(cmd[:,:7]*j[:,2],axis=-1)
    actual=vertical(a)
    ideal=vertical(teacher)
    ok=bool(len(withdraw) and (stop is None or stop>=withdraw[0]) and
            ideal[withdraw].mean()>0 and actual[withdraw].mean()>.5*ideal[withdraw].mean())
    return dict(n=len(a),opening=opening,request=release,stop=stop,code=int(code[stop]) if stop is not None else None,
          premature=bool(stop is not None and (opening is None or stop<opening)),
          requests=bool(opening is not None and release is not None and release<=opening),
          finish=bool(stop is not None and opening is not None and stop>=opening and
                      code[stop]==1 and z[stop]>=.09),
          finish_z=float(z[stop]) if stop is not None and code[stop]==1 else None,
          wait_n=int(pause.sum()),wait_error=float(abs(actual[pause]-ideal[pause]).mean()) if pause.any() else None,
          withdraw_n=len(withdraw),withdraw=ok,
          proposed_up=float(actual[withdraw].mean()) if len(withdraw) else None,
          reference_up=float(ideal[withdraw].mean()) if len(withdraw) else None,
          post=int(post.sum()),reclosed=int((post&(a[:,7]<.0225)).sum()))


@torch.no_grad()
def score(models,cache,group):
    records={}
    x=cache.x
    for s in cache.segments:
        if group is not None and s.parent!=group:continue
        ix=slice(s.begin,s.end)
        predictions=[data.predict(net,x,i,ix) for i,net in enumerate(models)]
        a,e=[torch.stack([piece[k][:,0] for piece in predictions],0).mean(0).cpu().numpy() for k in (0,1)]
        phase,opened,z,chunk,j=[x[k][ix].cpu().numpy() for k in ('phase','opened','z','chunk','j')]
        records[s.key]=measure(a,e,phase,opened,z,chunk[:,0],j)
    return records


def stats(rows,mode,arm):
    chosen=[r for r in rows if r['condition']==arm and r['clear']]
    check(chosen and all(r['present'] for r in chosen),'No informative continuations')
    v=[r[mode] for r in chosen]
    check(all(x['opening'] is not None and x['wait_error'] is not None and
          x['withdraw_n']>0 for x in v),'Missing pre/post release state')
    groups=sorted({r['parent'] for r in chosen})
    check(len(groups)==4,'Lost reset parent')
    errors={g:float(np.mean([r[mode]['wait_error'] for r in chosen if r['parent']==g])) for g in groups}
    return dict(n=len(v),**{key:sum(r[key] for r in v) for key in
            ('premature','requests','finish','post','reclosed','withdraw')},
            per_parent=errors,waiting_error_mm=float(np.mean(list(errors.values()))))


def summary(rows,teacher,refit=False):
    groups={r['parent'] for r in rows}
    check(len(groups)==4 and len({r['slot'] for r in rows})==len(rows)==112,'Incomplete folds')
    modes=('frozen','paired') if refit else ('frozen','prompt_only','paired')
    check(set(teacher)==({'all'} if refit else groups) and
          all(set(v)==set(modes[1:]) for v in teacher.values()),'Omitted training check')
    for r in rows:
        for mode in modes:
            check((mode in r)==r['present'],'Missing score')
    table={k:{arm:stats(rows,k,arm) for arm in ('prompt','delayed')} for k in modes}
    a=table['frozen']['delayed']
    b=table['paired']['delayed']
    criteria=dict(demonstrations=all(v['paired']['passed'] for v in teacher.values()),
          better_than_frozen=b['waiting_error_mm']<a['waiting_error_mm'],
          parents=sum(b['per_parent'][k]<w for k,w in a['per_parent'].items())>=3,
          withdrawal=b['withdraw']*10>=b['n']*9)
    if not refit:
        criteria['better_than_prompt']=b['waiting_error_mm']<table['prompt_only']['delayed']['waiting_error_mm']
    for arm,v in table['paired'].items():
        criteria.update({arm+'_'+k:value for k,value in dict(
            requests=10*v['requests']>=9*v['n'],finish=10*v['finish']>=9*v['n'],
            no_early_stop=v['premature']==0,sustained=v['post']>0 and 100*v['reclosed']<=v['post']).items()})
    return dict(stats=table,criteria=criteria,passed=all(criteria.values()))
