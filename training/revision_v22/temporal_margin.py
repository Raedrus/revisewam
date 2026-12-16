"""First-opening likelihood on natural learned-arm motion. No action API."""
from collections import Counter
import math
import time
import sys
import numpy as np
import torch
from torch import nn
from training.revision_v2.replay import unpack
from . import learner_coverage as coverage,command_reference as reference,onset_observer as original
from .contracts import ROOT,HERE,DESIGN,OUT,check,verify,digest,load,publish,hashes

PLAN=ROOT/'plans/revision-v22-temporal-margin.json'
REPORT=coverage.REPORT
AUTH=REPORT/'temporal-authority.json'
RESULT=REPORT/'temporal-result.json'
STORE=OUT/'temporal-margin'


class TemporalMargin(nn.Module):
    """Smooth minimum over learned, non-increasing functions of observed errors."""
    def __init__(self,length):
        super().__init__()
        self.location=nn.Parameter(torch.empty(length,4).normal_(1.,.02))
        self.log_scale=nn.Parameter(torch.empty(length,4).normal_(math.log(4.),.02))

    def forward(self,x):
        penalty=self.log_scale.clamp(-2.,5.55).exp()*(x-self.location)
        return -torch.logsumexp(penalty,dim=(-2,-1))


def sources():
    rows=coverage.jobs()
    book=coverage.ledger.authorize(coverage.CYCLE,coverage.previous())
    proof=load(coverage.RESULT)
    check(proof['head']==book.head and proof['authority']==digest(coverage.AUTH) and
          proof['summary']==coverage.summarize(proof['records']) and proof['summary']['sufficient'] and
          proof['assisted'] and not proof['external'],'Missing learner-only coverage')
    seen={r['slot']:r for r in proof['records']}
    check(set(seen)==set(book.sources)=={r['slot'] for r in rows} and
          all(book.slots[k].role=='actor_rollin_fit' and r['seal']==book.sources[k].payload and
              r['group']==book.slots[k].parent for k,r in seen.items()),'Role mismatch')
    return rows,seen,book


def register():
    cfg=load(PLAN)
    check(not STORE.exists() and not RESULT.exists() and cfg['design']==digest(DESIGN)
          and cfg['models']==['current','gru','temporal'] and len(set(cfg['seeds']))==3 and
          not any(cfg[k] for k in ('live','promotion','external','confirmation')),'Unregistered experiment')
    _,_,b=sources()
    files=[PLAN,DESIGN,coverage.AUTH,coverage.RESULT,coverage.ledger.locked(coverage.CYCLE),
           reference.RESULT,HERE/'onset_observer.py',HERE/'command_reference.py',
           HERE/'release_actor.py',HERE/'temporal_margin.py',HERE/'tests/test_temporal_margin.py',
           ROOT/'training/revision_v2/features.py',ROOT/'training/revision_v2/sensors.py']
    publish(AUTH,dict(sources=hashes(files),head=b.head,created=time.time_ns(),live=False,promotion=False,
           confirmation=False,external=False,writable=dict(gru=['project','memory','head'],
                 current=['location','log_scale'],temporal=['location','log_scale'])))


def cohort():
    verify(ROOT,load(AUTH)['sources'])
    rows,meta,book=sources()
    check(book.head==load(AUTH)['head'],'Changed book')
    model=load(reference.RESULT)['reference']
    examples=[]
    excluded=[]
    for row in rows:
        k=row['slot']
        r=meta[k]
        f=coverage.STORE/k
        check(digest(f/'seal.json')==r['seal'],'Recording mismatch')
        if not r['place']:
            excluded.append(k)
            continue
        seal=load(f/'seal.json')
        verify(f,{name:seal[name] for name in ('admission.json','motion.npz')})
        m=unpack(f/'motion.npz')
        ids=np.flatnonzero(m['stage']==2)
        check(len(ids)==r['place'] and np.all(np.diff(ids)==1),'Broken invocation')
        request=np.flatnonzero(m['targets'][ids,7:].sum(1)>=.045)
        t=int(request[0]) if len(request) else None
        check(t==r['onset'] and (t is not None or coverage.complete(r)),'Unpredicted censoring')
        keep=ids if t is None else ids[:t+1]
        x=reference.observed(f,keep,m,model)
        examples.append((k,r['group'],x,t))
    check(len(examples)==93 and len(excluded)==19 and sum(e[3] is None for e in examples)==4,
          'Changed support')
    return examples,excluded,meta


def fit(net,name,arrays,held,seed,cfg):
    x,y,mask,groups=arrays
    buckets=[v for k,v in groups.items() if k!=held]
    check(len(buckets)==7 and not set(torch.cat(buckets).tolist()).intersection(groups[held].tolist()),
          'Held parent in optimizer')
    check({k.split('.')[0] for k,_ in net.named_parameters()}==set(load(AUTH)['writable'][name]),
          'Out of scope')
    params=list(net.parameters())
    optimizer=torch.optim.AdamW(params,lr=cfg['lr'],weight_decay=cfg['decay'],fused=True)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,cfg['steps'],eta_min=cfg['floor'])
    generator=torch.Generator(device=x.device).manual_seed(seed)
    for _ in range(cfg['steps']):
        ids=torch.cat([g[torch.randint(len(g),(cfg['per_group'],),device=x.device,generator=generator)]
                       for g in buckets])
        optimizer.zero_grad(set_to_none=True)
        loss=original.nll(net(x[ids]),y[ids],mask[ids])
        loss.backward()
        nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        optimizer.step()
        schedule.step()


def decision(first,event):
    if event is None:return 'quiet' if first is None else 'spurious'
    if first is None or first>event:return 'missed'
    return 'exact' if first==event else 'early'


def stats(entries):
    counts=Counter(row['kind'] for row in entries)
    return dict(n=len(entries),nll=float(np.mean([v['nll'] for v in entries])),
                **{k:counts[k] for k in ('early','exact','missed','quiet','spurious')})


def screen(metrics,groups):
    history,gru,now=[metrics[k] for k in ('temporal','gru','current')]
    n=history['early']+history['exact']+history['missed']
    check(n==89 and history['spurious']+history['quiet']==4 and len(groups)==8,'No complete decision')
    wins=sum(g['temporal']['exact']>=g['gru']['exact'] for g in groups.values())
    return dict(noninferior_parents=wins,offline_study=bool(
        2*history['exact']>=n and history['early']<=.15*n and history['spurious']<=1 and
        history['exact']>=now['exact']+10 and history['nll']<min(gru['nll'],now['nll']) and
        history['exact']>=gru['exact'] and wins>=5))


def summary(rows):
    cfg=load(PLAN)
    check(len({r['key'] for r in rows})==len(rows)==93 and
          all(r['onset'] is None or r['onset']==r['n']-1 for r in rows),'Post-event feature')
    metrics={k:stats([r[k] for r in rows]) for k in (*cfg['models'],'reverse')}
    groups={g:{k:stats([r[k] for r in rows if r['group']==g]) for k in cfg['models']}
            for g in sorted({r['group'] for r in rows})}
    seeds={k:{str(seed):stats([r['seeds'][k][str(seed)] for r in rows]) for seed in cfg['seeds']}
           for k in cfg['models']}
    return dict(metrics=metrics,groups=groups,seeds=seeds,actor=dict(Counter(r['actor'] for r in rows)),
                **screen(metrics,groups))


def evaluate(write=False):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    cfg=load(PLAN)
    examples,excluded,meta=cohort()
    rows=[dict(key=k,group=g,n=len(x),onset=t,inputs=digest(x.tobytes()),seeds={},
              actor=decision(meta[k]['learner'],t)) for k,g,x,t in examples]
    saved={}
    for arm in cfg['models']:
        arrays=original.batch(examples,cfg['history'],arm=='current')
        for fold,(held,ids) in enumerate(arrays[3].items()):
            preds=[]
            counter=[]
            for seed in cfg['seeds']:
                torch.manual_seed(seed)
                net=(original.Observer() if arm=='gru' else TemporalMargin(cfg['history'])).cuda()
                dest=STORE/arm/f'{fold}-{seed}.pt'
                if write and not dest.exists():
                    fit(net,arm,arrays,held,seed,cfg)
                    publish(dest,original.j.save_tensor({k:v.cpu() for k,v in net.state_dict().items()}))
                saved[str(dest.relative_to(STORE))]=digest(dest)
                net.load_state_dict(torch.load(dest,weights_only=True,map_location='cuda'))
                with torch.inference_mode():
                    features=arrays[0][ids]
                    preds.append(net.eval()(features).sigmoid().cpu())
                    if arm=='temporal':counter.append(net(features.flip(2)).sigmoid().cpu())
            scores=torch.stack(preds).mean(0)
            reverse=torch.stack(counter).mean(0) if counter else None
            for j,i in enumerate(ids.tolist()):
                r=rows[i]
                check(held==r['group'] and arm not in r,'Fold reuse')
                def outcome(pred):return original.outcome(pred[j,:r['n']].numpy(),r['onset'])
                r[arm]=outcome(scores)
                r['seeds'][arm]={str(seed):outcome(pred) for seed,pred in zip(cfg['seeds'],preds,strict=True)}
                if reverse is not None:r['reverse']=outcome(reverse)
            print(arm,fold,flush=True)
    return dict(records=rows,excluded=excluded,checkpoints=saved,summary=summary(rows),authority=digest(AUTH),
                actor_update=False,external=False,live=False,promotion=False,confirmation=False)


def main():
    if sys.argv[1]=='register':register()
    elif sys.argv[1]=='fit':
        check(not RESULT.exists(),'Completed')
        result=evaluate(True)
        publish(RESULT,result)
        print(result['summary']['metrics'],result['summary']['offline_study'])
    elif sys.argv[1]=='verify':check(evaluate()==load(RESULT),'Different predictions')
    else:raise ValueError('Unknown action')


if __name__=='__main__':main()
