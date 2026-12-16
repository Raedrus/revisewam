"""Verify real closed-loop histories, then export one bounded hand-feedback record per attempt."""
from contextlib import ExitStack
import sys,time
import numpy as np
import torch
from training.revision_v2.rgb import read_native
from training.revision_v2.replay import unpack
from training.revision_v21.journal import consumed
from training.revision_v22 import journal
from training.revision_v22.contracts import Observation22
from training.revision_v22.clearance_replay import written
from training.revision_v22.controller import bounded
from training.revision_v22.entry_audit import compatible
from .common import *
from . import live,stream as t,models,packets,learn,fit,revision,port,audit


def replay(cycle,r,model):
    k=r['slot']
    f=t.directory(cycle)/k
    check(consumed(f,r,digest(t.auth(cycle))),'Missing stream attempt')
    m=unpack(f/'motion.npz')
    info=load(f/'outcome.json')
    check(info['role']==r['role'] and info['bundle']==model.identity and not info['assistance']
          and not info['cuts'],'One ordinary attempt per trial')
    u=written(f,m)
    n=int((m['stage']!=3).sum())
    log=iter(journal.read(f/'decisions.jsonl',model.identity,info['head']))
    def take(kind,tick):
        y=next(log)
        check((y['kind'],y['tick'])==(kind,tick),'Different sequence')
        return y['data']
    q=np.vstack([m['initial'][:-1],m['q']])
    prev=np.vstack([m['rest'],u])
    ticks=m['frames'].tolist()
    frames=read_native(f,ticks)
    counter=severe=0
    first=None
    model.start('world')
    for i in range(n+1):
        if i in ticks:current,ws,wr=next(frames)
        o=Observation22(ws,wr,q[i:i+5],prev[i],i,current)
        d=take('decision',i)
        check(serial(model.decide(o,prev[i] if i else None))==serial(d),'Decision replay failed')
        if i==0:first=d
        j=live.selected(d,o)
        if j is None:
            check(i==n,'Early stop')
            break
        if not d['resume']:severe=0
        a=take('proposal',i)
        counter+=1
        check(serial(model.decode(digest(serial(d))))==serial(a),'Changed proposal')
        target,guard=bounded(m['q'][i],np.array(a['raw'],np.float32),severe)
        severe=guard['severe']
        check(guard==a['guard'] and np.array_equal(target,a['target']),'Changed bound')
        if guard['veto']:
            check(i==n,'Dropped rejection')
            break
        check(i<n and j==m['stage'][i] and np.array_equal(target,u[i]) and
              take('applied',i)==dict(target=u[i].tolist(),q=m['q'][i+1].tolist()),'Command changed')
    for _ in frames:pass
    check(next(log,None) is None and ((len(u)==n+45 and np.all(u[n:]==u[n-1]) and info['status']=='withdrawn')
         or (n==len(u) and info['status']!='withdrawn')),'Wrong terminal history')
    outcome=audit.events(m,info,'u')
    return dict(slot=k,seal=digest(f/'seal.json'),first=digest(serial(first)),calls=counter,writes=len(u),
        measured=outcome.A.value is True,clear=bool(outcome.O.value and outcome.W.value),exit=info['status'])


def perform(cycle):
    book=t.book(cycle)
    roster=t.jobs(cycle)
    rows=[]
    with ExitStack() as stack:
        bank=t.clients(stack,cycle)
        for i,r in enumerate(roster):
            row=replay(cycle,r,bank[r['arm']])
            check(book.sources[r['slot']].payload==row['seal'],'Unbound trajectory')
            rows.append(row)
            print('REPLAY',i+1,len(roster),flush=True)
    obj=dict(rows=rows,head=book.head,authority=digest(t.auth(cycle)))
    if t.reviewed(cycle).exists():check(serial(obj)==t.reviewed(cycle).read_bytes(),'Replay drift')
    else:publish(t.reviewed(cycle),obj)


def feedback(cycle):
    from training.revision_v2.features import dino
    net=dino()
    readers=[]
    for p in port.production()[1]['weights']:
        w=packets.read(p)
        reader=learn.ReaderOnly(models.frozen(models.Response,w['response']['both']))
        forecast=w['forecast']
        readers.append((reader,forecast['centres'],forecast['scale']))
    slots=t.jobs(cycle)
    book=t.book(cycle)
    proof=load(t.reviewed(cycle))
    check(proof['head']==book.head and proof['authority']==digest(t.auth(cycle)),'Detached replay')
    rows=[]
    experiences=[]
    for r,y in zip(slots,proof['rows'],strict=True):
        k=r['slot']
        f=t.directory(cycle)/k
        check(y['slot']==k and digest(f/'seal.json')==book.sources[k].payload==y['seal'],'Incomplete')
        verify(f,load(f/'seal.json'))
        info=load(f/'outcome.json')
        first=journal.read(f/'decisions.jsonl',info['bundle'],info['head'])[0]['data']
        check(digest(serial(first))==y['first'],'Changed entry')
        m=unpack(f/'motion.npz')
        row=dict(y,choice=first['intent'],arm=r['arm'],draw=r['draw'],
                 reset=dict(load(f/'command.json')['local'],joints=m['q'][0].tolist()))
        if y['measured'] and first['skill']=='GRASP':
            x=packets.support_hand(net,f,m)
            a=first['selected']
            observed=[]
            forecasts=[]
            original=[]
            for (reader,centres,scale),pred in zip(readers,first['details']['grasp'],strict=True):
                hold=reader(tuple(v[None] for v in x))
                observed.append(int(torch.cdist(hold/scale,centres/scale).argmin()))
                forecasts.append(tuple(pred['distribution'][a]))
                original.append(tuple(pred.get('before',pred['distribution'])[a]))
            exp=revision.Experience(a,tuple(forecasts),tuple(observed))
            experiences.append(exp)
            row.update(measured_cells=observed,
                brier=[revision.brier(torch.tensor(p),c) for p,c in zip(forecasts,observed)],
                before=[revision.brier(torch.tensor(p),c) for p,c in zip(original,observed)])
        rows.append(row)
    return rows,experiences,[len(v[1]) for v in readers]


def adapt():
    check(not any(p.exists() for p in (t.MEMORY,t.REVISED,t.auth(t.TEST),t.assignments(t.TEST))),
          'Update must precede every evaluation trial')
    rows,experience,sizes=feedback(t.FIT)
    check(len(rows)==8 and len({r['draw'] for r in rows})==8,'Parent weighting')
    record=revision.learn(experience,sizes)
    publish(REPORT/'stream-learning.json',dict(rows=rows,fit=digest(t.reviewed(t.FIT)),
              examples=len(experience),samples=record['samples'],loo=record['loo'],active=record['active']))
    # The inference bank only sees anonymous counts on supported commands.
    publish(t.MEMORY,dict(counts=record['counts'],strength=record['strength']))
    publish(t.REVISED,dict(parent=digest(port.BUNDLE),learning=digest(REPORT/'stream-learning.json'),
                           update=digest(t.MEMORY),promotion=False,created=time.time_ns()))


def test():
    check(load(t.REVISED)['created']<load(t.auth(t.TEST))['registered'],'Exposure before update')
    rows,experience,sizes=feedback(t.TEST)
    limits=load(live.b.entry_audit.MATCH)['matching']
    pairs=[]
    for i in range(8):
        both={r['arm']:r for r in rows if r['draw']==i}
        a,b=both['parent'],both['candidate']
        pairs.append(dict(draw=i,matched=compatible(a['reset'],b['reset'],limits),
            changed=a['choice']!=b['choice'],win=b['clear'] and not a['clear'],
            loss=a['clear'] and not b['clear'],gained=None if 'brier' not in b else
                float(np.mean(b['before'])-np.mean(b['brier']))))
    result=dict(rows=rows,pairs=pairs,lock=digest(t.reviewed(t.TEST)),update=digest(t.REVISED),
                promotion=False,seat_claim=False,independent_task_verification=False)
    if t.RESULT2.exists():check(serial(result)==t.RESULT2.read_bytes(),'Changed probe')
    else:publish(t.RESULT2,result)


if __name__=='__main__':
    torch.set_num_threads(1)
    op=sys.argv[1]
    if op=='adapt':adapt()
    elif op=='test':test()
    else:perform(op)
