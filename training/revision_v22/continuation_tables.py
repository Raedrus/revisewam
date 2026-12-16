"""Read-only M2 tables. Publish all starts and label recorded-state projections separately."""
import csv
from io import StringIO
import sys
import time

import numpy as np
import torch
from . import continuation as p,continuation_fit as f,continuation_data as states
from .contracts import ROOT,HERE,check,load,digest,verify,hashes,publish

AUTH=p.REPORT/'table-protocol.json'
ACTIONS=p.REPORT/'practice.csv'
PROJECTIONS=p.REPORT/'projections.csv'
PROOF=p.REPORT/'tables.json'


def register():
    check(not p.BLIND.exists() and not p.RESULT.exists() and not f.RESULT.exists(),'Late analysis')
    files=[p.AUTH,p.SCHEDULE,p.PLAN,f.PLAN,f.AUTH,HERE/'continuation_tables.py',
           HERE/'tests/test_continuation_tables.py']
    publish(AUTH,dict(sources=hashes(files),time_ns=time.time_ns(),training=False,external=False,
        promotion=False,live=False,selection=False,
        scope='Complete roster. Teacher start and accepted motion counts. Add absolute vertical error on the first nine withdrawal rows to waiting error. Show request and event timing against the recorded handover, including missing states. No closed-loop extrapolation or model selection.'))


def encode(rows):
    stream=StringIO()
    writer=csv.DictWriter(stream,fieldnames=tuple(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def enrolled(rows,source):
    result=[]
    for slot in rows:
        k=slot['slot']
        r=source[k]
        t=r['transition']
        applied=r['written']-r['hold']
        result.append(dict(slot=k,pair=slot['pair'],parent=slot['group'],rack=slot['layout'],
            offset_mm=slot['goal'][0],height_mm=slot['goal'][1],condition=slot['condition'],
            status=r['status'],grasp=r['grasp'],carry=r['carry'],place=r['place'],
            learner_writes=applied if t is None else t,teacher_writes=0 if t is None else applied-t,
            holds=r['hold'],writes=r['written'],first_teacher_tick=t,request_after=r['request'],
            response_after=r['opened'],entry_valid=r['eligible_entry'] if t is not None else None,
            rise_mm=r['rise'],clear=r['clear'],judge=r['answer'] if r['packet'] else None,
            clear_rgb_seat=r['seat'],instructor_final=r.get('last')))
    return result


def project(a,j,goal,phase):
    check(len(a)==len(phase) and a.shape==goal.shape==(len(a),8) and
          j.shape==(len(a),6,7) and all(np.isfinite(v).all() for v in (a,j,goal)),'Malformed action')
    where=np.flatnonzero(phase!=states.PREFIX)
    t=int(where[0]) if len(where) else None
    errors=abs((1000.*np.sum(a[:,:7]*j[:,2],axis=-1))-(1000.*np.sum(goal[:,:7]*j[:,2],axis=-1)))
    indices=np.flatnonzero(phase==states.WITHDRAW)[:9]
    hold=phase==states.WAIT
    return dict(transfer=t,waiting=float(errors[hold].mean()) if hold.any() else None,
                withdrawal=float(errors[indices].mean()) if len(indices) else None)


@torch.no_grad()
def measurements(models,cache,selected,record):
    ix=slice(selected.begin,selected.end)
    x=cache.x
    parts=[f.data.predict(net,x,i,ix) for i,net in enumerate(models)]
    a,e=[torch.stack([v[k][:,0] for v in parts],0).mean(0).cpu().numpy() for k in (0,1)]
    phase,opened,z,cmd,j=[x[k][ix].cpu().numpy() for k in ('phase','opened','z','chunk','j')]
    check(f.metrics.measure(a,e,phase,opened,z,cmd[:,0],j)==record,'Changed motor estimate')
    result=project(a,j,cmd[:,0],phase)
    check(result['waiting']==record['wait_error'],'Different projection')
    return result


def fields(v,obs):
    t=obs.get('transfer')
    req=v.get('request')
    return dict(transfer_place_tick=t,request_place_tick=req,
        request_minus_transfer=None if req is None or t is None else req-t,opening_place_tick=v.get('opening'),
        stop_place_tick=v.get('stop'),stop_event=v.get('code'),premature=v.get('premature'),
        valid_finish=v.get('finish'),wait_ticks=v.get('wait_n'),wait_mae_mm=obs.get('waiting'),
        withdrawal_ticks=v.get('withdraw_n'),withdrawal_mae_mm=obs.get('withdrawal'),
        predicted_up_mm=v.get('proposed_up'),teacher_up_mm=v.get('reference_up'),
        withdrawing=v.get('withdraw'),open_ticks=v.get('post'),reclose_ticks=v.get('reclosed'))


def projections():
    result=load(f.RESULT)
    check(result['features']==digest(f.CACHE) and result['lock']==digest(f.LOCK)
          and result['summary']==f.metrics.summary(result['records'],result['reports']),'Unsealed folds')
    verify(f.MODELS,result['checkpoints'])
    models,cache=f.cache()
    lookup={s.key:s for s in cache.segments}
    groups=load(f.LOCK)['groups']
    table=[]
    for i,g in enumerate(groups):
        methods={'frozen':models}
        for arm in ('prompt_only','paired'):
            nets,_=f.train(models,None,None,g,arm,f.MODELS/str(i)/arm,digest(f.LOCK),False)
            methods[arm]=nets
        for r in result['records']:
            if r['parent']!=g:continue
            k=r['slot']
            for mode,nets in methods.items():
                check((k in lookup)==r['present']==(mode in r),'Missing entry state')
                obs=measurements(nets,cache,lookup[k],r[mode]) if r['present'] else {}
                table.append(dict(slot=k,held_parent=g,condition=r['condition'],mode=mode,
                     observed_place=r['present'],clear_exercise=r['clear'],**fields(r.get(mode,{}),obs)))
    check(len(table)==336,'Missing projection')
    return table


def tables(full,write=False):
    auth=load(AUTH)
    verify(ROOT,auth['sources'])
    data=load(p.RESULT)
    check(auth['time_ns']<load(p.BLIND)['created'] and data['blind']==digest(p.BLIND)
          and data['summary']==p.summary(data['records']),'Wrong source')
    rows=enrolled(load(p.SCHEDULE)['rows'],{r['slot']:r for r in data['records']})
    if write:publish(ACTIONS,encode(rows))
    check(ACTIONS.read_bytes()==encode(rows),'Changed roster')
    inputs=[AUTH,p.RESULT,ACTIONS]
    stats={k:sum(r[k] for r in rows) for k in ('learner_writes','teacher_writes','holds','writes')}
    check(stats['learner_writes']+stats['teacher_writes']+stats['holds']==stats['writes'],'Missing write')
    if data['summary']['permits_learning_study']:
        if full:
            content=encode(projections())
            if write:publish(PROJECTIONS,content)
            check(content==PROJECTIONS.read_bytes(),'Different projection')
        else:check(not write,'No generation without raw sources')
        inputs.extend([f.RESULT,PROJECTIONS])
    else:check(not PROJECTIONS.exists() and not f.RESULT.exists(),'No projected actions authorized')
    proof=dict(sources=hashes(inputs),counts=stats,external=False,promotion=False,live=False,task_credit=False)
    if write:publish(PROOF,proof)
    check(proof==load(PROOF),'Detached table')
    return stats


if __name__=='__main__':
    op=sys.argv[1]
    if op=='register':register()
    elif op=='write':print(tables(True,True))
    elif op=='verify':print(tables(True))
    else:raise ValueError('Unexpected stage')
