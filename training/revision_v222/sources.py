"""Authorization and sensor preparation. The fitting process uses only old fit packets."""
from dataclasses import asdict
from pathlib import Path
from collections import Counter
import io
import time
import sys
import cv2
import torch
import numpy as np
from training.revision_v22 import roles
from training.revision_v22.contracts import ROOT,DESIGN,PANEL,digest,check,publish,load,serial,hashes,verify
from training.revision_v21.pools import Lineage,allow_fit,verify_split
from training.revision_v221b import world_data as old,world_train as data

CYCLE='revision-v222-20261215'
HERE=Path(__file__).resolve().parent
REPORT=ROOT/'reports'/CYCLE
BASE=ROOT/'outputs'/CYCLE
SPEC=ROOT/'REVISEWAM_2_2_2_PROTOCOL.md'
PLAN=ROOT/'plans/revision-v222-dynamics.json'
AUTH=REPORT/'authority.json'
LOCK=REPORT/'frozen-models.json'
CACHE=BASE/'held-packets'
INDEX=REPORT/'held-packets.json'
RESULT=REPORT/'comparison.json'
WEIGHTS=BASE/'weights'
PARENT=ROOT/'reports/revision-v221b-20261215/authority.json'
FIT=tuple(range(6))
HELD=(8,9,10,11)


def cfg():
    c=load(PLAN)
    check(c['cycle']==CYCLE and c['role']=='A_fit' and c['fit']==list(FIT) and c['diagnostic']==list(HELD)
          and c['excluded']==[6,7] and c['seeds']==[22201,22202,22203] and c['horizons']==[1,2,3,6,9]
          and c['tolerance']==[.0001,.00002] and c['budget']['new_starts']==0 and
          not any(c[k] for k in ('live','external','promotion','confirmation','task_fit')),'Wrong permission')
    return c


def enrollment():
    c=cfg()
    check(digest(roles.ARCHIVE)==c['source']==roles.ARCHIVE.with_suffix('.sha256').read_text()
          and digest(roles.ACTOR/'bundle.json')==c['actor']==load(PARENT)['baseline']
          and digest(roles.INDEX)=='df5455dfaa475180a2e989e02bca2c0b3b1b70bf72628fb8ec976a29da55087b','Drift')
    schedule=load(roles.ARCHIVE)
    check(schedule['description']['actor']==c['actor'],'Different upstream library')
    idx={r['slot']:r for r in load(roles.INDEX)['entries']}
    placements=set()
    parents={}
    by_draw={}
    held=[]
    for row in schedule['rows']:
        group,role=row['group'],row['role']
        check(parents.setdefault(group,role)==role,'Overlapping archive roles')
        if role!='A_fit':
            placements.add(row['slot'])
            continue
        draw=row['draw']
        check(by_draw.setdefault(draw,group)==group,'Split draw')
        if draw not in HELD:continue
        key=row['slot']
        i=idx[key]
        check(i['role']==role and i['group']==group and row['layout']=='tray','Non-rack-free source')
        held.append(dict(slot=key,parent=group,draw=draw,seal=i['seal'],goal=row['goal'],
                         row=digest(serial(row))))
    fit=[r for r in old.verify_enrollment() if r['draw'] in FIT]
    legacy=load(old.TRAIN)
    check(legacy['authority']==digest(old.AUTH) and legacy['packets']==digest(old.PACKETS)
          and legacy['held_out']==[6,7] and not legacy['external'] and not legacy['live'],'Prior groups')
    counts=Counter((r['draw'],tuple(r['goal'])) for r in held)
    all_ids=[r['lineage']['slot'] for r in fit]+[r['slot'] for r in held]
    check(len(by_draw)==len(set(by_draw.values()))==12 and len(held)==56 and len(fit)==84 and
          len(set(all_ids))==140 and not set(all_ids)&placements and
          counts==Counter({(i,(p.x,p.z)):2 for i in HELD for p in PANEL}),'Wrong assignment')
    return fit,held


def register():
    check(not any(p.exists() for p in (AUTH,LOCK,CACHE,INDEX,RESULT,WEIGHTS)),'Budget already opened')
    fit,held=enrollment()
    files=[SPEC,PLAN,DESIGN,ROOT/'REVISEWAM_2_2_1B_PROTOCOL.md',PARENT,old.AUTH,old.PACKETS,old.TRAIN,
           old.HERE/'world_train.py',old.HERE/'world_data.py',roles.ARCHIVE,roles.INDEX,
           ROOT/'training/revision_v21/relabel.py',ROOT/'training/revision_v22/roles.py',
           *(ROOT/k for k in load(old.AUTH)['sources']),*(HERE/f for f in
             ('__init__.py','sources.py','responses.py','fit.py','assess.py','tests/test_dynamics.py'))]
    publish(AUTH,dict(plan=digest(PLAN),sources=hashes(files),created=time.time_ns(),fit=fit,diagnostic=held,
             fit_role='A_fit',live=False,external=False,selection=False))


def auth():
    a=load(AUTH)
    verify(ROOT,a['sources'])
    check(a['plan']==digest(PLAN) and not any(a[k] for k in ('live','external','selection'))
          and (a['fit'],a['diagnostic'])==enrollment(),'Changed enrollment')
    return a


def frozen():
    f=load(LOCK)
    check(f['authority']==digest(AUTH) and f['time']>load(AUTH)['created']
          and len(f['models'])==cfg()['budget']['neural_fits'],'Incomplete fit')
    for key,item in f['models'].items():
        check(digest(WEIGHTS/(key+'.pt'))==item['sha'],'Frozen model changed')
    return f


def prepare():
    a=auth()
    frozen()
    check(not INDEX.exists() and not RESULT.exists(),'Held sensors already sealed')
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    actors=old.models(roles.ACTOR)[:2]
    net=old.features.dino()
    ledger=[]
    for i,r in enumerate(a['diagnostic']):
        slot=r['slot']
        f=roles.OLD/'slots'/slot
        seal=load(f/'seal.json')
        check(digest(f/'seal.json')==r['seal'],'Detached held source')
        verify(f,{k:seal[k] for k in ('started.json','outcome.json','command.json')})
        start=load(f/'started.json')
        end=load(f/'outcome.json')
        check(start['row']==r['row'] and start['cohort']==cfg()['source'] and
              end['actor']==cfg()['actor'] and end['source']=='actor' and not end['assistance']
              and 'intervention' not in end,'Substituted trajectory')
        record=Lineage(slot,r['parent'],'A_fit',start['started'],end['finished'],r['seal'])
        meta=dict(lineage=asdict(record),draw=r['draw'],goal=r['goal'])
        dst=CACHE/(slot+'.npz')
        token=digest(serial([digest(LOCK),meta]))
        if not dst.exists():
            packet=old.packet(meta,actors,net)
            buf=io.BytesIO()
            np.savez(buf,**packet,lock=np.array(token))
            publish(dst,buf.getvalue())
        with np.load(dst,allow_pickle=False) as z:
            check(str(z['lock'])==token,'Held substitution')
            lengths=[len(z[f'{j}actor']) if f'{j}actor' in z else 0 for j in range(2)]
        ledger.append(dict(meta=meta,sha=digest(dst),lengths=lengths))
        print('Held',i+1,flush=True)
    verify_split([Lineage(**x['lineage']) for x in a['fit']]+[Lineage(**x['meta']['lineage']) for x in ledger])
    publish(INDEX,dict(models=digest(LOCK),rows=ledger,created=time.time_ns(),update=False))


def segments(skill):
    index=load(INDEX)
    check(index['models']==digest(LOCK) and not index['update'] and index['created']>load(LOCK)['time'],
          'Wrong held panel')
    units=[]
    for row,r in zip(index['rows'],load(AUTH)['diagnostic'],strict=True):
        m=row['meta']
        line=Lineage(**m['lineage'])
        check((line.slot,line.parent,line.source,line.role,m['draw'],m['goal'])==
              (r['slot'],r['parent'],r['seal'],'A_fit',r['draw'],r['goal']),'Identity drift')
        path=CACHE/(line.slot+'.npz')
        check(row['sha']==digest(path),'Held packet changed')
        if not row['lengths'][skill]:continue
        with np.load(path,allow_pickle=False) as z:
            check(str(z['lock'])==digest(serial([digest(LOCK),m])),'Unbound data')
            a={k[1:]:torch.from_numpy(z[k]) for k in z.files if k.startswith(str(skill))}
        units.append(data.Segment(line,m['draw'],skill,a))
    return units


if __name__=='__main__':{'register':register,'prepare':prepare}[sys.argv[1]]()
