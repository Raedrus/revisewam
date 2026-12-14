"""Fresh roles and source custody. No writes to parent allocations."""
from pathlib import Path
import random,time
from training.revision_v2.contracts import ROOT,check,load,publish,verify,serial,digest
from training.revision_v21 import opening, foreground_study as fg
from training.revision_v21.contracts import HERE,OUT,REPORT,PARENT
from training.revision_v21.journal import verify_authority
from training.revision_v21_closure.collect import prior,LEDGER as CLOSED
D=Path(__file__).resolve().parent
R=ROOT/'reports/revision-v21-repair-20261214'
O=ROOT/'outputs/revision-v21-repair-20261214'
PLAN=ROOT/'plans/revision-v21-repair.json'
SCHEDULE=R/'practice-assignments.json'
AUTH=R/'practice-authority.json'
PRACTICE=O/'practice'

def bind(path,files,**context):
    hashes={str(p.relative_to(ROOT)):digest(p) for p in files}
    publish(path,dict(registered_ns=time.time_ns(),sources=hashes,confirmation=False,**context))

def validated(auth):
    a=load(auth)
    check(not a['confirmation'],'Not development')
    verify(ROOT,a['sources'])
    return a

def past():
    seen=prior()|{tuple(r['jitter']) for r in load(CLOSED)['rows']}
    for p in R.glob('*-assignments.json'):
        seen.update(tuple(r['jitter']) for r in load(p)['rows'])
    return seen

def allocate(role,seed,count,arms,seen):
    rng=random.Random(seed)
    goals=load(PLAN)['goals']
    rows=[]
    for draw in range(count):
        jitter=[round(rng.uniform(-b,b),4) for b in (2,3,4)]
        check(tuple(jitter) not in seen,'Shared reset')
        seen.add(tuple(jitter))
        group=digest(serial([role,jitter]))[:20]
        rack=('IO','OI')[draw%2]
        mode=('free','flat2')[draw//2%2]
        choices=[(g,a) for g in goals for a in arms]
        for j,(g,a) in enumerate(rng.sample(choices,len(choices))):
            pair=digest(serial([group,g]))[:20]
            rows.append(dict(slot=digest(serial([pair,a]))[:20],role=role,variant=a,goal=g,draw=draw,
                match=pair,group=group,jitter=jitter,ordinal=j,mode=mode,gap=16 if mode=='flat2' else None,layout=rack))
    check(len(rows)==len({r['slot'] for r in rows})==count*7*len(arms),'Enrollment')
    return rows

def parents():
    ctx=verify_authority(opening.TEST,digest(opening.LOCK))
    check(ctx['place']==digest(OUT/'actors/bundle.json'),'PLACE changed')
    verify(OUT/'actors',load(OUT/'actors/bundle.json'))
    verify(PARENT,load(PARENT/'bundle.json'))
    for name in ('arrival','constant','conditioned'):
        f=opening.folder(name)
        check(ctx['bundles'][name]==digest(f/'bundle.json'),'Wrong motor bundle')
        verify(f,load(f/'bundle.json'))
        check(digest(f/'grasp.pt')==digest(PARENT/'grasp.pt'),'GRASP drift')
    return dict(place=ctx['place'],bundles=ctx['bundles'])

def register():
    cfg=load(PLAN)
    check(not cfg['confirmation'] and not AUTH.exists() and not SCHEDULE.exists(),'Closed role')
    ctx=parents()
    jobs=allocate('motor_practice',cfg['seed'],cfg['practice_parents'],['arrival'],past())
    check(len(jobs)==84,'Assignment count')
    files=[PLAN,CLOSED,D/'common.py',D/'practice.py',opening.LOCK,opening.FIT,fg.FIT,fg.CAL,
           OUT/'actors/bundle.json',PARENT/'bundle.json',*(opening.folder(x)/'bundle.json' for x in ctx['bundles']),
           *(HERE/(k+'.py') for k in ('opening','executor','actors','motor_worker','events','journal',
             'carry_probe','carry_fit','record','contrast_collect','recovery','face_isolation','face')),
           *(ROOT/'training/revision_v2'/(k+'.py') for k in ('features','sensors','contracts','actors','executor',
             'policy','actuator','collect','feedback','matching','handoff','isolation')),
           *sorted((ROOT/'sim/revisewam_v2').glob('*.py')),
           *(REPORT/(k+'.json') for k in ('face-freeze-authority','foreground-calibration','review-calibration'))]
    for name in ('face-freeze','foreground-learning'):
        a=REPORT/(name+'-authority.json')
        verify_authority(name,digest(a))
        files += [ROOT/k for k in load(a)['sources'] if k.endswith(('.pt','.npz'))]
    for p in files:check(p.is_file(),str(p))
    publish(SCHEDULE,dict(rows=jobs,plan=digest(PLAN)))
    bind(AUTH,[SCHEDULE,*files],n=84,**ctx)
    print('Practice bound',digest(AUTH))
