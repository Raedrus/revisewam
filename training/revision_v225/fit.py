"""Freeze every recipe before actual training. No component sees held-out rows during fit."""
import time,sys,io
from pathlib import Path
import torch
from training.revision_v2 import features
from training.revision_v21.relabel import fingerprint
from training.revision_v223 import archive as old
from training.revision_v224 import common as previous
from .common import *
from . import packets as data,practice,learn,routing,models

P1=BASE/'p1'
MODEL=BASE/'models'
VALIDATION=REPORT/'held-placement.json'


def register():
    check(not any(p.exists() for p in (data.FIT_AUTH,MODEL,data.PACKETS,data.CHECKPOINT)),'Plan already used')
    params=load(data.FIT_PLAN)
    check(params['seeds']==[22501,22502,22503] and params['design']==digest(DESIGN)
          and params['archive']==digest(old.INDEX) and params['practice']==digest(AUTH)
          and params['forecast']==digest(previous.LOCK),'Unbound parents')
    previous.frozen()
    files=[AUTH,PLAN,SCHEDULE,DESIGN,old.INDEX,old.AUTH,previous.LOCK,previous.AUTH,
           *[HERE/(n+'.py') for n in ('learn','sensors','models','routing','packets','fit','replay','practice','common','ledger')],
           HERE/'tests/test_models.py',ROOT/'training/world_model/models_v21.py',
           ROOT/'training/world_model/models_v2.py',ROOT/'training/revision_v223/archive.py',
           *[ROOT/'training/revision_v22'/(n+'.py') for n in ('archive','revision','forecast','belief','planning','encoder','contracts','invocation')],
           *[ROOT/'training/revision_v21'/(n+'.py') for n in ('pools','views','invocation','relabel')]]
    manifest=load(practice.b.ACTORS)
    filtered={k:v for k,v in manifest.items() if k.startswith('P1-')}
    check(len(filtered)==3,'P1 only')
    for name,sha in filtered.items():
        source=practice.b.ACTORS.parent/name
        check(digest(source)==sha,'Wrong P1')
        if not (P1/name).exists():publish(P1/name,source.read_bytes())
    verify(P1,filtered)
    if not (P1/'bundle.json').exists():publish(P1/'bundle.json',filtered)
    check(load(P1/'bundle.json')==filtered,'Changed selection')
    files.append(P1/'bundle.json')
    sources={**load(AUTH)['sources'],**load(previous.AUTH)['sources'],**hashes(files)}
    verify(ROOT,sources)
    publish(data.FIT_AUTH,dict(plan=digest(data.FIT_PLAN),sources=sources,practice=digest(AUTH),
        dino=features.DINO_SHA,created=time.time_ns(),seating=False,promotion=False,
        privileged=False,confirmation=False))


def checkpoints():
    data.verify_fit()
    frozen=load(data.CHECKPOINT)
    verify(ROOT,frozen['artifacts'])
    check(frozen['fit']==digest(data.FIT_AUTH) and frozen['roster']==digest(ROSTER)
          and not frozen['qualified'] and not frozen['seating'],'Detached models')
    return frozen


def run():
    torch.set_num_threads(1)
    params=load(data.FIT_PLAN)
    data.verify_fit()
    check(not data.CHECKPOINT.exists() and not data.index(data.TEST).exists() and not VALIDATION.exists(),
          'No refitting after lock or test')
    archive=data.archives()
    placements=data.get('B_old_fit')
    pickup=data.get('A_fit')
    routes=data.get('route_fit')
    cal=data.get('route_cal')
    sets=[{m['parent'] for m,_ in rows} for rows in (placements,pickup,routes,cal)]
    check(len(set.union(*sets))==sum(map(len,sets)) and [len(x) for x in sets]==[4,4,3,2],'Mixed practice')
    info={}
    for i,seed in enumerate(params['seeds']):
        dest=MODEL/f'{seed}.pt'
        report=MODEL/f'{seed}.json'
        if not report.exists():
            check(not dest.exists(),'Incomplete checkpoint')
            b={}
            bn={}
            for key in ('both','fixture','hand'):
                net,m=learn.fit_B(placements,seed,params['B'],key)
                b[key]=models.state(net)
                bn[key]=m
                print('B',seed,key,flush=True)
            head=models.frozen(models.Response,b['both'],device=learn.DEV)
            reader=learn.ReaderOnly(head)
            g,gn=learn.fit_A(reader,archive,pickup,seed,i,params['A'])
            check(fingerprint(reader)==gn['reader'],'Reader changed')
            print('A',seed,flush=True)
            direct,memory=routing.fit_direct(routes,seed,params['route'])
            router,rn=routing.fit_router(routes,cal,i,seed,head,params['route'])
            check(fingerprint(head)==bn['both']['trained'],'Placement model changed')
            data.save(dest,dict(response=b,forecast=models.state(g),router=models.state(router),
                   direct=models.state(direct),memory=memory))
            publish(report,dict(seed=seed,fit=digest(data.FIT_AUTH),start=digest(ROSTER),
                   B=bn,A=gn,router=rn,direct=fingerprint(direct),sha=digest(dest),created=time.time_ns()))
            print('FROZEN',seed,flush=True)
        note=load(report)
        check(note['sha']==digest(dest) and note['fit']==digest(data.FIT_AUTH) and note['start']==digest(ROSTER)
              and note['seed']==seed,'Changed fitted model')
        info[str(seed)]=note
    artifacts=hashes([*MODEL.iterdir(),data.REPLAY,ROSTER,*(data.index(r) for r in data.ROLES)])
    publish(data.CHECKPOINT,dict(fit=digest(data.FIT_AUTH),roster=digest(ROSTER),artifacts=artifacts,
                 seeds=info,created=time.time_ns(),qualified=False,seating=False,confirmation=False))


def validate():
    lock=checkpoints()
    check(load(data.index(data.TEST))['time']>lock['created'],'Test was exposed before freeze')
    rows=data.get(data.TEST)
    results={}
    torch.set_num_threads(1)
    for seed,info in lock['seeds'].items():
        weights=data.read(MODEL/f'{seed}.pt')
        variants={}
        for kind,x in weights['response'].items():
            net=models.frozen(models.Response,x,kind,device=learn.DEV)
            check(fingerprint(net)==info['B'][kind]['trained'],'Changed held model')
            variants[kind]=learn.B_metrics(net,rows)
        results[seed]=variants
    out=dict(results=results,lock=digest(data.CHECKPOINT),validation=digest(data.index(data.TEST)),
             sensor='Measured opening and clear withdrawal only',selection=False)
    if VALIDATION.exists():check(serial(out)==VALIDATION.read_bytes(),'Different held results')
    else:publish(VALIDATION,out)


if __name__=='__main__':{'register':register,'fit':run,'validate':validate}[sys.argv[1]]()
