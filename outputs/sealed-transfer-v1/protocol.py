"""Lock reset assignments and source hashes; guard pre-action and execution phases."""
import hashlib
import json
from pathlib import Path
import random

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent.parent
OFFSETS=(-12,12,32)
SEEDS=(0,1,2)

def read(p):
    return json.loads(p.read_text())
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):
    with p.open('x') as f:
        json.dump(x,f,indent=2)
        f.write('\n')
def key(*fields):
    return hashlib.sha256(repr(fields).encode()).hexdigest()[:18]

def check_lock():
    for rel,expected in read(OUT/'freeze.json').items():
        if sha(ROOT/rel)!=expected: raise RuntimeError(f'Frozen artifact differs: {rel}')

def check_decisions():
    for rel,expected in read(OUT/'decisions.sha256.json').items():
        if sha(OUT/rel)!=expected: raise RuntimeError(f'Pre-execution seal differs: {rel}')

def lock():
    rng=random.Random(84107013)
    old=read(OUT.parent/'pool-a-v1'/'manifest.json')
    c=read(OUT.parent/'mini-pilot-v2'/'manifest.json')['fixture_c_paper']
    files=[ROOT/name for name in old['skill_sha256']|old['collection_sha256']]
    files += [ROOT/'training/world_model'/n for n in ('dataset.py','train.py','models.py','metrics.py','baselines.py','eval_transfer.py')]
    files += [OUT/n for n in ('run_scene.py','protocol.py','decide.py')]
    ckpts=OUT.parent/'wm-full-v1'
    for entry in read(ckpts/'checkpoint_verification.json'):
        path=ckpts/f"seed_{entry['seed']}"/'bundle.pt'
        assert sha(path)==entry['sha256']
        files.append(path)
    for fx in ('B','C'):
        dest=OUT/fx
        (dest/'audit').mkdir(parents=True,exist_ok=True)
        (dest/'logs').mkdir(exist_ok=True)
        jobs=[]
        for rep in range(2):
            jitter=[round(rng.uniform(-v,v),4) for v in (3.5,6.,8.)]
            for side in (('left','right') if fx=='B' else ('right',)):
                for lip in (('near','far') if fx=='B' else ('near',)):
                    for condition,gap in [('free',None),('close',.8),('far',40.)]:
                        if side=='left' and gap is not None: continue
                        group=key(84107013,fx,side,lip,condition,rep)
                        order=list(OFFSETS)
                        rng.shuffle(order)
                        jobs.append(dict(group=group,side=side,lip=lip,condition=condition,gap=gap,
                                         reset=rep,jitter=jitter,order=order,trials={a:key(group,a) for a in OFFSETS}))
        rng.shuffle(jobs)
        data=dict(fixture=fx,count=len(jobs)*3,randomization_seed=84107013+(fx=='C'),scenes=jobs,
                  capture=old['capture'],breakaway=old['breakaway'],fixture_c_paper=c,
                  eligibility='B left free only. Body spans x=269..411 mm. At zero jitter both installed stop bodies overlap it.',
                  scoring='First-pass flush seating in anonymous workspace and far-end RGB after withdrawal + 45 ticks. Unknown retained.',
                  endpoint='Per seed fraction of scenes seated by sealed choice. Same outcomes for all methods.',
                  mechanism='Fixed-setting, fixed-command grip swaps; observed arrival, observed lift, and pre-pickup diagnostic.')
        save(dest/'manifest.json',data)
        save(dest/'audit'/'fixture_settings.json',{j['group']:f"{fx}/{j['side']}/{j['lip']}" for j in jobs})
        files.extend([dest/'manifest.json',dest/'audit'/'fixture_settings.json'])
    save(OUT/'freeze.json',{str(p.relative_to(ROOT)):sha(p) for p in files})

if __name__=='__main__':
    lock()
