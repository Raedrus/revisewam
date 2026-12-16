"""Register offline proofs and one new ordinary start without running the simulator."""
import random
import subprocess
import sys
import time
from pathlib import Path
from .contracts import (ROOT, DESIGN, REPORT, HERE, LIVE_PLAN, FIT_PLAN, digest, serial,
                        load, hashes, publish, verify, check)
from .isolation import MODEL, GRASP, POLICY
from .replay import preflight
from .roles import ARCHIVE, INDEX, ACTOR

AUTH=REPORT/'wiring-authority.json'


def sources():
    base=ROOT/'training/revision_v2'
    return [DESIGN,LIVE_PLAN,FIT_PLAN,GRASP,MODEL,ARCHIVE,INDEX,ACTOR/'bundle.json',
            ROOT/'reports/revision-v21-20261214/TRAINING_BOUNDARY.md',
            REPORT/'wiring-fit.json',REPORT/'wiring-fit-lock.json',*POLICY,
            *[HERE/k for k in ('journal.py','isolation.py','replay.py','probe.py','register.py',
                               'live.py','tests/test_wiring.py','roles.py','fit.py')],
            *[base/k for k in ('registry.py','feedback.py','replay.py','policy.py','isolation.py',
                                'executor.py','collect.py')],
            *[ROOT/'sim'/k for k in ('scene.py','rack_scene.py','cameras.py','assets/panda.usd',
                                       'revisewam_v2/scene.py','revisewam_v22/readback.py')]]


def schedule():
    from training.revision_v21_repair.common import past
    prior=past()
    cfg=load(LIVE_PLAN)
    check(cfg['n']==cfg['workers']==1 and cfg['free'] and not cfg['confirmation']
          and cfg['no_training'] and cfg['design']==digest(DESIGN)
          and cfg['actor']==digest(GRASP) and cfg['selector']==digest(MODEL), 'Not authorized')
    rng=random.Random(cfg['seed'])
    jitter=[round(rng.uniform(-v,v),4) for v in (2,3,4)]
    check(tuple(jitter) not in prior,'Reset reuse')
    return dict(group=digest(serial(['wiring',jitter]))[:20], prior_count=len(prior),
                prior_hash=digest(serial(sorted(prior))),jitter=jitter,layout=cfg['layout'])


def register():
    check(not AUTH.exists(), 'Registration exists')
    schedule_record=schedule()
    lock=load(REPORT/'wiring-fit-lock.json')
    verify(ROOT,lock['sources'])
    files=hashes(sources())
    test=subprocess.run([sys.executable,'-B','-m','pytest','-q','--import-mode=importlib',
                         str(HERE/'tests/test_wiring.py')],cwd=ROOT,capture_output=True,text=True,check=True)
    probe=preflight()
    verify(ROOT,files)
    publish(AUTH,dict(sources=files,model=probe['model'],probe=probe,test=test.stdout,
                      schedule=schedule_record,created_ns=time.time_ns(),credits=1,confirmation=False))
    print('Registered',digest(AUTH),schedule_record)


if __name__=='__main__':
    register()
