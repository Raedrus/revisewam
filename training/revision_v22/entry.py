"""M2 controlled assessment. Disjoint natural and induced handoff panels. No PLACE."""
from contextlib import ExitStack
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
from collections import Counter
import cv2
import os
import random
import time
import sys
import shutil
import subprocess
import traceback
import numpy as np

from training.revision_v2.contracts import PickupV2,DEST
from training.revision_v2.collect import lease
from training.revision_v21 import carry_fit,opening,executor,contrast_collect
from training.revision_v21.journal import claim,consumed
from training.revision_v21.recovery import host_available
from training.revision_v21_repair.common import parents
from sim.revisewam_v22.readback import apply
from .contracts import (ROOT,HERE,OUT,REPORT,DESIGN,PANEL,load,check,digest,verify,serial,
                        publish,hashes)
from .response import Logged,End
from .carry_client import client,CarryClient
from .fit_identified import WEIGHTS,VERDICT
from . import calibrate,instruments

PLAN=ROOT/'plans/revision-v22-entry-study.json'
AUTH=REPORT/'entry-authority.json'
SCHEDULE=REPORT/'entry-assignments.json'
STORE=OUT/'entry'


def assign(cfg,seen):
    rng=random.Random(cfg['seed'])
    rows=[]
    for role,count in (('natural',4),('induced',8)):
        for i in range(count):
            jitter=[round(rng.uniform(-m,m),4) for m in (2,3,4)]
            check(tuple(jitter) not in seen,'Reused jitter')
            seen.add(tuple(jitter))
            parent=digest(serial([role,jitter]))[:20]
            for layout in ('IO','OI'):
                items=[]
                for mode in ('free','flat2'):
                    if role=='natural':
                        items.extend((mode,[p.x,p.z],arm,0.) for p in PANEL for arm in cfg['arms'])
                    else:
                        items.append((mode,[0,13],'anchor',[-15,-12,12,15][i%4]))
                rng.shuffle(items)
                for mode,goal,arm,offset in items:
                    match=digest(serial([parent,layout,mode,goal]))[:20]
                    rows.append(dict(role=role,group=parent,layout=layout,mode=mode,jitter=jitter,
                                 gap=None if mode=='free' else 16,arm=arm,goal=goal,match=match,
                                 shift_mm=offset,slot=digest(serial([match,arm]))[:20]))
    check(len(rows)==len({x['slot'] for x in rows})==592 and
          Counter(x['role'] for x in rows)==dict(natural=560,induced=32),'Unexpected panel')
    return rows


def register():
    from .entry_audit import audit_sources
    cfg=load(PLAN)
    check(not AUTH.exists() and not STORE.exists() and cfg['design']==digest(DESIGN) and
          not cfg['confirmation'] and not cfg['place'] and not cfg['training'] and not cfg['terminal']
          and cfg['arms']==['anchor','previous','constant','x','both'],'Not the registered comparison')
    check(load(VERDICT)['model']==digest(WEIGHTS) and load(VERDICT)['eligible'],'Unverified response fit')
    check(all(x['eligible'] for x in load(calibrate.RESULT)['radius'].values()),
          'Incomplete handoff calibration')
    check(load(REPORT/'carry-response-replay.json')['carry']>0,'No motor verification')
    cal=calibrate.validate()
    seen=calibrate.previous()|{tuple(x['jitter']) for x in cal}
    rows=assign(cfg,seen)
    files=[PLAN,HERE/'entry.py',HERE/'instruments.py',HERE/'identified.py',HERE/'carry_adapter.py',
           HERE/'fit_identified.py',HERE/'tests/test_entry.py',VERDICT,WEIGHTS,calibrate.RESULT,
           calibrate.AUTH,REPORT/'carry-response-replay.json',*instruments.sources(),*audit_sources()]
    context=parents()
    publish(SCHEDULE,dict(rows=rows,plan=digest(PLAN)))
    publish(AUTH,dict(confirmation=False,actors=context['bundles'],created_ns=time.time_ns(),
              sources=hashes(files+[SCHEDULE]),n=len(rows),disjoint_prior=digest(serial(sorted(seen)))))


def verified():
    auth=load(AUTH)
    verify(ROOT,auth['sources'])
    calibrate.validate()
    rows=load(SCHEDULE)['rows']
    check(not auth['confirmation'] and auth['actors']==parents()['bundles']
          and len(rows)==auth['n']==592,'Unverified entry assessment')
    return rows


class EntryTrace(contrast_collect.Trace):
    """Stop at measured completion. No placement action is possible."""
    def boundary(self,name):
        super().boundary(name)
        if name=='arrival':
            raise End('carry_completed')
        if name!='lift' or not executor.lift_ok(self.q[-1]):
            return
        candidate=self.variant
        w,s,h=self.views[1],self.views[0],np.stack(self.q[-5:])
        dx,angle=0.,0.
        if candidate in ('both','constant','x'):
            outputs=self.instrument('lift',w,s,h)
            chosen=outputs[candidate]
            self.info['adapter']=chosen
            if 'reason' in chosen:
                raise End(chosen['reason'])
            dx,angle=chosen['extra']
        self.carry.extra=tuple(np.asarray([dx,angle],dtype=np.float32).astype(float))
        delta=float(carry_fit.design(w)@self.delta+self.carry.extra[0])
        self.info.update(total_dx_mm=delta,requested_extra=[float(v) for v in self.carry.extra])
        if not np.isfinite([delta,angle]).all() or abs(delta)>12. or abs(angle)>8.:
            raise End('range_stop')


def trial(env,r,actor,instrument,key):
    folder=STORE/r['slot']
    claim(folder,r,key)
    wrapper=Logged(env)
    trace=EntryTrace(wrapper,folder,env.prepare(r),'actor')
    name='conditioned' if r['arm']=='previous' else 'arrival'
    trace.delta=np.asarray(load(opening.FIT)['delta_mm'][name])
    trace.instrument=instrument
    trace.variant=r['arm']
    trace.carry=actor
    actor.extra=None
    trace.info.update(role=r['role'],goal_shift=r['shift_mm'])
    dest=(DEST[0]+.001*r['shift_mm'],*DEST[1:])
    # Only the actor sees the changed public destination on induced starts.
    # The assessment instrument is isolated and retains the nominal station.
    with patch.object(executor,'DEST',dest):
        try:
            status=executor.execute(trace,PickupV2(*r['goal']),actor,'P1')
        except End as exc:
            status=str(exc)
    check(len(trace.targets)==len(wrapper.rows) and
          np.array_equal(np.asarray(trace.targets,np.float32).reshape(-1,9),
                         np.asarray(wrapper.rows,np.float32).reshape(-1,9)) and
          all(k in (0,1) for k in trace.stages),'Unaccounted motion')
    publish(folder/'readback.json',wrapper.rows)
    trace.finish(status)
    return status


def worker(layout):
    check(layout in ('IO','OI'),'Invalid layout')
    rows=verified()
    key=digest(AUTH)
    todo=[]
    for r in rows:
        if r['layout']!=layout:continue
        folder=STORE/r['slot']
        if not folder.exists():todo.append(r)
        elif (folder/'seal.json').exists():
            check(consumed(folder,r,key),'Unaccounted trial')
        else:
            check(load(folder/'started.json')['authority']==key,'Foreign lease')
            print('INTERRUPTION CHARGED',r['slot'],flush=True)
    if not todo:return
    Path('/proc/self/oom_score_adj').write_text('850')
    cv2.setNumThreads(1)
    with ExitStack() as stack:
        stack.enter_context(lease(1))
        anchor=stack.enter_context(client())
        area=stack.enter_context(TemporaryDirectory(prefix='former-carry-'))
        previous=CarryClient(Path(area),opening.folder('conditioned'))
        stack.callback(previous.close)
        for actor,name in ((anchor,'arrival'),(previous,'conditioned')):
            check(actor.identity==load(AUTH)['actors'][name],'Bundle drift')
        instrument=stack.enter_context(instruments.isolated(motor=load(WEIGHTS)))
        free=int(subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.free',
            '--format=csv,noheader,nounits'],text=True).strip())
        check(host_available()>=14000 and free>=12000 and shutil.disk_usage(OUT).free>20_000_000_000,'Resources')
        from isaaclab.app import AppLauncher
        launcher=AppLauncher(headless=True,enable_cameras=True,
            kit_args='--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false')
        from sim.revisewam_v2.preparation import make
        env=make(layout)
        for i,r in enumerate(todo):
            check(host_available()>=5000 and shutil.disk_usage(OUT).free>13500000000,'Resource floor')
            start=time.monotonic()
            actor=previous if r['arm']=='previous' else anchor
            result=trial(env,r,actor,instrument,key)
            print('CLOSED',layout,i+1,len(todo),r['slot'],result,round(time.monotonic()-start,2),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['register']:
        register()
    else:
        try:
            worker(sys.argv[1])
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)
