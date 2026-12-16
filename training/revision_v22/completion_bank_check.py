"""Isolated WAM preview, continuation and execution parity. No dynamics fitting or decisions."""
from collections import Counter
from contextlib import contextmanager
from multiprocessing import Pipe
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import shutil
import subprocess
import sys
import time
import random
import numpy as np
from training.revision_v2.isolation import assemble,ALLOW
from training.revision_v2.policy import pack
from training.revision_v2.replay import unpack
from training.revision_v21 import executor,instrument,opening
from training.revision_v21.invocation import START,SWITCH,CONTINUE,WIDTH
from .contracts import HERE,ROOT,DESIGN,check,load,digest,verify,hashes,publish
from . import release_bank_isolated as original,completion_live as live
from .motor import GOAL

PLAN=ROOT/'plans/revision-v22-completion-bank.json'
AUTH=live.REPORT/'bank-authority.json'
RESULT=live.REPORT/'bank-result.json'


def modules():
    return [p for p in original.selected() if p.name!='release_bank_worker.py']+[
        HERE/(k+'.py') for k in ('completion_bank','finish_head','completion_bank_worker')]


def scope():
    rows=live.jobs()
    ids={arm:[r['slot'] for r in rows if r['policy']==arm] for arm in live.ARMS[1:]}
    check(len(ids)==2 and all(len(v)==42 for v in ids.values()),'Wrong assignments')
    return ids


def register():
    cfg=load(PLAN)
    check(not live.BLIND.exists() and not live.RESULT.exists() and cfg['design']==digest(DESIGN)
          and cfg['role']=='actor_valid' and not any(cfg[k] for k in
          ('live','training','promotion','confirmation','external')),'Wrong authority')
    inputs=[PLAN,DESIGN,live.AUTH,live.SCHEDULE,live.fit.RESULT,live.port.RESULT,live.roll.CONTEXT,
            live.fit.source()[0]/'bundle.json',live.fit.MOTOR/'bundle.json',live.fit.HEAD/'bundle.json',
            opening.folder('arrival')/'bundle.json',HERE/'completion_bank_check.py',HERE/'release_bank_isolated.py',
            HERE/'tests/test_completion_bank.py',*modules(),*(ROOT/'training/revision_v2'/n for n in ALLOW)]
    publish(AUTH,dict(created=time.time_ns(),sources=hashes(inputs),slots=scope(),live=False,
            training=False,external=False,promotion=False,confirmation=False))


@contextmanager
def worker(arm):
    check(arm in live.ARMS[1:],'Unexpected policy')
    weights,manifest,context=live.fit.source()
    if arm=='feedback':weights,manifest=live.fit.MOTOR,load(live.fit.RESULT)['feedback']
    extra=load(live.fit.RESULT)['head']
    with TemporaryDirectory(prefix='completion-actors-') as tmp:
        root=Path(tmp)
        assemble(root,opening.folder('arrival'))
        for p in modules():
            target=root/p.relative_to(ROOT)
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(p,target)
        for folder,source,assets in [('weights',weights,manifest),('readout',live.fit.HEAD,extra)]:
            check(assets==load(source/'bundle.json'),'Swapped component')
            verify(source,assets)
            for item in assets:
                dest=root/folder/item
                dest.parent.mkdir(exist_ok=True,parents=True)
                shutil.copyfile(source/item,dest)
            publish(root/folder/'bundle.json',assets)
        publish(root/'context.json',context)
        publish(root/'runtime.json',{str(f.relative_to(root)):digest(f) for f in root.rglob('*') if f.is_file()})
        key=digest(root/'runtime.json')
        a,b=Pipe()
        proc=subprocess.Popen([sys.executable,'-B','-u','-m','training.revision_v22.completion_bank_worker',
                              str(b.fileno())],pass_fds=(b.fileno(),),cwd=root,
                              env={**os.environ,'PYTHONPATH':str(root),'PYTHONNOUSERSITE':'1'})
        b.close()
        try:
            check(a.poll(90) and a.recv_bytes()==key.encode(),'Runtime identity')
            yield a,key
            a.send_bytes(b'')
            check(proc.wait(timeout=15)==0,'Worker exit')
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            a.close()


def agreement(alt,u,code,on):
    check(alt.shape==(11,) and np.isfinite(alt).all() and alt[9] in (0.,1.,2.) and
          alt[10] in (0.,1.),'Invalid imagined action')
    err=abs(alt[:9]-u)
    extent=np.array([err[:7].max(),err[7:].max()])
    return extent,dict(arm=int(extent[0]>1.e-4),finger=int(extent[1]>2.e-5),
                       event=int(code!=alt[9]),veto=int(bool(alt[10])==bool(on)))


def replay(port,k,book):
    f=live.STORE/k
    check(book.sources[k].payload==digest(f/'seal.json'),'Changed source')
    verify(f,load(f/'seal.json'))
    info=load(f/'outcome.json')
    cmd=load(f/'command.json')
    m=unpack(f/'motion.npz')
    crops=unpack(f/'images.npz')['crops']
    raw=np.fromfile(f/'motor.bin',executor.LOG)
    written=live.replay.prefix.written(f,m)
    port.send_bytes(b'NEW')
    check(port.poll(10) and port.recv_bytes()==b'OK','No fresh bank')
    old=None
    numerical=Counter()
    counts=Counter()
    largest=np.zeros(2)
    issued=0
    for (p,x,on),r in zip(instrument.packets(f,m,info,cmd,crops),raw,strict=True):
        mode=START if old is None else CONTINUE if old==p.stage else SWITCH
        if mode!=CONTINUE:prior=0
        extra=info['requested_extra'] if p.stage==1 else (0.,0.)
        wire=bytes([mode])+GOAL.pack(*extra)+pack(p,x)
        if p.stage==2 and mode!=CONTINUE:
            gate=load(f/'admission.json')
            check(gate['tick']==p.tick and gate['decision']['admit'] is True,'Different handoff')
            wire+=np.asarray(gate['measurement']['parameters'][:6],'<f8').tobytes()
        port.send_bytes(wire)
        check(port.poll(30),'Worker timeout')
        y=np.frombuffer(port.recv_bytes(4*(WIDTH+11)),np.float32)
        check(y.shape==(WIDTH+11,),'Truncated response')
        result,alt=y[:WIDTH],y[WIDTH:]
        width=280 if p.stage==2 else 152
        check(np.array_equal(result[:width],r['raw'][:width]) and result[-1]==r['raw'][-1],
              f'Decoder mismatch {k} {p.tick}')
        u,code,reason,prior,override=executor.guarded(p.q[-1],result,p.stage,'P1',prior)
        check(not override and reason==r['reason'] and np.array_equal(u,r['target'])
              and on==(code!=2 and prior<5) and (not on or np.array_equal(written[p.tick],u)),
              'Different command')
        delta,flags=agreement(alt,u,code,on)
        largest=np.maximum(largest,delta)
        numerical.update(flags)
        counts[str(p.stage)]+=1
        issued+=int(on)
        old=p.stage
    check(issued==len(written)-int((m['stage']==3).sum()),'Lost write')
    return dict(slot=k,calls=len(raw),issued=issued,stages=dict(counts),largest=largest.tolist(),
                disagreements=dict(numerical))


def audit(write):
    auth=load(AUTH)
    verify(ROOT,auth['sources'])
    slots=scope()
    book=live.ledger.authorize(live.CYCLE,live.previous(),use='screen')
    data=load(live.RESULT)
    check(slots==auth['slots'] and auth['created']<load(live.BLIND)['created']
          and data['head']==book.head and data['blind']==digest(live.BLIND)
          and data['summary']==live.summary(data['records']),'No locked comparison')
    results={}
    for arm,ids in slots.items():
        random.Random(23305).shuffle(ids)
        entries=[]
        with worker(arm) as (port,identity):
            for k in ids:
                entries.append(replay(port,k,book))
                print('Verified',arm,len(entries),flush=True)
        results[arm]=dict(runtime=identity,records=entries,calls=sum(v['calls'] for v in entries),
                         issued=sum(v['issued'] for v in entries),numerical_pass=all(
                         not any(v['disagreements'].values()) for v in entries))
    verify(ROOT,auth['sources'])
    proof=dict(authority=digest(AUTH),validation=digest(live.RESULT),results=results,
               external=False,live=False,training=False,routing_evidence=False,confirmation=False,promotion=False)
    if write:publish(RESULT,proof)
    check(proof==load(RESULT),'Different replay')


def main():
    op=sys.argv[1]
    if op=='register':register()
    elif op in ('audit','verify'):audit(op=='audit')
    else:raise ValueError('Unexpected stage')


if __name__=='__main__':main()
