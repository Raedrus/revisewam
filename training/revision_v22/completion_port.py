"""Verify isolated deployment on every signed PLACE entry before live use."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import sys
import torch
import numpy as np
from training.revision_v2.replay import unpack
from training.revision_v21 import instrument,executor
from training.revision_v21.invocation import START,WIDTH
from . import completion_fit as fit,completion_client as client
from .contracts import ROOT,HERE,check,verify,digest,hashes,publish,load

AUTH=fit.REPORT/'port-authority.json'
RESULT=fit.REPORT/'port-result.json'


def eligible():
    fit.authority()
    data=load(fit.RESULT)
    check(data['authority']==digest(fit.AUTH) and data['summary']==fit.summary(data['demo'],data['records'])
          and data['summary']['eligible_for_parity'] and not data['live']
          and data['head']==load(fit.HEAD/'bundle.json') and data['feedback']==load(fit.MOTOR/'bundle.json'),
          'No fit permission for isolation test')
    verify(fit.MOTOR,data['feedback'])
    verify(fit.HEAD,data['head'])
    return data


def register():
    check(not AUTH.exists() and not RESULT.exists(),'Already sealed')
    eligible()
    files=[fit.AUTH,fit.RESULT,fit.PLAN,fit.HEAD/'bundle.json',fit.MOTOR/'bundle.json',
           HERE/'completion_port.py',HERE/'completion_fit.py',HERE/'completion_client.py',
           HERE/'release_client.py',HERE/'tests/test_completion_port.py',
           ROOT/'training/revision_v21/instrument.py',*client.runtime_files()]
    publish(AUTH,dict(sources=hashes(files),time_ns=time.time_ns(),external=False,promotion=False,
          live=False,training=False,entries=94,scope='Both exported P1 policies. Exact first packet for every entry, all decoded chunk rows, hidden states, veto decision and last flag. Replay does not extrapolate past a different motor action.'))


@contextmanager
def worker(arm):
    check(arm in fit.ARMS[1:],'Unknown PLACE worker')
    data=load(fit.RESULT)
    directory,manifest,context=fit.source()
    if arm=='feedback':directory,manifest=fit.MOTOR,data['feedback']
    with TemporaryDirectory(prefix='p1-finish-') as root:
        place=client.CompletionClient(Path(root),directory,manifest,context,fit.HEAD,data['head'])
        try:yield place
        finally:place.close()


@torch.no_grad()
def reference(models,readout,cache,index):
    x=cache.x
    subset=slice(index,index+1)
    a,e=[torch.stack(items,0).mean(0) for items in zip(
        *(fit.learn.data.predict(m,x,i,subset)[:2] for i,m in enumerate(models)),strict=True)]
    state=x['b'][subset]
    out=readout(state,e)
    check(torch.equal(fit.learn.data.decision(e)==2,fit.learn.data.decision(out)==2),'Changed veto')
    return torch.cat((a.flatten(),out.flatten(),state.flatten(),a.new_zeros(1))).cpu().numpy()


def compare(raw,expected,recorded,same):
    check(raw.shape==expected.shape==(WIDTH,) and np.isfinite(raw).all() and np.array_equal(raw,expected)
          and np.array_equal(raw[88:280],recorded[88:280]) and raw[-1]==recorded[-1]==0,
          'Export changed a command, observation or decision')
    if same:check(np.array_equal(raw[:64],recorded[:64]),'Finish branch altered a motor command')


def entries(cache):
    for s in cache.segments:
        f=fit.practice.STORE/s.key
        verify(f,load(f/'seal.json'))
        motion=unpack(f/'motion.npz')
        info,cmd=load(f/'outcome.json'),load(f/'command.json')
        packet,pix,applied=next(r for r in instrument.packets(f,motion,info,cmd,unpack(f/'images.npz')['crops'])
                                if r[0].stage==2)
        gate=load(f/'admission.json')
        check(info['role']=='actor_rollin_fit' and gate['decision']['admit'] is True and
              gate['tick']==packet.tick and packet.tick==packet.observed,'Wrong initial packet')
        first=np.fromfile(f/'motor.bin',executor.LOG)[packet.tick]
        check(first['stage']==2 and packet.tick<info['transition'] and applied,'Not an original learner entry')
        yield s,packet,pix,gate['measurement']['parameters'][:6],first


def run():
    verify(ROOT,load(AUTH)['sources'])
    cfg=eligible()
    base,cache=fit.old.cache()
    head=fit.readout()
    models=[]
    for i,seed in enumerate(fit.load(fit.PLAN)['seeds']):
        path=fit.MOTOR/f'P1-{seed}'/'place.pt'
        models.append(fit.old.trained.member(path,base[i],dict(authority=digest(fit.AUTH),seed=seed,
                                  version='censored_feedback')))
    actors={}
    table={}
    for arm,nets in (('finish',base),('feedback',models)):
        with worker(arm) as actor:
            actors[arm]=actor.identity
            for s,packet,pixel,obs,logged in entries(cache):
                actor.features=obs
                raw,wire=actor.predict(packet,pixel,START)
                expected=reference(nets,head,cache,s.begin)
                compare(raw,expected,logged['raw'],arm=='finish')
                check(wire==logged['sha'].tobytes().hex(),'Changed wire protocol')
                row=table.setdefault(s.key,dict(wire=wire))
                check(row['wire']==wire and arm not in row,'Different input or repeated entry')
                row[arm]=digest(raw.tobytes())
        print(arm,len(table),flush=True)
    check(len(table)==load(AUTH)['entries']==94 and all(len(r)==3 for r in table.values())
          and set(table)=={r['slot'] for r in cfg['records'] if r['present']}
          and len(set(actors.values()))==2,'Missing source')
    return dict(authority=digest(AUTH),fit=digest(fit.RESULT),entries=table,workers=actors,
                live=False,training=False,external=False,promotion=False,confirmation=False)


def main():
    op=sys.argv[1]
    if op=='register':register()
    elif op=='replay':publish(RESULT,run())
    elif op=='verify':check(load(RESULT)==run(),'Deployment drift')
    else:raise ValueError('Unknown stage')


if __name__=='__main__':main()
