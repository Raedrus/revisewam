"""Audit repair. Match deployment GEMM shapes and camera batch size exactly."""
from unittest.mock import patch
import time
import sys
import numpy as np
import torch
from training.revision_v2.features import vision
from . import withdrawal_probe as probe
from .contracts import HERE,ROOT,OUT,check,load,digest,verify,hashes,publish

AUTH=probe.s.REPORT/'withdrawal-sequential-authority.json'
RESULT=probe.s.REPORT/'withdrawal-sequential-result.json'
LOG=OUT/'stability/logs/withdrawal.log'


def register():
    verify(ROOT,load(probe.AUTH)['sources'])
    check('ValueError: Factual control mismatch' in LOG.read_text() and
          not probe.RESULT.exists() and not RESULT.exists(),'Different failure')
    files=[probe.AUTH,probe.PLAN,LOG,HERE/'withdrawal_sequential.py',
           HERE/'withdrawal_probe.py',HERE/'release_worker.py',ROOT/'training/revision_v2/features.py']
    publish(AUTH,dict(sources=hashes(files),initial=digest(probe.AUTH),created=time.time_ns(),
           change='Match the original one-exposure vision batch and per-tick GRU and motor calls. '
                  'Log original batched discrepancy. Same inputs, hypotheses, population and checks.',
           live=False,external=False,confirmation=False,promotion=False,training=False))


def single(net,frames):
    return tuple(np.concatenate(v) for v in zip(*(vision(net,f[None]) for f in frames),strict=True))


def sequential(models,x):
    ctx=models[0].context(x['pixel'],x['xyz'][:,0],x['goal'])
    h=[None]*3
    cmds=[]
    logits=[]
    last=None
    for t,i in enumerate(x['idx'][0].tolist()):
        if last!=i:
            visual=models[0].encode_vision(x['desc'][i:i+1],x['spatial'][i:i+1].float())
            last=i
        args=tuple(x[k][:,t:t+1].float() for k in ('q','prev','xyz','velocity','dq','age'))
        u,e=[],[]
        for k,model in enumerate(models):
            z,h[k]=model.observe(*args,visual[:,None],ctx[:,None],x['opened'][:,t:t+1],h[k])
            a,y,_=model.head(z[:,0],x['goal'],x['pinv'][:,t],x['estimate'])
            u.append(a)
            e.append(y)
        cmds.append(torch.stack(u).mean(0)[0,0])
        logits.append(torch.stack(e).mean(0)[0,0])
    return torch.stack(cmds).cpu().numpy(),torch.stack(logits).cpu().numpy()


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    probe.j.cv2.setNumThreads(1)
    verify(ROOT,load(AUTH)['sources'])
    verify(ROOT,load(probe.AUTH)['sources'])
    rows,mapping=probe.study.approved()
    models,frame=probe.j.diagnosis.load_models()
    net=probe.j.dino()
    records=[]
    comparison=[]
    old=probe.predicted
    for row in rows:
        slot=row['slot']
        rec=mapping[slot]
        def compare(models,x):
            cmd,logits=old(models,x)
            log=np.fromfile(probe.s.STORE/slot/'learner.bin',np.float32).reshape(-1,probe.executor.FLOATS)
            comparison.append(dict(slot=slot,max_abs=float(np.max(np.abs(cmd-log[:len(cmd),:8]))),
                decision_flips=int((probe.codes(logits)!=probe.codes(log[:len(cmd),64:67])).sum())))
            return cmd,logits
        if rec['place']:
            # Factual branch only. Do not run any changed histories on the batched model.
            class Recorded(Exception):pass
            def stop(models,x):
                compare(models,x)
                raise Recorded()
            with patch.object(probe,'predicted',stop):
                try:probe.episode(row,rec,net,models,frame)
                except Recorded:pass
        with patch.object(probe,'predicted',sequential),patch.object(probe.j.data,'vision',single):
            result=probe.episode(row,rec,net,models,frame)
        records.append(result)
        print(len(records),result.get('delta'),flush=True)
    stats=probe.summary(records)
    publish(RESULT,dict(summary=stats,batched=comparison,records=records,authority=digest(AUTH),
             live=False,external=False,promotion=False,training=False,confirmation=False))
    print(stats)


if __name__=='__main__':{'register':register,'run':run}[sys.argv[1]]()
