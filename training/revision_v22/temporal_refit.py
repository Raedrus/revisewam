"""M2 final all-parent training and sensory command parity. No live authority."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import sys
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from training.revision_v2.features import robot
from training.revision_v2.contracts import DEST
from training.revision_v2.replay import unpack
from training.revision_v21 import executor,instrument
from training.revision_v21.invocation import START
from . import temporal_jaw as j,temporal_margin as o,jaw_risk as risk,learner_coverage as coverage
from . import temporal_policy as runtime,temporal_client as client,onset_observer as original
from .motion_readout import decode,JawFeature
from .release_actor import predicted_frame
from .contracts import ROOT,HERE,DESIGN,OUT,check,load,digest,verify,hashes,publish,publish_once

PLAN=ROOT/'plans/revision-v22-temporal-refit.json'
AUTH=o.REPORT/'refit-authority.json'
RESULT=o.REPORT/'refit-result.json'
PARITY=o.REPORT/'refit-parity.json'
STORE=OUT/'temporal-refit'


def register():
    cfg=load(PLAN)
    prior=load(risk.RESULT)
    check(cfg['design']==digest(DESIGN) and not STORE.exists() and not RESULT.exists()
          and not any(cfg[k] for k in ('live','external','confirmation','promotion')) and
          prior['authority']==digest(risk.AUTH) and prior['summary']==risk.summary(prior['records'])
          and prior['summary']['permits_refit'],'No eligible change')
    verify(ROOT,load(risk.AUTH)['sources'])
    verify(risk.STORE,prior['checkpoints'])
    _,_,book=o.sources()
    paths=[PLAN,DESIGN,risk.AUTH,risk.RESULT,risk.PLAN,o.PLAN,j.PLAN,j.AUTH,coverage.AUTH,coverage.RESULT,
           HERE/'temporal_refit.py',HERE/'temporal_client.py',HERE/'tests/test_temporal_refit.py',
           HERE/'release_client.py',HERE/'temporal_jaw.py',HERE/'temporal_margin.py',HERE/'jaw_risk.py',
           HERE/'onset_observer.py',ROOT/'training/revision_v21/instrument.py',*client.runtime_files()]
    publish(AUTH,dict(sources=hashes(paths),n=15,sensor=192,sensor_writable=['location','log_scale'],writable=['coefficients'],
                 head=book.head,actor=load(j.AUTH)['parent'],created=time.time_ns(),live=False,
                 external=False,confirmation=False,promotion=False))


def check_source():
    verify(ROOT,load(AUTH)['sources'])
    verify(ROOT,load(risk.AUTH)['sources'])
    check(load(AUTH)['actor']==coverage.s.old.components()[1],'Changed parent')
    torch.set_float32_matmul_precision('highest')
    torch.set_num_threads(1)
    cv2.setNumThreads(1)


def fit_motion(net,arrays,seed,cfg):
    x,y,mask,groups=arrays
    buckets=list(groups.values())
    check(len(buckets)==8 and sum(map(len,buckets))==93 and
          set(dict(net.named_parameters()))=={'location','log_scale'} and
          sum(p.numel() for p in net.parameters())==64,'Unexpected fit scope')
    params=list(net.parameters())
    optimizer=torch.optim.AdamW(params,lr=cfg['lr'],weight_decay=cfg['decay'],fused=True)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,cfg['steps'],eta_min=cfg['floor'])
    generator=torch.Generator(device=x.device).manual_seed(seed)
    for _ in range(cfg['steps']):
        ids=torch.cat([g[torch.randint(len(g),(cfg['per_group'],),device=x.device,generator=generator)]
                       for g in buckets])
        optimizer.zero_grad(set_to_none=True)
        loss=original.nll(net(x[ids]),y[ids],mask[ids])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        optimizer.step()
        schedule.step()


def fit_readout(f,y,weight,buckets,cfg):
    check(len(buckets)==8 and f.shape[2:]==(3,5) and not f.requires_grad,'Unexpected optimization')
    theta=torch.nn.Parameter(JawFeature().coefficients.detach().to(f).expand(3,-1).clone())
    opt=torch.optim.AdamW([theta],lr=cfg['lr'],weight_decay=cfg['decay'],fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,cfg['steps'],eta_min=cfg['floor'])
    check(theta.numel()==load(AUTH)['n'] and load(AUTH)['writable']==['coefficients'],'Scope drift')
    # Precompute independent, equal parent minibatch draws for each P1 member.
    all_ids=[]
    for seed in cfg['seeds']:
        rng=torch.Generator(device=f.device).manual_seed(seed)
        all_ids.append(torch.cat([g[torch.randint(len(g),(cfg['steps'],cfg['per_group']),
                              device=f.device,generator=rng)] for g in buckets],1))
    all_ids=torch.stack(all_ids,-1)
    positions=torch.arange(3,device=f.device)
    by_member=f.transpose(1,2)
    for ids in all_ids:
        opt.zero_grad(set_to_none=True)
        jaw,z=decode(by_member[ids,positions],theta[:,None])
        desired=y[ids]
        err=(jaw-desired)/.020
        loss=F.smooth_l1_loss(err,torch.zeros_like(err),beta=.15,reduction='none')
        loss=loss+.25*F.binary_cross_entropy_with_logits(z,(desired>=.0225).float(),reduction='none')
        value=(weight[ids]*loss).sum(-1).mean()
        value.backward()
        torch.nn.utils.clip_grad_norm_([theta],1.,error_if_nonfinite=True)
        opt.step()
        sched.step()
    return theta.detach()


def parts():
    return [k+'.pt' for k in ('0','1','2','readout')]+['reference.json']


def evidence(examples):
    x,base,q,prev,y,_=j.pack(examples)
    signals=[]
    for i in range(3):
        model=o.TemporalMargin(8).cuda()
        model.load_state_dict(torch.load(STORE/f'{i}.pt',weights_only=True,map_location='cuda'))
        signals.append(model.eval().requires_grad_(False)(x))
    feature=j.features(base,risk.share(torch.stack(signals,-1)),q,prev,'combined')
    return feature,y


def assess(examples,feature,y):
    theta=torch.load(STORE/'readout.pt',map_location='cuda',weights_only=True)
    cmd,_=decode(feature,theta)
    records=[]
    for i,e in enumerate(examples):
        n=len(e[2])
        records.append(dict(key=e[0],n=n,combined=j.metrics(cmd[i,:n],y[i,:n],e[4],e[-1])))
    scores=j.stats(records,'combined')
    passed=bool(scores['exact']>=45 and scores['early']<=13 and scores['spurious']<=1 and
            scores['partial']<15 and scores['suppressed']==scores['reclosure']==0 and
            scores['errors']<=.01*scores['labels'])
    return scores,passed,cmd


def refit(write=False):
    check_source()
    examples,excluded,meta=o.cohort()
    cfg=load(o.PLAN)
    data=original.batch(examples,cfg['history'],False)
    for index,seed in enumerate(cfg['seeds']):
        path=STORE/f'{index}.pt'
        if write and not path.exists():
            torch.manual_seed(seed)
            model=o.TemporalMargin(8).cuda()
            fit_motion(model,data,seed,cfg)
            publish(path,j.j.save_tensor({k:v.cpu() for k,v in model.state_dict().items()}))
        print('motion',index,flush=True)
    all_states=j.archive()
    check([e[0] for e in examples]==[e[0] for e in all_states],'Different sample order')
    feature,y=evidence(all_states)
    path=STORE/'readout.pt'
    if write and not path.exists():
        w=torch.nn.utils.rnn.pad_sequence([risk.at_risk(len(e[2]),e[-1]) for e in all_states],
                                         batch_first=True).cuda()
        theta=fit_readout(feature,y,w,list(data[-1].values()),load(j.PLAN))
        publish(path,j.j.save_tensor(theta.cpu()))
    if write:publish_once(STORE/'reference.json',load(o.reference.RESULT)['reference'])
    check(load(STORE/'reference.json')==load(o.reference.RESULT)['reference'],'Context changed')
    files={k:digest(STORE/k) for k in parts()}
    if write:publish_once(STORE/'bundle.json',files)
    check(load(STORE/'bundle.json')==files,'Different checkpoint')
    stats,passed,_=assess(all_states,feature,y)
    return dict(authority=digest(AUTH),weights=files,scalars=207,stats=stats,passed=passed,
                excluded=excluded,live=False,external=False,promotion=False,confirmation=False)


@contextmanager
def isolated():
    data=load(RESULT)
    check_source()
    check(data['authority']==digest(AUTH) and data['passed'],'No export')
    with TemporaryDirectory(prefix='temporal-place-') as folder:
        actor=client.TemporalClient(Path(folder),*coverage.s.old.components(),STORE,data['weights'])
        try:yield actor
        finally:actor.close()


@torch.inference_mode()
def parity():
    check_source()
    examples=j.archive()
    f,y=evidence(examples)
    stats,ok,commands=assess(examples,f,y)
    check(ok and stats==load(RESULT)['stats'] and not PARITY.exists(),'Ineligible comparison')
    records=[]
    context=runtime.MotionContext(STORE)
    frames=load(STORE/'reference.json')
    with isolated() as actor:
        key=actor.identity
        for i,(slot,group,motion,base,q,prev,truth,on) in enumerate(examples):
            folder=coverage.STORE/slot
            verify(folder,load(folder/'seal.json'))
            trace=unpack(folder/'motion.npz')
            entry=load(folder/'admission.json')
            start=entry['tick']
            readings=entry['measurement']['parameters'][:6]
            xyz=[robot(a)[0] for a in trace['q'][start:start+len(motion)]]
            frame=predicted_frame(frames,readings,np.asarray(DEST,np.float32))
            sequence=[]
            history=None
            previous=xyz[0]
            for at,pos in enumerate(xyz):
                v=runtime.measured_feature(pos,previous,frame)
                check(np.array_equal(v,motion[at]),'Streaming feature discrepancy')
                history=runtime.advance(history,v)
                sequence.append(history)
                previous=pos
            online=context.decoder(torch.as_tensor(np.stack(sequence),device='cuda'),base,q[:,None],prev[:,None])
            reference=commands[i,:len(q)]
            err=float((reference-online).abs().max())
            check(err<=.000002 and torch.equal(reference.mean(1)>=.0225,online.mean(1)>=.0225),
                  'Streaming jaw discrepancy')
            info=load(folder/'outcome.json')
            packet,pix,applied=next(r for r in instrument.packets(folder,trace,info,load(folder/'command.json'),
                     unpack(folder/'images.npz')['crops']) if r[0].stage==2)
            check(applied and packet.tick==start,'Not an opening entry')
            actor.features=readings
            fresh,wire=actor.predict(packet,pix,START)
            original=np.fromfile(folder/'learner.bin',np.float32).reshape(-1,executor.FLOATS)[0]
            # joint.Actors keeps the 280 learned values and places the memory flag at the end.
            check(np.array_equal(fresh[:7],original[:7]) and np.array_equal(fresh[8:280],original[8:280])
                  and original[-1]==fresh[-1],'Arm, event, chunk or hidden state changed')
            delta=abs(float(fresh[7])-float(reference[0].mean()))
            check(delta<=.000002 and (float(fresh[7])>=.0225)==(float(reference[0].mean())>=.0225),
                  'Isolated first request drift')
            records.append(dict(slot=slot,n=len(q),wire=wire,output=digest(fresh.tobytes()),
                                first_error=delta,streaming_error=err))
    check(len(records)==93 and sum(a['n'] for a in records)==20799,'Unverified examples')
    publish(PARITY,dict(authority=digest(AUTH),refit=digest(RESULT),records=records,worker=key,
                max_error=max(max(r['first_error'],r['streaming_error']) for r in records),
                live=False,external=False,confirmation=False,promotion=False))


def main():
    if sys.argv[1]=='register':register()
    elif sys.argv[1]=='fit':
        check(not RESULT.exists(),'Completed')
        result=refit(True)
        publish(RESULT,result)
        print(result['stats'],result['passed'])
    elif sys.argv[1]=='verify':check(refit()==load(RESULT),'Different predictions')
    elif sys.argv[1]=='parity':parity()
    else:raise ValueError('Unknown command')


if __name__=='__main__':main()
