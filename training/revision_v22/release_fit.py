"""Registered P1 initialization. A fit-only screen for subsequent learner roll-ins."""
import io
import sys
import time
import cv2
import torch
from torch.nn import functional as F
from training.revision_v2.features import dino
from training.revision_v2.imitate import mini
from training.revision_v21.contracts import OUT as PARENT
from . import clearance_demo as d,signed_demo as signed,release_data as data
from .release_actor import ReleaseActor
from .contracts import ROOT,HERE,REPORT,OUT,DESIGN,load,check,digest,hashes,verify,publish,publish_once

PLAN=ROOT/'plans/revision-v22-placement-clone.json'
LOCK=d.DESTINATION/'clone-authority.json'
FROZEN=d.DESTINATION/'clone-fit.json'
BUNDLE=OUT/'release-fit'
LINEAGE=REPORT/'motor-training-audit.json'


def original(seed):
    return PARENT/'actors'/('P1-'+str(seed))/'place.pt'


def register():
    cfg=load(PLAN)
    check(not BUNDLE.exists() and not FROZEN.exists() and cfg['design']==digest(DESIGN)
          and cfg['role']=='demo_fit' and cfg['seeds']==[21341,21342,21343] and
          cfg['arms']==['original_frame','optical_frame'] and not any(
          cfg[k] for k in ('live','promotion','external','confirmation')),'Invalid authority')
    records,context=data.sources()
    check(context['arm'] in d.teacher.ARMS and len(records)==56,'Unverified fit source')
    files=[LINEAGE,PLAN,DESIGN,signed.PROBE,signed.AUTH,signed.RESULT,signed.ledger.locked(signed.CYCLE),
           HERE/'release_actor.py',HERE/'release_fit.py',HERE/'release_data.py',
           HERE/'tests/test_release_fit.py',HERE/'tests/test_release_actor.py']
    for pkg,names in [('revision_v2','features control_data sensors actors imitate'),
                      ('revision_v21','actors corrections events')]:
        files.extend(ROOT/'training'/pkg/(name+'.py') for name in names.split())
    for seed in cfg['seeds']:
        path=original(seed)
        check(load(LINEAGE)['place']['members'][path.parent.name]==digest(path),'Wrong P1 member')
        files.append(path)
    publish(LOCK,dict(sources=hashes(files),records=records,role='demo_fit',time_ns=time.time_ns(),
                      variant=context['arm'],promotion=False,live=False,external=False))


def loss(model,x):
    action,logits,opening=model(x)
    truth=x['chunk']
    err=action[...,:7]-truth[...,:7]
    change=err@x['j'].transpose(-1,-2)
    def robust(x):
        return F.smooth_l1_loss(x,torch.zeros_like(x),beta=.15,reduction='none')
    scale=err.new_tensor([.006,.006,.006,.04,.04,.04])
    motion=robust(err/.025).mean(-1)+robust(change/scale).mean(-1)
    jaw=robust((action[...,7]-truth[...,7])/.020)
    opening_loss=F.binary_cross_entropy_with_logits(opening,(truth[...,7]>.0225).float(),reduction='none')
    events=F.cross_entropy(logits.flatten(0,-2),x['events'].flatten(),weight=err.new_tensor(
           [1.,45.,45.]),reduction='none').reshape_as(jaw)
    body=((motion+jaw+.25*opening_loss)*x['weight']).sum((1,2))
    finish=(events*x['event_weight']).sum((1,2))
    return (body+.1*finish).mean()


def fit_one(model,dataset,cfg,seed,queries=None):
    torch.manual_seed(seed+700000)
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=cfg['lr'],weight_decay=cfg['weight_decay'],fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,cfg['steps'],eta_min=cfg['floor'])
    model.train()
    def part(batch,size):
        ids=torch.randint(len(batch['goal']),(size,),device='cuda')
        return loss(model,mini(batch,ids,True,cfg['noise']))
    for t in range(cfg['steps']):
        opt.zero_grad(set_to_none=True)
        value=part(dataset,cfg['batch'])
        if queries is not None:
            value=(value+part(queries,cfg['batch']))*.5
        value.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        sched.step()
        if (t+1)%600==0:print(seed,t+1,float(value.detach()),flush=True)
    f=io.BytesIO()
    torch.save({k:v.cpu() for k,v in model.state_dict().items()},f)
    return f.getvalue()


@torch.no_grad()
def report(models,batch):
    x=mini(batch,torch.arange(len(batch['goal']),device=batch['goal'].device),False)
    preds=[net.eval()(x) for net in models]
    a,e=[torch.stack([p[i] for p in preds]).mean(0)[:,:,0] for i in (0,1)]
    valid=x['mask'][:,:,0]
    post=valid & (x['opened']>0)
    request=(x['chunk'][:,:,0,7]>=.0225)&valid
    opens=(a[...,7]>=.0225)&valid
    target=(x['events'][:,:,0]==1)&valid
    finish=(e.argmax(-1)==1)&valid
    expected=int(request.any(1).sum())
    observed=int((opens.any(1)&request.any(1)).sum())
    ended=int((finish.any(1)&target.any(1)).sum())
    mae=float((a[...,:7]-x['chunk'][:,:,0,:7])[valid].abs().mean()*1000)
    passed=bool(expected and observed>=.9*expected and target.any() and ended>=.9*int(target.any(1).sum())
                and int(post.sum()) and int((opens&post).sum())>=.99*int(post.sum()) and mae<2.)
    return dict(episodes=len(a),arm_mae_mrad=mae,request_episodes=expected,with_request=observed,
                target_finish=int(target.any(1).sum()),with_finish=ended,rows=int(valid.sum()),
                post_rows=int(post.sum()),post_reclosed=int((~opens&post).sum()),
                premature_finish=int((finish&~request).sum()),extra_open_rows=int((opens&~request).sum()),
                withheld_rows=int((~opens&request).sum()),passed=passed)


def fit():
    auth=load(LOCK)
    verify(ROOT,auth['sources'])
    cfg=load(PLAN)
    records,context=data.sources()
    check(auth['records']==records and auth['variant']==context['arm'],'Changed fit cohort')
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    cv2.setNumThreads(1)
    episodes=data.demonstrations(records,context['model'],dino())
    batch=data.prepare(episodes)
    print('Imitation',len(episodes),tuple(batch['mask'].shape),flush=True)
    summary={}
    for arm in cfg['arms']:
        x=dict(batch)
        if arm=='original_frame':del x['estimate']
        models=[]
        files={}
        for seed in cfg['seeds']:
            torch.manual_seed(seed)
            net=ReleaseActor()
            net.load_state_dict(torch.load(original(seed),weights_only=True,map_location='cpu'))
            net.cuda()
            path=BUNDLE/arm/('P1-'+str(seed))/'place.pt'
            marker=path.parent/'started.json'
            stamp=dict(authority=digest(LOCK),arm=arm,seed=seed)
            if not marker.exists():
                publish(marker,stamp)
                publish(path,fit_one(net,x,cfg,seed))
                publish(path.parent/'done.json',dict(stamp,checkpoint=digest(path)))
            check(load(marker)==stamp and load(path.parent/'done.json')==dict(stamp,checkpoint=digest(path)),
                  'Interrupted or invalid member')
            net.load_state_dict(torch.load(path,map_location='cuda',weights_only=True))
            models.append(net.eval().requires_grad_(False))
            files[str(path.relative_to(BUNDLE/arm))]=digest(path)
        for m in models[1:]:
            for key,value in models[0].state_dict().items():
                if key.startswith(('cnn.','visual.','desc_')):
                    check(torch.equal(value,m.state_dict()[key]),'Changed shared vision')
        summary[arm]=dict(weights=files,teacher_forced=report(models,x))
        publish_once(BUNDLE/arm/'bundle.json',files)
        print(arm,summary[arm]['teacher_forced'],flush=True)
    publish(FROZEN,dict(authority=digest(LOCK),summary=summary,assigned=len(records),examples=len(episodes),
            rollin_prerequisite=summary['optical_frame']['teacher_forced']['passed'],promotion=False,
            actor_qualified=False,live=False))


if __name__=='__main__':
    {'register':register,'fit':fit}[sys.argv[1]]()
