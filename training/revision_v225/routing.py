"""Learn decisions from frozen actors' observations. Never label an unexecuted action as a failure."""
import math
import torch
from torch.nn import functional as F
from training.revision_v2.contracts import DEST,TICKS,check
from training.revision_v21.relabel import fingerprint
from training.revision_v22.planning import describe,Ledger
from .common import PANEL
from .learn import DEV,seed_all,adam,update,owner_weights
from . import models as M

HORIZON=sum(TICKS)
ACTIONS=torch.as_tensor([a.normalized().tolist() for a in PANEL],dtype=torch.float32)


def descriptor(j,ix,resume,tick):
    a=ACTIONS[ix].tolist() if j==0 else [0.,0.]
    return [float(j==i) for i in range(3)]+a+list(DEST)+[float(resume),(HORIZON-tick)/HORIZON]


def prepare(rows,index,head,role):
    check(rows and all(r['role']==role for r,x in rows) and role in ('route_fit','route_cal'),'Wrong routing role')
    ds=[]
    for r,data in rows:
        used=data['used']
        n=len(used)
        check(n>=2 and len(data['visual'])==n,'No actual transitions')
        # The only persistent fixture information is its pre-motion camera crop.
        with torch.no_grad():
            x,y=data['station']
            g=head.fixture(x[None].to(DEV),y[None].to(DEV))[1][0].cpu()
        entries=[]
        times=[]
        effects=[]
        for j in range(3):
            part=torch.where(used==j)[0]
            if not len(part):continue
            first=int(part[0])
            end=min(int(part[-1])+1,n-1)
            ix=data['chosen'] if j==0 else 0
            effect=torch.zeros(64)
            if str(j) in data['menus']:
                effect=M.summary(data['menus'][str(j)]['predictions'][index],'main')[ix]
            for k in part.tolist():
                tick=int(data['ticks'][k])
                nxt=min(k+1,n-1)
                # Actual next sensor exposure for continuations. At initiation, predict a full skill.
                if k==first:nxt=end
                desc=descriptor(j,ix,k!=first,tick)
                ready=data['branch']['admission'] if j<2 else 1.
                b=(1 if ready else 0) if nxt==end else 2
                entries.append((k,nxt,desc,b,float(data['ticks'][nxt]-tick)/HORIZON))
                effects.append(effect)
                if k==first:times.append(k)
        check([x[0] for x in entries]==list(range(len(entries))) and times,'Missing command prefix')
        ds.append(dict(data=data,context=g,starts=times,obs=torch.tensor([e[2] for e in entries]),
            nxt=torch.tensor([e[1] for e in entries]),branch=torch.tensor([e[3] for e in entries]),
            duration=torch.tensor([e[4] for e in entries]),fx=torch.stack(effects)))
    return ds


def fit_direct(rows,seed,params):
    check(all(r['role']=='route_fit' for r,x in rows),'Direct model requires route_fit')
    seed_all(seed)
    v=torch.stack([x['visual'][0] for r,x in rows]).to(DEV)
    goals=ACTIONS.to(DEV).unsqueeze(0).expand(len(v),7,2)
    ids=torch.tensor([x['chosen'] for r,x in rows],device=DEV)
    y=torch.tensor([x['branch']['clear'] for r,x in rows],device=DEV)
    model=M.Direct().to(DEV)
    model.initialize(v)
    opt=adam(model,params['rate'])
    weights=owner_weights([r for r,x in rows])
    for _ in range(params['direct_steps']):
        logits=model(v,goals).gather(1,ids[:,None]).flatten()
        loss=(F.binary_cross_entropy_with_logits(logits,y,reduction='none')*weights).sum()
        update(opt,loss)
    # Fixed and nearest-neighbor competitors have identical fit access.
    means=torch.stack([y[ids==j].mean() for j in range(7)])
    check(means.isfinite().all(),'Missing action support')
    return M.seal(model),dict(keys=v.cpu(),chosen=ids.cpu(),outcome=y.cpu(),means=means.cpu())


def retrieve(memory,visual):
    v=visual.reshape(1,-1).cpu()
    d=(memory['keys'].flatten(1)-v).square().mean(1)
    values=[]
    for j in range(7):
        ix=torch.where(memory['chosen']==j)[0]
        best=ix[torch.argmin(d[ix])]
        values.append(memory['outcome'][best])
    return torch.stack(values)


def fit_router(rows,cal,index,seed,head,params):
    seed_all(seed)
    ds=prepare(rows,index,head,'route_fit')
    net=M.Router().to(DEV)
    opt=adam(net,params['rate'])
    rng=torch.Generator().manual_seed(seed)
    weights=owner_weights([r for r,x in rows],device='cpu')
    logs=[]
    def rand(n):return int(torch.randint(n,(),generator=rng))
    # The last exposure of a short history is the query. Only that prefix enters the GRU.
    # Include cold starts at measured lift and station boundaries plus interrupted histories.
    for step in range(params['steps']):
        w=(1,4,8,16)[step%4]
        batch=[]
        for ix in torch.multinomial(weights,params['batch'],replacement=True,generator=rng).tolist():
            d=ds[ix]
            data=d['data']
            n=len(d['obs'])
            k=(d['starts'][rand(len(d['starts']))] if w==1 or not rand(3) else rand(n))
            k=max(min(w-1,n-1),k)
            inds=torch.arange(k-w+1,k+1).clamp_min(0)
            nxt=int(d['nxt'][k])
            batch.append((d,inds,k,nxt))
        def rows_of(key):
            return torch.stack([d['data'][key][torch.cat((ii,ii.new_tensor([n])))] for d,ii,k,n in batch]).to(DEV)
        vision,hand,body=rows_of('visual'),rows_of('detail'),rows_of('body')
        hand=hand.permute(0,1,4,2,3).float()/255.
        flags=rows_of('flags')
        used=rows_of('used')
        z=net.encode(vision[:,:w],hand[:,:w],body[:,:w])
        state=z['state'][:,-1]
        # Cold successor target, detached. No later observation enters a prefix.
        terminal=net.encode(vision[:,w:],hand[:,w:],body[:,w:])
        goal=terminal['state'][:,0].detach()
        def get(key):return torch.stack([d[key][k] for d,ii,k,n in batch]).to(DEV)
        outputs=net.imagine(state,get('obs')[:,None],get('fx')[:,None])
        succ=outputs['successor'][:,0]
        context=torch.stack([d['context'] for d,ii,k,n in batch]).to(DEV)
        proposal=net.option.intent(state,context,state.new_tensor([DEST]).expand(len(state),3))
        choice=F.cross_entropy(z['choice'].flatten(0,1),used[:,:w].flatten())
        choice=choice+.3*F.cross_entropy(terminal['choice'][:,0],used[:,w])
        predicates=F.binary_cross_entropy_with_logits(z['predicates'],flags[:,:w])
        success=state.new_tensor([d['data']['branch']['clear'] for d,ii,k,n in batch])
        intent=net.option.intent.likelihood(proposal,used[:,w-1],get('obs')[:,3:5])
        direct=F.binary_cross_entropy_with_logits(outputs['direct'][:,0],success)
        progress=F.binary_cross_entropy_with_logits(z['completion'][:,-1],success)
        branch=F.cross_entropy(outputs['branch'][:,0],get('branch'))
        duration=F.smooth_l1_loss(outputs['duration'][:,0],get('duration'))
        transition=F.smooth_l1_loss(succ,goal)
        forecast=F.binary_cross_entropy_with_logits(net.probe(succ),flags[:,w])
        continuation=F.binary_cross_entropy_with_logits(net.option.continuation(succ).flatten(),success)
        loss=choice+.25*intent+predicates+.25*direct+.1*progress+.4*branch+duration+.5*transition+.25*forecast+.25*continuation
        update(opt,loss)
        if step in (0,params['steps']-1):logs.append([float(x.detach()) for x in (loss,choice,transition,branch)])
    M.seal(net)
    stats=calibrate(net,prepare(cal,index,head,'route_cal'))
    return net,dict(trace=logs,calibration=stats,trained=fingerprint(net),history='cold,4,8,16')


@torch.no_grad()
def calibrate(net,ds):
    """Empirical entry floor. No risk guarantee and no outcome labels used."""
    scores=[[] for _ in range(3)]
    for d in ds:
        x=d['data']
        z=net.encode(x['visual'][None].to(DEV),x['detail'][None].to(DEV).permute(0,1,4,2,3).float()/255.,
                     x['body'][None].to(DEV))
        for k in d['starts']:
            j=int(x['used'][k])
            # Both cold and uninterrupted support on separate parents.
            h=x['detail'][k:k+1][None].to(DEV).permute(0,1,4,2,3).float()/255.
            cold=net.encode(x['visual'][k:k+1][None].to(DEV),h,x['body'][k:k+1][None].to(DEV))
            scores[j].extend([float(z['choice'][0,k].softmax(0)[j]),float(cold['choice'][0,0].softmax(0)[j])])
    check(all(scores),'No entry calibration for a skill')
    limits=[max(.01,min(.15,.5*min(xs))) for xs in scores]
    net.floor.copy_(net.floor.new_tensor(limits))
    return dict(entries=[len(v)//2 for v in scores],floor=limits,minima=list(map(min,scores)))
