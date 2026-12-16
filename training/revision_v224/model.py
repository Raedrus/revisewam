"""Sensor-only two-timescale predictor. No paths, task layouts or execution service."""
from dataclasses import replace,fields
import math
import torch
from torch.nn import functional as F
from training.revision_v2.contracts import check,TICKS
from training.revision_v2.state_consistency import pose
from training.revision_v2.sensors import Q_MAX,Q_MIN
from training.revision_v21 import bridge,rollout

NAMES=('blind','command','direct','fast','slow','combined','shuffled','hidden')
WIDTH=9
KNOTS=6
OUTCOMES=('midpoint_px','gap_mm','tip_mm','ticks','accepted','unresolved')


def subset(s,idx):
    return replace(s,**{f.name:getattr(s,f.name)[idx] for f in fields(s) if f.name!='skill'})


def standard(x):
    return x.mean(0),x.std(0,unbiased=False).clamp_min(.05)


def embedding(spec,x):
    u=((x-spec['mu'])/spec['sd']).clamp(-4,4)
    u=u/math.sqrt(u.shape[1])
    h=(u@spec['directions']).tanh()/8.
    return torch.cat([torch.ones_like(u[:,:1]),u,h],1)


def ridge(x,y,weights,seed,penalty=.01):
    """Mean-centered target. Per-output validity is independent of every other head."""
    check(len(x)==len(y)==len(weights) and weights.ndim==1 and (weights>0).all()
          and torch.isfinite(x).all() and not torch.isinf(y).any(),'Invalid fit batch')
    g=torch.Generator().manual_seed(seed)
    mu,sd=standard(x)
    spec=dict(mu=mu,sd=sd,directions=torch.randn((x.shape[1],64),generator=g))
    z=embedding(spec,x).double()
    w=weights.double()
    use=y.isfinite()
    masks,key=torch.unique(use.T,dim=0,return_inverse=True)
    beta=z.new_zeros(z.shape[1],y.shape[1])
    for k,mask in enumerate(masks):
        check(mask.any(),'No measured target')
        a=z[mask]
        b=y[mask][:,key==k].double()
        wt=w[mask]/w[mask].mean()
        avg=(wt[:,None]*b).sum(0)/wt.sum()
        # Dual and primal forms are identical. The small-sample dual avoids large inversions.
        sol=a.T@torch.linalg.solve(a@a.T+torch.diag(penalty/wt),b-avg)
        sol[0]+=avg
        beta[:,key==k]=sol
    return dict(spec,beta=beta.float())


def apply(model,x):
    return embedding(model,x)@model['beta']


def timing(q,fk,skill):
    """Training and post-lock scoring only. Each index denotes a measured successor."""
    pos=fk(q)[0]
    def first(mask):
        at=mask.nonzero().flatten()
        return int(at[0])+1 if len(at) else 0
    if skill==0:
        closed=first(q[1:,7:].sum(1)<.035)
        low=pos[1:,2]<.04
        after=low.long().cumsum(0)>0
        rise=first(after&(pos[1:,2]>=.05))
        return [closed,rise]
    speed=pos[:,:2].diff(dim=0).norm(dim=1)
    if not len(speed) or speed.max()<1.e-5:return [0,0]
    k=int(speed.argmax())
    dec=first((torch.arange(len(speed))>k)&(speed<=.5*speed[k]))
    return [k+1,dec]


def fit_times(x,t,weights,skill):
    mu,sd=standard(x)
    keys=(x-mu)/sd
    classes=F.one_hot(t,TICKS[skill]+1).float()
    return dict(mu=mu,sd=sd,keys=keys,classes=classes,weights=weights)


def time_distribution(spec,x):
    q=(x-spec['mu'])/spec['sd']
    d=(q[:,None]-spec['keys'][None]).square().mean(-1)
    p=(spec['weights'].log()-d/.15).softmax(1)
    return torch.einsum('ij,jkt->ikt',p,spec['classes'])


def event_windows(probs,cap):
    # The distributions include absence at bin zero. Use a conditional median for event time.
    missing=probs[:,:,0]>=.5
    cdf=probs[:,:,1:].cumsum(2)
    center=(cdf<(.5*(1-probs[:,:,:1]))).sum(-1).add(1).clamp(max=cap)
    loc=center.masked_fill(missing,0)
    one=F.one_hot(loc,cap+1).float()
    raw=bridge.regions(one,[cap]*len(probs),WIDTH)
    intervals=[]
    for windows in raw:
        merged=[]
        for region,lo,hi in windows:
            if merged and lo<=merged[-1][2]:
                j,k,last=merged[-1]
                merged[-1]=(j,k,max(last,hi))
            else:merged.append((region,lo,hi))
        intervals.append(merged)
    return loc,intervals


def context(s):
    # Keep the full commanded pose in the predictor. GRASP observation memory never takes a goal.
    z=s.inputs()
    if s.skill==0:
        z=torch.cat([z,s.goal[:,-2:].repeat(1,8)],1)
    return z


def command(s):
    return s.goal[:,-2:] if s.skill==0 else s.goal


def blind(s):
    # In CARRY the measured hand is already available. There is no alternative destination.
    return s.inputs()[:,:-s.goal.shape[1]]


def code(s):
    return torch.cat((s.actor[:,0],s.q,s.visual,s.previous,
                      s.valid[:,None].float(),s.done[:,None].float()),1)


def jump_target(inputs,seg,lo,start):
    """The six samples of actor input reconstruct a longer measured interval during fit."""
    d=seg.data
    n=lo-start
    if n>0:
        span=inputs[start+1:lo+1]
        check(len(span)==n,'Crossed training boundary')
        knots=F.interpolate(span.T[None],size=KNOTS,mode='linear',align_corners=True)[0].T
    else:knots=inputs.new_zeros(KNOTS,56)
    return torch.cat((knots.flatten(),d['history'][lo].flatten(),d['previous'][lo],d['visual'][lo],
                      d['actor'][lo,:40],d['severe'][lo:lo+1].float()))


def jump_key(context,region,start,length,skill):
    return torch.cat((context,context.new_tensor([[region,start/TICKS[skill],length/TICKS[skill]]])),1)


def predict_jump(s,actor,fk,encoded,decoder,region,start,length,regress=False):
    check(len(s.q)==1 and length>0 and not actor.training and not any(p.requires_grad for p in actor.parameters()),
          'Frozen single-skill jump')
    y=apply(decoder,jump_key(encoded,region,start,length,s.skill))
    k,h,u,v,alternative,severe=y.split([KNOTS*56,45,9,24,40,1],1)
    lo=u.new_tensor([*Q_MIN,0.,0.])
    hi=u.new_tensor([*Q_MAX,.04,.04])
    h=h.reshape(1,5,9).clamp(lo,hi)
    u=u.clamp(lo,hi)
    q=h[:,-1]
    age=(s.phase+length)%3 if int(s.phase[0])+length>=3 else s.age+length
    if int(s.phase[0])+length<3:v=s.visual
    if regress:hidden=alternative
    else:
        hidden,_,_=bridge.advance(actor,s.actor[:,0,:40].contiguous(),k.reshape(1,KNOTS,56),
                                  s.age.new_tensor([length]))
    xyz=pose(fk,q)
    b=torch.cat([hidden,(xyz-actor.pose_mean)/actor.pose_scale,(xyz-pose(fk,h[:,-2]))/actor.vel_scale,
           q[:,7:]/.04,u[:,7:]/.04,(s.context[:,:6]-actor.pose_mean)/actor.pose_scale,
           (s.context[:,6:]-actor.pose_mean[:2])/actor.pose_scale[:2]],1)
    check(torch.isfinite(y).all() and torch.isfinite(b).all(),'Invalid predicted state')
    return replace(s,history=h,actor=b[:,None],previous=u,visual=v.clamp(-1,1),phase=(s.phase+length)%3,
                   age=age,severe=severe.flatten().round().clamp(0,4).long())


def imagined(s,actor,fk,fast,timing_model,decoder,regress=False):
    """No measured endpoints, future durations, event positions, or future frames are arguments."""
    x=context(s)
    times,windows=event_windows(time_distribution(timing_model,x),TICKS[s.skill])
    summaries=[]
    stamps=[]
    for i,regions in enumerate(windows):
        current=subset(s,slice(i,i+1))
        tick=0
        count=0
        effects=[]
        for r,lo,hi in regions:
            if current.done.any():break
            if lo>tick:
                current=predict_jump(current,actor,fk,x[i:i+1],decoder,r,tick,lo-tick,regress)
                tick=lo
            pre=code(current)
            for _ in range(lo,hi):
                if current.done.any():break
                current,_=rollout.step([actor],fk,fast,current)
                count+=1
                tick+=1
            effects.append(torch.cat([code(current),code(current)-pre],1))
        while len(effects)<2:effects.append(x.new_zeros(1,216))
        check(count<=2*WIDTH,'Exceeded micro budget')
        summaries.append(torch.cat(effects,1))
        stamps.append(count)
    return torch.cat(summaries),times,stamps


def fast_only(s,actor,fk,local):
    current=s
    summary=[]
    for _ in range(2):
        before=code(current)
        for _ in range(WIDTH):
            current,_=rollout.step([actor],fk,local,current)
        summary.extend([code(current),code(current)-before])
    return torch.cat(summary,1)


def features(s,actor,fk,fast,model):
    x=context(s)
    fast_state=fast_only(s,actor,fk,fast)
    combined,when,ticks=imagined(s,actor,fk,fast,model['timing'],model['gap'])
    alternative,_,_=imagined(s,actor,fk,fast,model['timing'],model['gap'],True)
    slow=apply(model['state'],x)
    base=torch.cat((x,slow,when.float()/TICKS[s.skill]),1)
    arms={'blind':blind(s),'command':command(s),'direct':x,'fast':torch.cat((x,fast_state),1),
          'slow':base,'combined':torch.cat((base,combined),1),'hidden':torch.cat((base,alternative),1)}
    return arms,combined,when,ticks,slow


def decode(pred):
    check(torch.isfinite(pred).all(),'Invalid outcome prediction')
    value=pred.clone()
    value[:,3]=value[:,3].clamp_min(1)
    value[:,4:6]=value[:,4:6].clamp(0,1)
    value[:,4:6]/=value[:,4:6].sum(1,keepdim=True).clamp_min(1)
    return value


@torch.no_grad()
def forecast(s,actor,fk,fast,model):
    check(type(s) is rollout.State21 and not actor.training and not fast.training and
          len(s.q)==(7 if s.skill==0 else 1),'Causal menu required')
    arms,detail,times,ticks,state=features(s,actor,fk,fast,model)
    # A cyclic exchange keeps the candidate entry, slow prediction and evaluation head fixed.
    # For CARRY there is one real destination, so no action-swap evidence can be earned.
    if s.skill==0:
        arms['shuffled']=torch.cat((arms['slow'],detail.roll(1,0)),1)
    result={}
    for name,v in arms.items():
        if name=='command':prediction=model['lookup']
        else:prediction=apply(model['heads']['combined' if name=='shuffled' else name],v)
        mass=prediction[:,8:].clamp_min(0)
        total=mass.sum(1,keepdim=True)
        mass=torch.where(total>0,mass/total.clamp_min(1.e-8),torch.full_like(mass,.25))
        result[name]=torch.cat([decode(prediction[:,:6]),prediction[:,6:7],prediction[:,7:8].clamp(0,1),mass],1).tolist()
    return dict(arms=result,events=times.tolist(),ticks=ticks,state=state.tolist())
