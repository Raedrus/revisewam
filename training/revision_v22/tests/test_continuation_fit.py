import numpy as np
import pytest
import torch
from training.revision_v22 import continuation as task,continuation_data as states
from training.revision_v22 import continuation_metrics as metrics,continuation_fit as fit
from training.revision_v22 import continuation_learn as learn,coord_data as data
from training.revision_v22.release_actor import ReleaseActor
from training.revision_v22.lip_launch import missing


def trajectory(aborted=False):
    t=np.arange(34,46)
    q=np.zeros((12,9),np.float32)
    q[:,7:]=.011
    previous=q.copy()
    previous[:,7:]=.002
    labels=np.zeros(10,task.SUPERVISION)
    labels['tick']=t[2:]
    labels['motion']=True
    labels['desired'][:,7:]=.04
    labels['phase']=b'request'
    if aborted:
        labels['phase'][-1]=b'closed_ascent'
        labels['motion'][-1]=False
        labels['desired'][-1]=0.
        labels['event'][-1]=2
    else:
        q[8:,7:]=.04
        previous[7:,7:]=.04
        labels['phase'][5:]=b'dwell'
        labels['phase'][7:]=b'withdraw'
        labels['phase'][-1]=b'finish'
        labels['event'][-1]=1
    return t,q,previous,labels


def test_refusal_never_becomes_a_motor_target_and_no_future_inputs():
    for module in (fit,learn,metrics,states):assert not missing(module)
    t,q,u,labels=trajectory()
    y=states.supervision(t,q,u,labels)
    assert not y['mask'][:2].any() and y['mask'][2:,0].all()
    assert (y['chunk'][2:,0,7]==np.float32(.04)).all() and (u[2:7,7:]==np.float32(.002)).all()
    assert not y['opened'][:8].any() and y['opened'][8:].all()
    assert (y['phase'][2:8]==states.WAIT).all() and y['phase'][8]==states.DWELL
    r=states.supervision(*trajectory(True))
    for name in y:assert np.array_equal(y[name][:7],r[name][:7])
    assert r['events'][-1,0]==2 and not r['mask'][-1].any()
    labels['desired'][0,7:]=.002
    with pytest.raises(ValueError):states.supervision(t,q,u,labels)


def test_premature_or_motionless_policy_has_no_continuation_credit():
    y=states.supervision(*trajectory())
    x=y['chunk'][:,0]
    x[9:,2]=.005
    j=np.zeros((len(x),6,7))
    j[:,2,2]=1.
    e=np.zeros((len(x),3))
    e[:,0]=1
    e[-1,1]=2
    def evaluate(a):return metrics.measure(a,e,y['phase'],y['opened'],np.ones(len(x))*.1,x,j)
    assert evaluate(x)['withdraw'] and evaluate(x)['finish'] and evaluate(x)['wait_error']==0
    idle=x.copy()
    idle[:,2]=0.
    assert not evaluate(idle)['withdraw']
    e[4,2]=2.
    assert evaluate(x)['premature'] and not evaluate(x)['withdraw'] and not evaluate(x)['finish']


def cache(demo):
    rows=[]
    for g in ('one','two','three','four'):
        for arm in (('demo',) if demo else ('prompt','delayed')):
            n=12
            x={a:torch.from_numpy(b) for a,b in states.supervision(*trajectory(arm=='delayed')).items()}
            x.update(b=torch.rand(n,3,64),frame=torch.randn(n,6)*.01,pinv=torch.randn(n,7,6)*.1,
                     j=torch.rand(n,6,7),prior=torch.rand(n,3,8)*.002,old_event=torch.rand(n,3,3),
                     opening_logit=torch.rand(n,3))
            rows.append((g+arm,g,arm,x))
    return data.collect(rows,[])


def test_only_teacher_suffix_and_hold_influence_their_permitted_channels():
    parent=ReleaseActor().eval().requires_grad_(False)
    cfg=dict(fit.load(fit.PLAN),steps=2)
    model,params=learn.old.initialize(parent,cfg)
    x=cache(False)
    veto=torch.where(x.x['phase']==states.ABORT)[0]
    learn.practice_loss(model,x.x,1,veto).backward()
    assert model.event.weight.grad.abs().sum()>0 and model.motor.weight.grad.abs().sum()==0
    warm=torch.where(x.x['phase']==states.PREFIX)[0]
    before=learn.practice_loss(model,x.x,0,warm)
    x.x['chunk'][warm]=30.
    assert torch.equal(before,learn.practice_loss(model,x.x,0,warm))
    for arm in ('prompt_only','paired'):
        m=learn.fit(parent,0,21341,cache(True),x,'two',arm,cfg)
        assert torch.equal(parent.memory.weight_hh_l0,m.memory.weight_hh_l0)
        assert not torch.equal(parent.motor.weight,m.motor.weight)
        ids=learn.old.samples(x,21341,cfg,held='two',mode=arm)
        for s in x.segments:
            if s.parent=='two' or (s.arm=='delayed' and arm=='prompt_only'):
                assert not ((s.begin<=ids)&(ids<s.end)).any()
