from dataclasses import replace
import pytest
import torch
from training.revision_v21.effects import ResponseWindow,objective,update
from training.revision_v21.math_mode import full_precision
from training.revision_v21.pools import Lineage
from training.revision_v21.rollout import step
from training.revision_v21.tests.test_rollout import world


def dataset(j=0,n=2,h=3):
    actors,fk,d,s=world(j,n)
    if j==1:
        # Keep this synthetic reference inside the jaw bounds for all nine ticks.
        actors[0].motor.weight[7].zero_()
        actors[0].motor.bias[7]=.30
    d.model[-1].weight.data.mul_(.02)
    d.model[-1].bias.data.zero_()
    x=s
    pairs=[]
    with torch.no_grad():
        for i in range(h):
            x,log=step(actors,fk,d,x)
            pairs.append((x,log))
    def stacked(get):
        return torch.stack([get(y,z) for y,z in pairs],1)
    z=torch.zeros((n,h),dtype=torch.long)
    return actors,fk,d,ResponseWindow(s,stacked(lambda _,r:r["applied"]),stacked(lambda u,_:u.q),
        stacked(lambda u,_:u.visual),stacked(lambda _,r:r["refresh"]),z,z,
        stacked(lambda u,_:u.actor[:,:,:40]),~z.bool(),z-1)


def test_never_supervise_after_first_disagreement():
    actors,fk,d,w=dataset()
    p,info=objective(actors,fk,d,w,False)
    assert info["prefix"]==[2,2,2] and info["responses"]==[2,2,2]
    bad=w.issued.clone()
    bad[0,1,2]+=.01
    changed=replace(w,issued=bad)
    a,info=objective(actors,fk,d,changed,False)
    assert info["prefix"]==[2,1,1] and info["event_n"]==[2,2,1]
    altered=w.q.clone()
    altered[0,1:]+=40.
    b,info2=objective(actors,fk,d,replace(changed,q=altered),False)
    assert info==info2 and all(torch.equal(a[k],b[k]) for k in a)
    _,forced=objective(actors,fk,d,changed,True)
    assert forced["responses"]==[2,2,2]
    assert a["command"]>p["command"]


def test_no_switch_or_future_at_exit():
    actors,fk,d,w=dataset(1)
    event=w.event.clone()
    event[:,-1]=1
    with pytest.raises(ValueError):
        replace(w,event=event)
    observed=w.observed.clone()
    observed[:,-1]=False
    x=replace(w,event=event,observed=observed)
    _,info=objective(actors,fk,d,x,False)
    assert info["prefix"][-1]==info["memory"][-1]==0
    assert info["responses"][-1]==2
    with pytest.raises(ValueError):
        replace(x,observed=~w.observed)


def test_fit_roles_and_precision_cleanup():
    actors,fk,d,w=dataset(2)
    optimizer=torch.optim.AdamW(d.parameters())
    def lineage(role):
        return [Lineage(str(i),str(i),role,1,2,str(i)*64) for i in range(2)]
    for role in ("A_fit","B_old_valid","B_new_fit"):
        with pytest.raises(ValueError):
            update(actors,fk,d,optimizer,w,lineage(role),True)
    original=torch.backends.cudnn.allow_tf32
    with pytest.raises(RuntimeError):
        with full_precision():
            assert not torch.backends.cudnn.allow_tf32
            raise RuntimeError("exit")
    assert original==torch.backends.cudnn.allow_tf32
    loss,info=update(actors,fk,d,optimizer,w,lineage("B_old_fit"),True)
    assert info["n"]==2 and loss["joint"]>=0
    assert all(p.grad is None for m in actors for p in m.parameters())


@pytest.mark.parametrize("j",[0,1,2])
@pytest.mark.parametrize("h",[1,2,3,6,9])
def test_registered_lengths_both_dispatch_modes(j,h):
    actors,fk,d,w=dataset(j=j,h=h)
    for forced in (False,True):
        parts,stats=objective(actors,fk,d,w,forced)
        assert stats["horizon"]==h
        assert all(torch.isfinite(x).all() for x in parts.values())
        for field in ("responses","prefix","memory","event_n"):
            support=stats[field]
            assert len(support)==h and support==sorted(support,reverse=True)
        assert stats["responses"][0]==2 and stats["prefix"][-1]==2
    with pytest.raises(ValueError):
        dataset(j=j,h=4)


def test_fifth_clamp_stops_free_unroll_without_truncating_reference():
    actors,fk,d,w=dataset(j=1,h=9)
    # Re-decoded jaw requests fall below zero. Repeated severe
    # requests must still stop the fifth dispatch, even on an identical arm.
    actors[0].motor.bias[7]=-.5
    from training.revision_v21.effects import unroll
    trace=unroll(actors,fk,d,w,False)
    assert trace[4][1]["veto"].all() and not trace[3][1]["veto"].any()
    assert all(not log["issued"].any() for _,log in trace[4:])
    assert objective(actors,fk,d,w,True)[1]["responses"]==[2]*9
