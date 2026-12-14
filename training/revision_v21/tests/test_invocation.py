from dataclasses import replace
import numpy as np
import pytest
from training.revision_v2.contracts import ControlV2
from training.revision_v21.invocation import Clock,START,SWITCH,CONTINUE,WIDTH
from training.revision_v21.foreground_probe import fit_only


def packet(t,stage,previous=None):
    q=np.array([.1,.2,.2,-1.,.1,1.,.2,.011,.011],np.float32)
    v=np.zeros((128,128,3),np.uint8)
    return ControlV2(np.stack([q]*5),q if previous is None else previous,v,v,t,t,stage,
                      np.zeros(3 if stage else 6,np.float32))


def propose(c,code=0):
    r=np.zeros(WIDTH,np.float32)
    r[7]=.011
    r[64+code]=1.
    c.proposed(r)


@pytest.mark.parametrize("stage",[0,1,2])
def test_starts_are_not_ordered(stage):
    c=Clock()
    p=packet(92,stage)
    pix=np.zeros(7,np.float32)
    c.take(START,p,pix)
    propose(c)
    next=replace(packet(93,stage,c.applied),observed=92)
    with pytest.raises(ValueError):
        c.take(CONTINUE,replace(next,previous=next.previous+1),pix)
    with pytest.raises(ValueError):
        c.take(CONTINUE,replace(next,wrist=next.wrist+1),pix)
    with pytest.raises(ValueError):
        c.take(CONTINUE,next,pix+1.)
    c.take(CONTINUE,next,pix)
    propose(c,1)
    with pytest.raises(ValueError):
        c.take(CONTINUE,packet(94,stage,c.applied),pix)
    c.take(SWITCH,packet(94,(stage+2)%3,c.applied),pix)
    propose(c)
    with pytest.raises(ValueError):
        c.take(SWITCH,packet(95,stage,c.applied),pix)


def test_no_observation_after_veto_and_no_held_out_diagnostic():
    c=Clock()
    pixels=np.zeros(7,np.float32)
    c.take(START,packet(3,2),pixels)
    propose(c,2)
    with pytest.raises(ValueError):
        c.take(SWITCH,packet(4,1,c.applied),pixels)
    for role in ("handoff_cal","handoff_challenge","actor_valid","confirm"):
        with pytest.raises(ValueError):
            fit_only(role)
