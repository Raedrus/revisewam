from dataclasses import replace
from types import SimpleNamespace as S
import numpy as np
import pytest
from training.revision_v22 import optical_control as c
from training.revision_v22.contracts import PANEL,Observation22
from training.revision_v22.release_bank import OpticalBank
from training.revision_v22.lip_launch import missing
from training.revision_v22 import optical_port_worker as worker


def observation(t=0,observed=0):
    image=np.zeros((960,1280,3),np.uint8)
    return Observation22(image,image,np.zeros((5,9),np.float32),np.zeros(9,np.float32),t,observed)


def test_same_tick_and_rejections():
    assert not missing(worker) and not missing(c)
    old=observation()
    ledger=c.Ledger(10)
    x=c.measure(old,ledger,{})
    assert x.parameters is None
    blocked=c.Measurement(S(veto=lambda op:'safety'),x,None)
    denied=c.Measurement(S(veto=lambda op:None),x,None)
    for opt in ledger.offers(PANEL):
        assert blocked.veto(opt)=='safety'
        assert bool(denied.veto(opt))==(opt.skill=='PLACE')
    assert c.measure(observation(1),ledger,{}).denial=='no_fresh_place_entry'
    assert c.measure(old,c.Ledger(9,(0,0,1)),{}).denial=='no_fresh_place_entry'
    with pytest.raises(ValueError):c.Reading(old.key(),(1.,)*6,'denied')


def test_no_pixel_or_previous_target_substitution():
    o=observation()
    b=object.__new__(OpticalBank)
    b.live=S(clock=S(last=None))
    b.invalid=False
    b.identity='1'*64
    for kind in ('previous','workspace','wrist','pixel','denied'):
        port=c.CausalMotor(b,{})
        port.observe(o,c.Ledger(2))
        with pytest.raises(ValueError):port.observe(o,c.Ledger(2))
        p,x,mode=c.request(o,c.Ledger(2).offers(PANEL)[-1],c.Ledger(2),b.live)
        if kind=='pixel':x=x+1
        elif kind!='denied':p=replace(p,**{kind:getattr(p,kind)+1})
        with pytest.raises(ValueError):port.predict(p,x,mode,(0.,0.))
