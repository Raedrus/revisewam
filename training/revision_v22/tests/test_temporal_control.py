from types import SimpleNamespace as Object
from dataclasses import replace
import pytest
import torch
from training.revision_v22 import temporal_control as c
from training.revision_v22.tests.test_optical_port import observation
from training.revision_v22.contracts import PANEL
from training.revision_v22.planning import Ledger
from training.revision_v22.lip_launch import missing
from training.revision_v22.temporal_bank import TemporalBank
from training.revision_v22.temporal_bridge import TemporalImagination


def test_wrong_bank_or_old_dynamics_or_stale_call():
    assert not missing(c)
    ledger=Ledger(10)
    o=observation()
    b=object.__new__(TemporalBank)
    b.live=Object(clock=Object(last=None))
    b.invalid=False
    b.identity='f'*64
    with pytest.raises(ValueError):c.TemporalMotor(None,{})
    port=c.TemporalMotor(b,{})
    port.observe(o,ledger)
    with pytest.raises(ValueError):port.observe(o,ledger)
    p,x,mode=c.request(o,ledger.offers(PANEL)[-1],ledger,b.live)
    with pytest.raises(ValueError):port.predict(replace(p,previous=p.previous+1),x,mode,(0.,0.))
    with pytest.raises(ValueError):c.TemporalEffects([c.Imagination(i) for i in range(3)],None,(0.,)*3)
    model=c.TemporalEffects([c.Imagination(0),c.Imagination(1),TemporalImagination()],None,(0.,)*3)
    model.eval().requires_grad_(False)
    with pytest.raises(ValueError):
        model.imagine(o,ledger.offers(PANEL),None,ledger,torch.zeros(1,64),[None]*9)
