from types import SimpleNamespace
import numpy as np
import pytest
import torch
from training.revision_v2 import run,collect,corrections
from training.revision_v2.refit import transition_loss
from training.revision_v2.contracts import load,digest


def test_prepare_before_workers(monkeypatch,tmp_path):
    fake=tmp_path/"test.py"
    fake.write_text("code")
    monkeypatch.setattr(run,"OUT",tmp_path/"run")
    monkeypatch.setattr(run,"ROOT",tmp_path)
    monkeypatch.setattr(collect,"SOURCES",[fake])
    p=run.seal_sources(None)
    assert load(p)=={"test.py":digest(fake)}
    assert p==run.seal_sources(None)
    assert digest(p)==p.stem
    p.write_bytes(b'{}')
    with pytest.raises(ValueError):
        run.seal_sources(None)


def test_no_repeat_of_spent_attempts(monkeypatch,tmp_path):
    monkeypatch.setattr(run,"OUT",tmp_path)
    monkeypatch.setattr(run,"seal_sources",lambda *_:None)
    def forbidden(*args,**kw):
        raise AssertionError("retired slot reran")
    monkeypatch.setattr(run.subprocess,"run",forbidden)
    rows=[dict(role="demo_fit",slot="a",draw=0,layout="IO")]
    p=tmp_path/"slots/a"
    p.mkdir(parents=True)
    with pytest.raises(ValueError):
        run.batch("demo_fit",rows,0,1)
    (p/"seal.json").write_text("{}")
    run.batch("demo_fit",rows,0,1)


def test_correction_mask():
    with pytest.raises(ValueError):
        corrections.read({"role":"actor_valid"})
    a=torch.zeros((2,4,8,8),requires_grad=True)
    x=dict(chunk=torch.ones_like(a)*.04,mask=torch.ones(2,4,8,dtype=torch.bool),prev=torch.ones((2,4,9))*.04)
    x["prev"][:,0,7]=0.
    x["mask"][1,0,0]=False
    transition_loss(a,x).backward()
    assert a.grad.nonzero().tolist()==[[0,0,0,7]]
