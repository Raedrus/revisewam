"""Portable threat checks. Synthetic records only, no simulator or access to assessment."""
from types import SimpleNamespace
from copy import deepcopy
import pytest
from training.revision_v224 import export as e


def packet():
    value=dict(model='frozen',seeds={str(s):{} for s in e.SEEDS})
    h=dict(issued_ns=10,tick=0)
    p=dict(forecast=e.digest(e.serial(dict(h,value=value))),proposal_requested_ns=11)
    w=dict(proposal=e.digest(e.serial(p)),intent='intent',before_ns=12)
    seal={'forecast-0.json':p['forecast'],'command.json':'intent','dispatch-0.json':w['proposal'],
          'write-0.json':e.digest(e.serial(w))}
    row=dict(slot='x',stages={'0':dict(ticks=1)},forecasts={'0':value},seal=e.digest(e.serial(seal)))
    proof=dict(x=dict(seal=seal,invocations={'0':dict(header=h,proposed=p,write=w)}))
    book=SimpleNamespace(sources={'x':SimpleNamespace(begun=9,finished=13,payload=row['seal'])})
    return row,proof,book


def test_bound_prediction_and_dispatch(monkeypatch):
    row,proof,book=packet()
    monkeypatch.setattr(e,'load',lambda _:dict(rows=dict(x={'forecast-0.json':
        proof['x']['seal']['forecast-0.json']})))
    original=e.digest
    monkeypatch.setattr(e,'digest',lambda arg:'frozen' if arg==e.LOCK else original(arg))
    assert e.verify_dispatch([row],proof,book)==1
    for key,change in [('write',dict(before_ns=10)),('proposed',dict(proposal_requested_ns=9)),
                       ('header',dict(tick=1)),('write',dict(intent='other'))]:
        altered=deepcopy(proof)
        altered['x']['invocations']['0'][key].update(change)
        with pytest.raises(ValueError):e.verify_dispatch([row],altered,book)
    row['forecasts']['0']['seeds'][str(e.SEEDS[0])]['extra']=1
    with pytest.raises(ValueError):e.verify_dispatch([row],proof,book)
