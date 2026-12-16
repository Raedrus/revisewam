from types import SimpleNamespace as O
import pytest
from training.revision_v22 import carry_choice_live as c


def test_unequal_authority_fails():
    packet=dict(proposals=dict(base=-8.,arms={a:dict(extra=[0.,0.]) for a in c.ARMS}))
    p=packet['proposals']['arms']['both']
    p['extra']=[-4.,7.5]
    assert c.select(packet,'both')['total_dx_mm']==-12.
    for u in ([-4.5,7.5],[0.,8.1],[float('nan'),0.],[0.,1.,1.]):
        p['extra']=u
        with pytest.raises(ValueError):c.select(packet,'both')
    assert c.select(dict(proposals=dict(reason='range_stop')),'both')==dict(reason='range_stop')


def test_no_call_before_commit(tmp_path):
    client=c.Committed(O(identity='frozen'),tmp_path)
    packet=O(tick=33,stage=1)
    with pytest.raises(FileNotFoundError):client.predict(packet,None,'P1')
    client.extra=(-3.,7.5)
    c.publish(tmp_path/'pre-carry.json',dict(tick=33,selected=dict(requested_extra=[-2.,7.5]),created=1))
    with pytest.raises(ValueError):client.predict(packet,None,'P1')
    assert not (tmp_path/'invoked.json').exists()


def test_full_pairs():
    rows=c.assign(c.load(c.PLAN))
    assert len({r['group'] for r in rows})==6 and len({r['slot'] for r in rows})==144
    assert len({k for s in c.film(rows) for k in s})==12
    for m in {r['match'] for r in rows}:
        assert {r['arm'] for r in rows if r['match']==m}==set(c.ARMS)
