from dataclasses import asdict,replace
import numpy as np
import pytest
from training.revision_v22.contracts import digest,serial
from training.revision_v22.monitor import Monitor,Forecast,Response,CHANNELS,discrepancy


def key(value):
    return digest(str(value).encode())


def packet(n):
    f=Forecast(key(n),key('model'),n*5+1,n*5+2,.9,(.9,.1),.95,.1,.9)
    return f,Response(digest(serial(asdict(f))),n*5+3,True,0,True,True)


def study(n=6,threshold=500,spent=()):
    return Monitor(key('model'),{k:.5 for k in CHANNELS},threshold,
                   [(key(('parent',i)),[key(i)]) for i in range(n)],
                   conditional_nulls=True,segment=key('segment'),spent=spent)


def test_signed_channel_and_grid():
    monitor=study()
    f,y=packet(0)
    x=discrepancy(f,y)
    assert x['representation']<.5
    r=monitor.observe(key(('parent',0)),[(f,y)])
    assert r['conditional_arl_floor']==pytest.approx(500/6)
    assert monitor.grid.min()==.1 and monitor.grid.max()==.8
    assert np.allclose(monitor.wealth['execution'],1+monitor.grid*(.01-.5)/.5)
    with pytest.raises(ValueError):
        monitor.observe(key(('parent',0)),[(f,y)])
    with pytest.raises(ValueError):
        study(spent=monitor.seen)
    with pytest.raises(ValueError):
        discrepancy(replace(f,nested=.2),y)


def test_missing_suspension_and_alarm_freeze():
    monitor=study()
    f,y=packet(0)
    monitor.observe(key(('parent',0)),[(f,replace(y,hold=None))])
    row=monitor.observe(key(('parent',1)),[packet(1)])
    assert row['statistics']['forecast'] is row['conditional_arl_floor'] is None
    assert row['statistics']['execution'] is not None
    monitor=study(threshold=1.1)
    f,y=packet(0)
    row=monitor.observe(key(('parent',0)),[(f,replace(y,response=False))])
    assert 'response' in row['crossing']
    with pytest.raises(ValueError):
        monitor.observe(key(('parent',1)),[packet(1)])
