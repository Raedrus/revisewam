import pytest
from training.revision_v2.monitor import BlockMonitor,Prediction,CHANNELS,representation
from training.revision_v2.feedback import Events
from training.revision_v2.repairs import Limits,Observation,Attempt,choose,compare


def test_signed_and_chronological():
    assert representation(.7,.7,0)==.5 and representation(.1,.9,0)<.5
    m=BlockMonitor("old",dict.fromkeys(CHANNELS,.5),2,2)
    for i in range(2):
        p=Prediction(str(i),"old",2*i,.1,.8,.4,.7,"command")
        m.issue(p)
        with pytest.raises(ValueError):
            m.issue(p)
        with pytest.raises(ValueError):
            m.observe(str(i),2*i+1,"other",Events(True,True,True,True,True))
        r=m.observe(str(i),2*i+1,"command",Events(True,True,True,True,True))
    assert r["representation"]["alarm"] and r["dynamics"]["mean"] is None


def test_keep_and_protection():
    def arm(ver,kind,new,old):
        return Attempt("v0",ver,kind,1,100,True,tuple(
            Observation(str(i),str(i),i>=5,old if i>=5 else new) for i in range(10)))
    base=arm("v0","KEEP",False,True)
    win=arm("v1","FORECAST",True,True)
    lose=arm("v2","SCORE",True,False)
    unknown=arm("v3","EXTEND",None,True)
    limits=Limits(4,.8,.01,.05,10,.05,1000,13)
    assert choose(base,[lose,unknown],limits)[0] is base
    assert choose(base,[win,lose,unknown],limits)[0] is win
    with pytest.raises(ValueError):
        choose(base,[arm("v4","POLICY",True,True)],limits)
    assert compare(base,lose,limits)["lost"]==5
