"""Contract tests only. No physical experiment and no claim of successful learning."""
from dataclasses import replace
from pathlib import Path
import pytest
from training.revision_v2.compatibility import REQUIRED
from training.revision_v2.continual import RevisionLoop,Program,Panel,Budget,Fork,Measured
from training.revision_v2.monitor import CHANNELS,Prediction
from training.revision_v2.feedback import Events
from training.revision_v2.stream import Stream,store_snapshot
from training.revision_v2.prospective import Calibration
from training.revision_v2.repairs import Attempt,Observation,Limits
from training.revision_v2.contracts import digest,load


def plan(root):
    raw={k:k.encode() for k in REQUIRED}
    v=store_snapshot(root,raw,4)
    q=store_snapshot(root,raw|dict(Q=b"q1",calibration=b"ref1"),4)
    g=store_snapshot(root,raw|dict(G=b"g2",memory=b"mem",calibration=b"ref2"),4)
    def panel(t):
        return Panel(tuple(t+str(i) for i in range(4)),tuple(t+"p"+str(i) for i in range(4)))
    r=Budget(("f",),(),panel("s"),panel("v"))
    r2=Budget(("f2",),(),panel("2s"),panel("2v"))
    return Program(v.id,"C1","actor","sensor","test",("SCORE","DYNAMICS","FORECAST"),
                    (("a","b"),("c","d")),(r,r2),10,102,Limits(4,.9,.1,0.,20,.05,100,121)),q,g


class Fake:
    def __init__(self,tmp_path,q,g,case):
        self.root=tmp_path
        self.q=q
        self.g=g
        self.case=case
        self.calls=[]
        self.i=2
        self.version=None

    def reference(self,parent):
        if self.version:
            return None
        self.version=parent.id
        return Calibration(parent.id,"actor",frozenset(["prior"]),1,dict.fromkeys(CHANNELS,.5),2,2)

    def predict(self,parent,group):
        self.i+=2
        return Prediction(group,parent.id,self.i,None,None,.95,.95,"u"+group)

    def execute(self,parent,p):
        assert any(load(f)["key"]==p.key for f in (self.root/"evidence").glob("*-prediction.json"))
        return Measured(p.key,p.tick+1,p.action_digest,"sensor",
            Events(True,True,True,True,self.case=="stable" or p.key in ("c","d")),0.,None,0.)

    def provision(self,parent,fit,refresh):
        return digest(b"legal sensor packet")

    def fit(self,parent,kind,source,updates):
        assert parent.id==self.version and updates==10 and source==digest(b"legal sensor packet")
        f={"SCORE":self.q,"FORECAST":self.g}.get(kind)
        return Fork(kind,parent.id,f,("s1",) if self.case=="leak" else ("f",),(),None,1,12,
                    "test evidence" if f else "no eligible command")

    def evaluate(self,parent,v,kind,panel,phase):
        self.calls.append((phase,kind))
        def result(group,i):
            if group in panel.protected:
                return self.case!="forget" or kind=="KEEP"
            if phase=="VERIFY" and self.case=="reject":
                return False
            if self.case=="ambiguous":
                return None
            return kind=="SCORE" or (kind=="FORECAST" and i%2==0)
        return Attempt(parent.id,v.id,kind,8,0 if kind=="KEEP" else 12,True,
            tuple(Observation(group,"first",group in panel.protected,result(group,i))
                   for i,group in enumerate(panel.all)))


@pytest.mark.parametrize("case",["stable","ambiguous","accept","reject","forget"])
def test_automatic_loop(tmp_path,case):
    p,q,g=plan(tmp_path)
    api=Fake(tmp_path,q,g,case)
    state=RevisionLoop(tmp_path,p,{"reserved"}).run(api)
    assert state["active"]==(q.id if case=="accept" else p.initial)
    assert state["phase"]=="FROZEN" and state["round"]==int(case!="stable")
    verify=[k for phase,k in api.calls if phase=="VERIFY"]
    assert verify==(["KEEP","SCORE"] if case in ("accept","reject") else [])
    closed=load(tmp_path/"evidence/close.json")
    assert closed["journal"]==Stream(tmp_path).read()[2]
    assert closed["reason"]==("no compatible reference" if case=="accept" else "monitor horizon")
    with pytest.raises(ValueError):
        RevisionLoop(tmp_path,p,{"reserved"}).run(api)


def test_reject_cross_role_evidence(tmp_path):
    p,q,g=plan(tmp_path)
    with pytest.raises(ValueError):
        RevisionLoop(tmp_path,p,{"s1"})
    with pytest.raises(ValueError):
        RevisionLoop(tmp_path,replace(p,controls=(*p.controls,"POLICY")),set())
    with pytest.raises(ValueError):
        RevisionLoop(tmp_path,replace(p,max_interactions=10),set())
    with pytest.raises(ValueError):
        RevisionLoop(tmp_path,p,set()).run(Fake(tmp_path,q,g,"leak"))
    s=Stream(tmp_path)
    assert s.read()[0]["phase"]=="FIT_OPEN"
    assert s.abandon("bad role")["spent"]==["a","b","f"]
