import pytest
from training.revision_v2.compatibility import Version,Refresh,REQUIRED,compare_versions
from training.revision_v2.stream import Stream,store_snapshot,restore_snapshot
from training.revision_v2.monitor import CHANNELS
from training.revision_v2.repairs import Attempt,Limits,Observation


def suite(tmp_path):
    s=Stream(tmp_path)
    p={k:k.encode() for k in REQUIRED}
    a=store_snapshot(tmp_path,p,4)
    b=store_snapshot(tmp_path,p|dict(Q=b"new Q",calibration=b"new cal"),4)
    c=store_snapshot(tmp_path,p|dict(place=b"place update"),4)
    s.create(a,False,Limits(4,.9,.01,.05,40,.05,500,519),100,1)
    return s,a,b,c


def data(prefix):
    return [prefix+str(i) for i in range(10)]


def results(prefix,old,new,win=True):
    def arm(v,k):
        return Attempt(old.id,v.id,k,10,100,True,tuple(
            Observation(g,"1",i>=5,True if i>=5 else k!="KEEP" and win) for i,g in enumerate(data(prefix))))
    return arm(old,"KEEP"),arm(new,"SCORE")


def signal(on=True):
    return {k:dict(alarm=on and k in ("score","forecast"),mean=.7,n=6) for k in CHANNELS}


def competition(s,b):
    s.reserve("MONITOR",["m"],4)
    s.alarm(signal())
    s.reserve("FIT",["fit"],4)
    s.seal([("SCORE",b,None,set(),set())])
    s.reserve("SELECT",data("s"),20)


@pytest.mark.parametrize("success",[False,True])
def test_verify_or_restore(tmp_path,success):
    s,a,b,c=suite(tmp_path)
    competition(s,b)
    base,other=results("s",a,b)
    assert s.select(base,[other])["chosen"]==b.id
    with pytest.raises(ValueError):
        s.reserve("VERIFY",data("s"),20)
    s.reserve("VERIFY",data("v"),20)
    with pytest.raises(ValueError):
        s.verify(*results("v",a,c))
    with pytest.raises(ValueError):
        s.verify(base,other)
    decision=s.verify(*results("v",a,b,success))
    assert decision["active"]==(b if success else a).id
    assert decision["cost"]==48 and decision["round"]==1
    s.reserve("MONITOR",["more"],4)
    assert s.alarm(signal())["phase"]=="MONITOR"
    s.freeze()
    with pytest.raises(ValueError):
        s.reserve("MONITOR",["again"],4)


def test_no_improvement_keeps_parent(tmp_path):
    s,a,b,c=suite(tmp_path)
    s.reserve("MONITOR",["n"],1)
    assert s.alarm(signal(False))["round"]==0
    competition(s,b)
    old,new=results("s",a,b,False)
    t=s.select(old,[new])
    assert t["phase"]=="MONITOR" and t["chosen"] is None and t["active"]==a.id


def test_crash_never_refunds_and_version_swap_rejected(tmp_path):
    s,a,b,c=suite(tmp_path)
    competition(s,b)
    old,new=results("s",a,b)
    s.select(old,[new])
    s.reserve("VERIFY",data("v"),20)
    (s.log/".broken.pending").write_bytes(b"{")
    t=Stream(tmp_path).abandon("lost worker")
    assert t["active"]==a.id and t["cost"]==48
    with pytest.raises(ValueError):
        s.reserve("MONITOR",["v0"],2)
    (tmp_path/"objects"/a.files["G"]).write_bytes(b"wrong")
    with pytest.raises(ValueError):
        s.read()


def test_no_stale_policy_repair(tmp_path):
    s,a,b,c=suite(tmp_path)
    with pytest.raises(ValueError):
        compare_versions(a,c,"POLICY",execution=False)
    with pytest.raises(ValueError):
        compare_versions(a,c,"POLICY",execution=True,correction_groups={"fit"})
    cert=Refresh(a.id,c.id,frozenset({"refresh"}),frozenset(REQUIRED),"heldout-revalidation")
    with pytest.raises(ValueError):
        compare_versions(a,c,"POLICY",execution=True,correction_groups={"refresh"},
                         refresh=cert,allowed_refresh={"refresh"})
    assert compare_versions(a,c,"POLICY",execution=True,correction_groups={"repair-fit"},
                         refresh=cert,allowed_refresh={"refresh"})==["place"]
    with pytest.raises(ValueError):
        compare_versions(a,Version(a.files,8),"EXTEND",execution=False)
