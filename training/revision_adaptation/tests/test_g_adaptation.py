import inspect
from collections import Counter
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from training.revision_adaptation.protocol import (ROOT,OUT,RUN,PARENT,COMMANDS,HERE,ARMS,read,schedules,split_check,
                                                    digest,archive_ids,verify,write)
from training.revision_adaptation.adapters import solve,neighbors,build_bank,estimate,fingerprint,load_frozen,dino
from training.revision_adaptation.fit import validate
from training.revision_adaptation.guard import no_files
from training.revision_adaptation.rank import infer
from training.revision_adaptation.motor import execute
from training.revision_adaptation.gates import decide
from training.revision_study.contracts import Start
from training.revision_study.decide import rank
from training.rack_skills import tip_pose


def test_membership():
    a,b=schedules()
    assert (a["count"],b["count"])==(54,432)
    assert len(archive_ids())==72
    for group in [x["trials"] for x in a["blocks"]]+[x["jobs"] for x in b["scenes"]]:
        for r in range(3):
            assert sorted(x["command"] for x in group if x["rep"]==r)==list(COMMANDS)
        for c in COMMANDS:
            assert sorted(i%3 for i,x in enumerate(group) if x["command"]==c)==[0,1,2]
    assert len({tuple(x["reset_jitter"]) for x in b["scenes"]})==8
    assert Counter(x["regime"] for x in b["scenes"]).most_common(1)[0][1]==8
    roles=read(PARENT/"roles.json")
    roles["evaluation"]["draws"][0]=roles["adaptation"]["draws"][0]
    with pytest.raises(ValueError):
        split_check(roles)


def test_harness_sources():
    for stem in ("boundary","collect","decision","record","sensors","setup"):
        assert digest(HERE/(stem+".py"))==digest(HERE.parent/"revision_panel"/(stem+".py"))
    assert "execute_place" not in (HERE/"practice.py").read_text()
    assert "command" in inspect.signature(execute).parameters


def test_motor_command_pass_through():
    log=[]
    def grasp(sense,step,x,d,cmd,stroke,jaw):
        log.append(cmd)
        return dict(lifted=True,measured_stroke_mm=28.)
    m=SimpleNamespace(table_tab_pose=lambda *args:(np.zeros(3),np.ones(2)),execute_breakaway=grasp,
        held_offset=lambda x:0.,execute_carry=lambda *a:dict(arrived=True))
    for cmd in COMMANDS:
        execute(m,[None,None],np.zeros(9),None,None,lambda:(None,None),
                dict(stroke_mm=28,light_jaw_target_mm=10.7),cmd)
    assert tuple(log)==COMMANDS


def test_solver_and_no_replay_isolation():
    rng=np.random.default_rng(41)
    for n in (6,24,30):
        x=rng.normal(size=(n,7)); y=rng.normal(size=(n,4)); w=rng.uniform(.25,1,n)
        W,_=solve(x,y,w)
        ref=np.linalg.solve(x.T@(w[:,None]*x)+np.eye(7)*.1,x.T@(y*w[:,None]))
        assert np.max(abs(W-ref))<1e-8
        z,_=solve(np.ones((n,1)),y,w)
        assert np.allclose(z,(w[:,None]*y).sum(0)/(.1+w.sum()))
    d=rng.normal(size=(30,12288)); c=rng.normal(size=(30,80)); y=rng.normal(size=(30,4)); g=y*.2
    bank,_,_=build_bank(d,c,y,g)
    changed=y.copy(); changed[:24]+=100
    alt,_,_=build_bank(d,c,changed,g)
    assert np.array_equal(alt["no_replay"],bank["no_replay"])
    x=np.column_stack((d[24:],np.ones(6)))
    assert np.allclose(solve(x,y[24:]-g[24:],np.ones(6))[0],bank["no_replay"])


def test_retrieval_ties_and_poison():
    q=np.zeros(2); x=np.array([[0,0],[1,0],[0,1],[-1,0],[0,-1]],float)
    v=np.arange(20.).reshape(-1,4)
    y,ids=neighbors(q,x,v)
    assert np.allclose(y,v[0]/3+2*v[1:].mean(0)/3)
    assert np.array_equal(y,neighbors(q,x[::-1],v[::-1])[0])
    assert len(ids)==5
    with pytest.raises(ValueError):
        neighbors(q,x[:2],v[:2])
    with pytest.raises(ValueError):
        neighbors(q,x,v*np.nan)
    with pytest.raises(ValueError):
        validate({"stop_gap_mm":16})
    with no_files(),pytest.raises(AssertionError):
        np.load("future.npz")


def test_seals_and_reducer(tmp_path):
    file=tmp_path/"decisions.json"
    write(file,dict(scores=[1]))
    with pytest.raises(FileExistsError):
        write(file,{})
    seal={file.name:digest(file)}
    file.write_bytes(b"changed")
    with pytest.raises(ValueError):
        verify(tmp_path,seal)
    assert rank(COMMANDS,torch.ones(3),torch.zeros(3))["choices"]["weighted"]==-12
    x=torch.tensor([4.,3.,1.]); perm=[1,2,0]
    assert rank(COMMANDS,torch.ones(3),x)==rank([COMMANDS[i] for i in perm],torch.ones(3),x[perm])
    for cmds in ((12,32),(12,12,32)):
        with pytest.raises(ValueError):
            rank(cmds,torch.ones(3),x)
    with pytest.raises(ValueError):
        rank(COMMANDS,torch.ones(3),x*torch.nan)


@torch.no_grad()
def test_synthetic_locked_path():
    panel,net=load_frozen()
    before=fingerprint(panel,net)
    rng=np.random.default_rng(906)
    rgb=torch.from_numpy(rng.random((3,128,128),dtype=np.float32))
    q=torch.zeros(9)
    packet=Start(rgb,rgb.flip(1),q,torch.tensor(tip_pose(q.numpy())[0],dtype=torch.float32),
                 torch.tensor([.34,.115,0.]),rgb.flip(2))
    assert dino(net,rgb,rgb).shape==(12288,)
    bank,_,_=build_bank(rng.normal(size=(30,12288)),rng.normal(size=(30,80)),np.zeros((30,4)),np.zeros((30,4)))
    banks={(s,c):bank for s in panel for c in COMMANDS}
    pred=infer(packet,panel,net,banks)
    assert infer(packet,panel,net,banks,True)==pred
    for row in pred["arms"].values():
        assert len(row)==len(ARMS)==12 and row["primary"]==row["v3"]
    altered=bank|dict(privileged=0)
    with pytest.raises(ValueError):
        estimate(altered,torch.zeros(4),np.zeros(12288),np.zeros(80))
    with pytest.raises(ValueError):
        infer(dict(packet=packet,outcome=1),panel,net,banks)
    with pytest.raises(ValueError):
        fingerprint({1:panel[0]},net)
    assert before==fingerprint(panel,net)


def test_exact_gates():
    counts={a:10 for a in ARMS}; counts["primary"]=18
    regimes={k:counts for k in ("IO_16","OI_16","IO_close","IO_4")}
    errs={(k,a):dict(mse=int(a!="primary"),margin_mae=int(a!="primary")) for k in regimes for a in ARMS}
    net={"v3":[1]*8,"matched_knn":[1]*8}
    args=(counts,regimes,errs,net,{"IO_16":2,"OI_16":2})
    assert all(decide(*args,0).values())
    assert not decide(*args,1)["retention"]
    counts["matched_knn"]=18
    assert not decide(*args,0)["learned_over_reuse"]
    with pytest.raises(ValueError):
        decide(counts,regimes,errs,{"v3":[],"matched_knn":[]},args[-1],0)


def test_input_lineage_and_field_cutoff():
    from training.revision_adaptation.protocol import unique_sources
    unique_sources({"archive":["A"],"practice":["B"],"evaluation":["C"]})
    with pytest.raises(ValueError):
        unique_sources({"archive":["A"],"practice":["B"],"evaluation":["A"]})
    with pytest.raises(ValueError):
        unique_sources({"archive":["A"],"practice":["B","B"]})
    from training.revision_adaptation.export import FIELDS
    assert set(FIELDS)=={"ws","wr","q","hand","fingers"}
    assert "stop_gap_mm" not in inspect.signature(infer).parameters


def test_replay_and_settlement_contract():
    import training.revision_adaptation.evaluate as e
    from training.revision_stage2.verify_execution import _branch
    assert e._branch is _branch
    assert "== 45" in inspect.getsource(_branch)
    assert "execute_place" not in inspect.getsource(execute)


def test_rollback_and_missing_arm(tmp_path):
    f=tmp_path/"frozen"
    write(f,{"hash":"parent"})
    pinned={f.name:digest(f)}
    candidate=tmp_path/"candidate"
    write(candidate,{"seed":1})
    candidate.write_bytes(b"damaged")
    verify(tmp_path,pinned)
    from training.revision_adaptation.protocol import complete_arms
    complete_arms(dict.fromkeys(ARMS))
    with pytest.raises(ValueError):
        complete_arms(dict.fromkeys(ARMS[:-1]))
