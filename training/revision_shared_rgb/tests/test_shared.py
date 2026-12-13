import cv2
import numpy as np
import pytest
from training.revision_shared_rgb.protocol import schedule,COMMANDS,MODES
from training.revision_shared_rgb.collect import first_view
from training.revision_shared_rgb.results import eligible,reversal,compare,evaluate


def test_assignment():
    m=schedule()
    assert m==schedule()
    assert len({tuple(j["reset_jitter"]) for j in m["scenes"]})==9
    assert len(m["scenes"])==12
    assert len({x["trial"] for j in m["scenes"] for x in j["jobs"]})==216
    assert sum(x["slot"]==0 and x["mode"]=="shared" for j in m["scenes"] for x in j["jobs"])==54
    for j in m["scenes"]:
        for a,b in zip(j["jobs"][::2],j["jobs"][1::2],strict=True):
            assert {a["mode"],b["mode"]}==set(MODES)
            assert all(a[k]==b[k] for k in ("rep","position","command"))
            assert (a["slot"],b["slot"])==(0,1)
        for mode in MODES:
            for cmd in COMMANDS:
                group=[x for x in j["jobs"] if x["command"]==cmd and x["mode"]==mode]
                assert {x["rep"] for x in group}=={0,1,2}=={x["position"] for x in group}
    for a,b in zip(m["scenes"][6::2],m["scenes"][7::2],strict=True):
        assert a["reset_jitter"]==b["reset_jitter"] and a["block"]==b["block"]
        assert a["body_mm"]==142 and b["body_mm"]==104


@pytest.mark.parametrize("mode",MODES)
def test_only_reset_views_change(tmp_path,mode):
    for k in ("workspace","wrist"):
        assert cv2.imwrite(str(tmp_path/f"start-{k}.png"),np.full((8,8,3),31,np.uint8))
    q=np.arange(9)
    other=object()
    frames={k:np.full((8,8,3),99,np.uint8) for k in ("workspace","wrist")}
    frames["comparison"]=other
    observer=first_view(lambda:(frames,q),tmp_path,mode,tmp_path/"live")
    for i in range(4):
        views,measured=observer()
        assert measured is q and views["comparison"] is other
        for k in ("workspace","wrist"):
            assert (views[k]==(31 if i==0 and mode=="shared" else 99)).all()
            assert (cv2.imread(str(tmp_path/"live"/(k+".png")))==99).all()
    assert observer.count==4


def test_headroom_requires_fixed_alternative_and_all_seeds():
    assert eligible([(12,),(-12,),(12,)],(32,)*3)[1]==[]
    assert eligible([(12,)]*3,(12,32,32))==([[],[12],[12]],[])
    assert eligible([(12,),(),(12,)],(32,)*3)[1]==[]
    assert eligible([(12,),(12,32),(12,)],(32,)*3)[1]==[]
    assert eligible([(12,),(12,-12),(12,)],(32,)*3)[1]==[12]
    with pytest.raises(ValueError):
        eligible([(12,)]*2,(32,)*3)


def test_reversal_and_comparison():
    assert reversal([(12,)]*3,[(32,)]*3)
    assert not reversal([(12,)]*3,[(32,),(32,),()])
    assert not reversal([(12,)]*3,[(12,)]*3)
    assert not reversal([()]*3,[(32,)]*3)
    assert compare([1,0,1,0],[0,1,1,0])==dict(shared_only=1,recaptured_only=1,both=1,neither=1)


def synthetic():
    out=[]
    for j in schedule()["scenes"]:
        for a in j["jobs"]:
            win=a["command"]==12 and j["block"]==6 and (a["mode"]=="shared" or a["rep"]==2)
            row=dict(a,condition=j["reset"]+1,block=j["block"]+1,layout=j["layout"],
                     seated=int(win),status="seated" if win else "failed",released=1,arrived=1,
                     live_equal_start=False,place_steps=150)
            for k in ("correction_mm","gap_mm","step90_mm","used_tab_x","used_tab_y","used_tab_z",
                      "used_tab_yaw","used_nest_x","used_nest_y","used_nest_yaw",
                      "tab_xy_mm","tab_xyz_mm","nest_xy_mm"):
                row[k]=0
            for s in range(3):
                row[f"choice_{s}"]=row[f"rerank_{s}"]=32
            out.append({k:str(v) for k,v in row.items()})
    return out


def test_paired_draws_do_not_double_evidence():
    rows=synthetic()
    s,t=evaluate(rows)
    assert s["shared"]["robust_conditions"]==[7,8] and s["shared"]["robust_draws"]==[7]
    assert s["stabilized"] and not s["rq3_replication"] and not s["persistent"]
    assert s["recaptured"]["variable_groups"]==2
    assert len(t["paired"])==108 and len(t["blocks"])==9
    with pytest.raises(ValueError):
        evaluate(rows[:-1])
    with pytest.raises(ValueError):
        evaluate(rows[:-1]+rows[:1])


def test_pickup_offset_rotates_with_axis():
    from training.revision_shared_rgb.diagnostics import distance
    row=dict(decision_tab_x=0,decision_tab_y=0,decision_tab_yaw=0,used_tab_x=0,used_tab_y=0,
             used_tab_yaw=90,command=12)
    assert distance(row)==pytest.approx(12*np.sqrt(2))
    row["used_tab_yaw"]=0
    assert distance(row)==0
