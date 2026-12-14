"""Offline audit of enrollment, seals, sensors and all 9 command channels."""
import io
import struct
import numpy as np
import cv2
from .contracts import ROOT, OUT, REPORT, load, publish, digest, verify, check, fingers, GOALS, STRIDE
from .registry import MANIFEST, scheduled
from .sensors import images


def camera(p):
    bgr=cv2.imread(str(p))
    check(bgr is not None and bgr.shape==(960,1280,3),"Camera missing")
    return cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)


def unpack(path):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def audit(row, full=True):
    folder=OUT/"slots"/row["slot"]
    receipt=load(folder/"seal.json")
    verify(folder,receipt)
    meta=load(folder/"started.json")
    check(meta["slot"]==row["slot"] and meta["registry"]==digest(MANIFEST),"Registration mismatch")
    code=OUT/"sources"/(meta["code"]+".json")
    check(digest(code)==meta["code"],"Bad source receipt")
    intent=load(folder/"command.json")
    check(intent["goal"]==row["goal"] and meta["source"]==intent["source"],"Command changed")
    check(intent["start"]==[digest(folder/f"start-{k}.png") for k in ("workspace","wrist")],"Start changed")
    m=unpack(folder/"motion.npz")
    q,u,s,f=(m[k] for k in ("q","targets","stage","frames"))
    n=len(u)
    check(q.shape==(n+1,9) and u.shape==(n,9) and s.shape==(n,) and m["initial"].shape==(5,9)
          and np.array_equal(q[0],m["initial"][-1]) and np.isfinite(q).all() and np.isfinite(u).all(),"Missing transition")
    log=np.fromfile(folder/"issued.bin",dtype=[("s","i1"),("u","<f4",(9,))])
    check(np.array_equal(log["s"],s) and np.array_equal(log["u"],u),"Changed dispatch")
    outcome=load(folder/"outcome.json")
    b=outcome["boundaries"]
    check(b["start"]==0 and outcome["ticks"]==n and np.all(np.diff(s)>=0) and
          np.all((s>=0)&(s<=3)) and np.all(np.diff(f)>0),"Order")
    for name,stage in (("lift",0),("arrival",1),("withdrawal",2),("settled",3)):
        if name not in b:
            continue
        t=b[name]
        check(t in f and s[t-1]==stage and (t==n or s[t]>stage), "Stage mismatch")
        if stage<2:
            fingers(q[t-4:t+1],np.arange(t-4,t+1),t)
    check(set(range(0,b.get("withdrawal",n)+1,STRIDE)).issubset(set(f)),"Missing control image")
    if outcome["status"]=="withdrawn":
        check(b["settled"]-b["withdrawal"]==45 and np.all(u[-45:]==u[-1]),"Settlement")
    if full:
        crops=unpack(folder/"images.npz")["crops"]
        check(crops.shape==(len(f),4,128,128,3) and crops.dtype==np.uint8,"Crop shape")
        for name,t in b.items():
            obs=images(*(camera(folder/f"{name}-{k}.png") for k in ("workspace","wrist")))
            check(np.array_equal(obs,crops[np.searchsorted(f,t)]),"Mismatched checkpoint")
    return m,intent,outcome


def legacy(row):
    from training.fixture_b_zeroshot.common import load_local
    from training.rack_skills import localize_rack_scene,execute_carry,execute_place
    original=load_local("legacy_grasp","outputs/mini-pilot-v2/breakaway.py").execute_breakaway
    offset=load_local("legacy_measure","outputs/mini-pilot-v2/held_offset.py").held_offset
    folder=OUT/"slots"/row["slot"]
    m,intent,outcome=audit(row)
    check(row["role"]=="parity" and row["goal"][1]==13,"Regression role")
    pos=0
    def obs():
        return None,None,m["q"][pos]
    def step(u):
        nonlocal pos
        check(np.array_equal(u,m["targets"][pos]),f"Legacy mismatch at {pos}")
        pos+=1
    loc=localize_rack_scene(camera(folder/"start-workspace.png"),camera(folder/"start-wrist.png"),obs()[2])
    g=original(obs,step,loc["tab_xyz"],loc["tab_axis"],row["goal"][0],28.,10.7)
    b=outcome["boundaries"]
    check(pos==b["lift"] and g["lifted"],"Lift mismatch")
    corr=offset((None,camera(folder/"lift-wrist.png"),obs()[2]))
    args=(obs,step,loc["nest_xy"],loc["rack_axis"],corr)
    c=execute_carry(*args)
    check(c["arrived"] and pos==b["arrival"],"Arrival mismatch")
    p=execute_place(*args)
    check(pos==b["withdrawal"] and p["released"]==outcome["open_commanded"],"Placement mismatch")
    for i in range(45):
        jaw=.04 if p["released"] else .002
        step(np.r_[p["end_obs"][2][:7],jaw,jaw].astype(np.float32))
    check(pos==len(m["targets"]),"Trace length")
    return dict(goal=row["goal"],ticks=pos,targets=9*pos,seal=digest(folder/"seal.json"))


def parity():
    trials=[legacy(r) for r in scheduled() if r["role"]=="parity"]
    check(set(tuple(x["goal"]) for x in trials)==set(GOALS[:3]),"Incomplete legacy checks")
    return dict(scope="controller replay on identical sensor histories only",trials=trials,
                registry=digest(MANIFEST),total_ticks=sum(t["ticks"] for t in trials))


if __name__=="__main__":
    report=parity()
    print(report)
    path=REPORT/"parity.json"
    if path.exists():
        check(load(path)==report,"Receipt changed")
    else:
        publish(path,report)
