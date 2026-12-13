"""Extract +32 inputs from raw images and measured encoders, without terminal data."""
import json
from pathlib import Path
import numpy as np
import torch

from training.rack_skills import localize_rack_scene,tip_pose
from training.fixture_b_zeroshot.common import load_local,seal
from training.breakaway_hold_repair_v2.arrival_depth import estimate_depth
from training.revision_io_repeat.study import OUT as SOURCE, ROOT, REPORT as PRIOR, read, verify, require, digest
from training.revision_sliding.audit import camera,no_files,replay_place
from training.revision_sliding.sensors import rgb
from training.revision_qualification.trace_check import _decision
from training.revision_stage2.predict import load_panel
from training.revision_study.fit import configure
from training.revision_discovery.data import checked_save
from training.world_model.dataset import WRIST_HAND_CROP_FRAC

HERE=Path(__file__).resolve().parent
OUT=ROOT/"outputs/revision-io-timing-20261213-v1"
REPORT=ROOT/"reports/revision-io-timing-20261213"
PLAN=ROOT/"plans/revision-io-timing.md"
SCHEDULE="080717f926d0f7ea803194309448d2a239c85aacd4d28b4d142112d77b29b2b3"
HZ=30


def store(path,obj):
    checked_save(path,(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+"\n").encode())


def axis_angle(axis):
    return float(np.arctan2(axis[1],axis[0]))


def scene(loc):
    return dict(tab_x=1000*loc["tab_xyz"][0],tab_y=1000*loc["tab_xyz"][1],
                tab_z=1000*loc["tab_xyz"][2],tab_yaw=np.degrees(axis_angle(loc["tab_axis"])),
                nest_x=1000*loc["nest_xy"][0],nest_y=1000*loc["nest_xy"][1],
                nest_yaw=np.degrees(axis_angle(loc["rack_axis"])))


def fingers(q):
    a,b=map(float,q[7:9])
    return dict(gap=(a+b)*1000,asymmetry=(a-b)*1000)


def hand(img,q,offset):
    depth=estimate_depth(img,q)
    require(depth is not None,"Unreadable wrist image")
    return dict(offset=offset((None,img,q)),depth=depth["depth_mm"],**fingers(q))


def motion(q,target,axis):
    pos,_,yaw=tip_pose(q)
    err=1000*(pos[:2]-target)
    r=yaw-axis_angle(axis)
    return dict(along=err@axis,across=err@np.array([-axis[1],axis[0]]),height=1000*pos[2],
                xy=np.linalg.norm(err),yaw=np.degrees(np.arctan2(np.sin(r),np.cos(r))),**fingers(q))


def extract(i,sid,tid,offset,panel):
    start=SOURCE/"starts"/sid
    folder=SOURCE/"trials"/tid
    sensors=SOURCE/"audit/instrumentation"/tid
    trace=read(sensors/"trace.json")
    receipt=read(SOURCE/"audit/attempts"/tid/"receipt.json")
    require(trace["receipt"]==digest(SOURCE/"audit/attempts"/tid/"receipt.json") and
            trace["scene_id"]==receipt["scene_id"]==sid and trace["trial_id"]==receipt["trial_id"]==tid and
            trace["command_mm"]==receipt["command_mm"]==32,"Wrong trial")
    verify(sensors,trace["files"])
    files=("lift-wrist.png","arrival-wrist.png","encoders.npz")
    verify(SOURCE,{f"trials/{tid}/{k}":receipt["files_sha256"][f"trials/{tid}/{k}"] for k in files})
    verify(start,{k:read(start/"receipt.json")[k] for k in ("start-workspace.png","start-wrist.png","encoders.npz")})
    with np.load(sensors/"sensors.npz",allow_pickle=False) as a,np.load(folder/"encoders.npz",allow_pickle=False) as b, np.load(start/"encoders.npz",allow_pickle=False) as c:
        q0,q,cmd,ticks=a["q_reset"],a["q_place"],a["targets"],a["ticks"]
        ql,qa,qs=b["q_lift"],b["q_arrival_hist"],c["q_start"]
    frames=[f["tick"] for f in trace["frames"]]
    require(np.array_equal(qs,q0) and qa.shape==(4,9) and np.array_equal(qa[-1],q[0])
            and np.array_equal(ticks,frames[2]+np.arange(len(q))) and len(q)==len(cmd)+1,"Alignment")
    views=[camera(start/f"start-{v}.png") for v in ("workspace","wrist")]
    actual=[camera(sensors/f"reset-{v}.png") for v in ("workspace","wrist")]
    lift,arrival=[camera(folder/f) for f in files[:2]]
    with no_files():
        before=localize_rack_scene(*views,qs)
        loc,d,replayed,released=replay_place(*actual,q0,lift,ql,offset,q)
        require(np.array_equal(replayed,cmd) and released,"Release replay mismatch")
        axis=loc["rack_axis"]/np.linalg.norm(loc["rack_axis"])
        target=loc["nest_xy"]+d*.001*axis
        n,reason,*_=_decision(q,target)
        require(len(q)>n+32 and np.all(cmd[n:n+22,7:]>0),"Incomplete opening")
        hl=hand(lift,ql,offset)
        ha=hand(arrival,qa[-1],offset)
        ha["offset_change"]=ha["offset"]-hl["offset"]
        w=rgb(arrival,WRIST_HAND_CROP_FRAC)[None]
        f=torch.from_numpy(qa[None,:,7:9].copy())
        feat=torch.cat([f,f.sum(2,keepdim=True)],dim=2)
        for s,e in panel.items():
            code=e.teacher.reader(w,feat)[0]
            ha.update({f"code_{s}_{k}":float(v) for k,v in enumerate(code)})
        series=[motion(a,target,axis) for a in q[:n+33]]
    return dict(reset=i,scene=sid,trial=tid,steps=len(cmd),decision=n,stop=reason,
                start=scene(before),reset_view=scene(loc),lift=hl,arrival=ha,series=series)


@torch.no_grad()
def run():
    configure("cpu")
    verify(SOURCE,{"manifest.json":SCHEDULE})
    manifest=read(SOURCE/"manifest.json")
    require(manifest["broad_count"]==12 and manifest["capture"]["control_hz"]==HZ,"Cohort or rate")
    jobs=sorted((j for j in manifest["scenes"] if j["reset"]<12),key=lambda j:j["reset"])
    require([j["reset"] for j in jobs]==list(range(12)),"Incomplete broad set")
    panel=load_panel()
    offset=load_local("io_timing_offset","outputs/mini-pilot-v2/held_offset.py").held_offset
    rows=[extract(j["reset"]+1,j["scene_id"],j["branches"]["32"],offset,panel) for j in jobs]
    for e in panel.values():
        e.assert_frozen()
    require(len(set(r["trial"] for r in rows))==12,"Duplicate trace")
    store(OUT/"features.json",rows)
    paths=[PLAN,HERE/"sensors.py",HERE/"compare.py",OUT/"features.json",SOURCE/"manifest.json",
           ROOT/"training/rack_skills.py",ROOT/"training/revision_qualification/trace_check.py",
           ROOT/"training/revision_sliding/audit.py",ROOT/"outputs/mini-pilot-v2/held_offset.py",
           ROOT/"training/breakaway_hold_repair_v2/arrival_depth.py"]
    for r in rows:
        paths.extend([SOURCE/"audit/instrumentation"/r["trial"]/"trace.json",
                      SOURCE/"audit/attempts"/r["trial"]/"receipt.json",SOURCE/"starts"/r["scene"]/"receipt.json"])
    store(OUT/"lock.json",dict(sources=seal(ROOT,[p.relative_to(ROOT) for p in paths]),
                              teachers=[e.teacher.digest for e in panel.values()]))
    print("Verified",len(rows),"trials,",sum(r["steps"] for r in rows),"PLACE commands")


if __name__=="__main__":
    run()
