"""Read and seal camera/joint diagnostics before opening any terminal results."""
import csv,io,json,sys,time
import cv2
import numpy as np
import torch
from training.fixture_b_zeroshot.common import load_local
from training.revision_sliding.audit import camera,no_files,replay_place
from training.revision_sliding.sensors import start
from training.revision_io_step90.endpoints import signal,STEP
from training.revision_io_timing.sensors import scene
from training.revision_stage2.predict import load_panel,_score_seed
from training.rack_skills import localize_rack_scene,finger_gap_m
from training.revision_discovery.data import checked_save
from .protocol import (ROOT,OUT,HERE,REPORT,COMMANDS,require,checked,hashes,
                       verify,read,digest)


def table(name,rows):
    buf=io.StringIO()
    writer=csv.DictWriter(buf,list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    checked_save(REPORT/name,buf.getvalue().encode())


def store(file,obj):
    checked_save(file,(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+"\n").encode())


def delta(a,b):
    d=a["tab_xyz"]-b["tab_xyz"]
    return dict(tab_xy_mm=float(np.linalg.norm(d[:2])*1000),
                tab_xyz_mm=float(np.linalg.norm(d)*1000),
                nest_xy_mm=float(np.linalg.norm(a["nest_xy"]-b["nest_xy"])*1000))


def read_images(folder,prefix):
    return [camera(folder/(prefix+k+".png")) for k in ("workspace","wrist")]


def same(a,b):
    return all(np.array_equal(x,y) for x,y in zip(a,b,strict=True))


def measure(j,job,views,ref,q,rank,panel,offset):
    t=job["trial"]
    folder=OUT/"audit/instrumentation"/t
    live=OUT/"live"/t
    trial=OUT/"trials"/t
    trace=read(folder/"trace.json")
    verify(folder,trace["files"])
    verify(live,read(live/"receipt.json"))
    readback=read(OUT/"audit/attempts"/t/"receipt.json")
    require(trace["receipt"]==digest(OUT/"audit/attempts"/t/"receipt.json"),"Unbound trace")
    for name in ("encoders.npz","lift-wrist.png"):
        f=f"trials/{t}/{name}"
        verify(OUT,{f:readback["files_sha256"][f]})
    raw=read_images(live,"")
    used=read_images(folder,"reset-")
    require(same(used,views if job["mode"]=="shared" else raw),"Wrong RGB arm")
    with np.load(folder/"sensors.npz") as a,np.load(trial/"encoders.npz") as b:
        require(np.array_equal(q,a["q_reset"]) and np.array_equal(q,b["q_start"]),"Joints changed")
        qlift=b["q_lift"]
        if trace["place"] is not None:
            history,targets=a["q_place"],a["targets"]
    lift=camera(trial/"lift-wrist.png")
    with no_files():
        loc=localize_rack_scene(*used,q)
        actual=localize_rack_scene(*raw,q)
        obs=start(*raw,q)
        new={str(k):COMMANDS[np.argmax(_score_seed(e,obs)["incumbent"]["weighted"])] for k,e in panel.items()}
    fields=dict(condition=j["reset"]+1,block=j["block"]+1,layout=j["layout"],scene=j["scene_id"],**job,
                live_equal_start=same(raw,views),used_equal_start=same(used,views),
                **delta(loc,ref),**{"live_"+k:v for k,v in delta(actual,ref).items()},
                **{"decision_"+k:float(v) for k,v in scene(ref).items()},
                **{"used_"+k:float(v) for k,v in scene(loc).items()},
                **{"live_"+k:float(v) for k,v in scene(actual).items()},
                **{"choice_"+k:v for k,v in rank["choices"].items()},
                **{"rerank_"+k:v for k,v in new.items()},
                correction_mm=None,gap_mm=None,step90_mm=None,place_steps=0)
    if trace["place"] is not None:
        with no_files():
            pos,corr,replayed,released=replay_place(*used,q,lift,qlift,offset,history)
            step90=signal(history[STEP],pos["nest_xy"],pos["rack_axis"],corr)["xy_mm"] if len(targets)>=STEP else None
        saved=trace["place"]
        require(np.array_equal(replayed,targets) and released==saved["released"] and corr==saved["grasp_mm"]
                and all(np.array_equal(pos[k],saved[k]) for k in ("rack_axis","nest_xy")),"Control replay")
        fields.update(correction_mm=corr,gap_mm=float(1000*finger_gap_m(history[0])),
                      step90_mm=step90,place_steps=len(targets))
    return fields


@torch.no_grad()
def run(follow):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    m=checked()
    verify(OUT,read(OUT/"decisions.sha256.json"))
    decisions=read(OUT/"decisions.json")["scenes"]
    offset=load_local("shared_rgb_diagnostic_offset","outputs/mini-pilot-v2/held_offset.py").held_offset
    panel=load_panel()
    files=[HERE/"sensors.py",OUT/"readback.json",OUT/"decisions.sha256.json"]
    rows=[]
    for j in m["scenes"]:
        sid=j["scene_id"]
        start_dir=OUT/"starts"/sid
        verify(start_dir,read(start_dir/"receipt.json"))
        with np.load(start_dir/"encoders.npz") as enc:
            q=enc["q_start"]
        views=read_images(start_dir,"start-")
        ref=localize_rack_scene(*views,q)
        for job in j["jobs"]:
            t=job["trial"]
            trace=OUT/"audit/instrumentation"/t/"trace.json"
            deadline=time.monotonic()+300
            while follow and not trace.exists() and time.monotonic()<deadline:
                time.sleep(1)
            rows.append(measure(j,job,views,ref,q,decisions[sid],panel,offset))
            files.extend([trace,OUT/"live"/t/"receipt.json",OUT/"audit/attempts"/t/"receipt.json"])
        print("Replayed through condition",j["reset"]+1,flush=True)
    require(len(rows)==216,"Incomplete readback")
    for e in panel.values():
        e.assert_frozen()
    table("sensors.csv",rows)
    store(OUT/"measurements.json",hashes(files+[REPORT/"sensors.csv"]))
    print(len(rows),"sensor records",sum(r["place_steps"] for r in rows),"PLACE commands")


if __name__=="__main__":
    run("--follow" in sys.argv)
