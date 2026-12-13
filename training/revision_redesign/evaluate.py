"""Independent grading and paired rendering readback. No imports from the trainers."""
import csv,io,sys
from collections import Counter
from itertools import combinations
from statistics import fmean
import numpy as np
from training.revision_qualification.campaign import validate_trace
from training.revision_qualification.geometry import verify_geometry
from training.revision_stage2.verify_execution import _branch,_encoders,_seat
from training.revision_sliding.audit import camera,replay_place,no_files
from training.fixture_b_zeroshot.common import load_local
from training.revision_discovery.data import checked_save
from .common import OUT,REPORT,REF,verify,read,require,hashes,digest
from .collect import checked,SUBJECTS


def table(name,rows):
    buf=io.StringIO()
    w=csv.DictWriter(buf,list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    checked_save(REPORT/name,buf.getvalue().encode())


def grade(stage):
    m=checked(stage)
    root=OUT/stage
    if stage=="train":
        require((OUT/"B/seal.json").exists(),"Finish visual learning before any physical audit")
    elif stage=="dev":
        require((root/"review.json").exists(),"Seal blind review before audit")
    sealed=root/"decisions.sha256.json"
    verify(root,read(sealed))
    sha=digest(sealed)
    require(read(root/"readback.json")["seal"]==sha,"Broken decisions")
    offset=load_local("redesign_visual_offset","outputs/mini-pilot-v2/held_offset.py").held_offset
    trials=[]
    interrupted=set()
    if stage=="dev" and (root/"continuation.json").is_file():
        spec=read(root/"continuation.json")
        from .common import ROOT
        verify(ROOT,spec["files"])
        interrupted=set(spec["interrupted"])
    for j in m["scenes"]:
        sid=j["scene_id"]
        if j["replica"]==0:
            a=read(root/"interventions"/f"capture-{sid}.json")
            verify_geometry(j,a)
            require(a==read(root/"interventions"/f"execute-{sid}.json"),"Geometry changed")
        capture=read(root/"audit/capture-geometry"/(sid+".json"))
        _seat(capture,j["carry_goal_pose"])
        path=root/"starts"/sid
        verify(path,read(path/"receipt.json"))
        q0=_encoders(path)
        previous=sealed.stat().st_mtime_ns
        for cmd in j["order"]:
            tid=j["branches"][str(cmd)]
            folder=root/"audit/instrumentation"/tid
            if tid in interrupted:
                require(not (folder/"trace.json").exists(),"Unexpected completion")
                status,arrival="unknown",None
                receipt=root/"audit/attempts"/tid/"receipt.json"
                if receipt.exists():
                    status,event=_branch(root,j,cmd,sha,previous,q0,capture)
                    arrival=event["arrived"]
                trials.append(dict(condition=j["reset"],rep=j["replica"],scene=sid,trial=tid,
                    command=cmd,mode=j["mode"],status=status,arrived=arrival,released=None,steps=None,
                    x_mm=None,y_mm=None,z_mm=None,correction_mm=None,gap_mm=None))
                continue
            trace=read(folder/"trace.json")
            require(trace["start_ns"]>=previous,"Decision or order drift")
            previous=trace["end_ns"]
            status,event=_branch(root,j,cmd,sha,sealed.stat().st_mtime_ns,q0,capture)
            tr=validate_trace(root,j,cmd,event,sha)
            views=[camera(folder/f"reset-{v}.png") for v in ("workspace","wrist")]
            if j["mode"]=="cached":
                require(all(np.array_equal(im,camera(REF/"starts"/j["cache_id"]/f"start-{v}.png"))
                            for im,v in zip(views,("workspace","wrist"))),"Cached RGB was not used")
            row=dict(condition=j["reset"],rep=j["replica"],scene=sid,trial=tid,command=cmd,
                     mode=j["mode"],status=status,arrived=event["arrived"],released=tr.get("released",False),
                     steps=tr.get("total_commands",0),x_mm=None,y_mm=None,z_mm=None,correction_mm=None,gap_mm=None)
            if event["arrived"]:
                trial=root/"trials"/tid
                lift=camera(trial/"lift-wrist.png")
                with np.load(folder/"sensors.npz") as a,np.load(trial/"encoders.npz") as b:
                    reset,hist,cmds,ql=a["q_reset"],a["q_place"],a["targets"],b["q_lift"]
                with no_files():
                    loc,d,actual,released=replay_place(*views,reset,lift,ql,offset,hist)
                require(np.array_equal(actual,cmds) and released==tr["released"],"Motion replay mismatch")
                row.update(zip(("x_mm","y_mm","z_mm"),(1000*loc["tab_xyz"]).tolist()))
                row.update(correction_mm=float(d),gap_mm=float(1000*hist[0,7:].sum()))
            trials.append(row)
    require(len(trials)==m["count"]==len({r["trial"] for r in trials}),"Incomplete panel")
    require({r["trial"] for r in trials}=={p.name for p in (root/"audit/attempts").iterdir()},"Attempt mismatch")
    table(stage+"-attempts.csv",trials)
    if stage=="diag":
        groups=[]
        for i in range(8):
            for cmd in (12,32):
                t=[r for r in trials if r["condition"]==i and r["command"]==cmd]
                require(len(t)==3,"Missing repeat")
                ranges={k:max(r[k] for r in t)-min(r[k] for r in t) for k in
                        ("x_mm","y_mm","z_mm","correction_mm","gap_mm") if all(r["arrived"] for r in t)}
                groups.append(dict(source=SUBJECTS[i//2],command=cmd,mode=t[0]["mode"],
                        seats=sum(r["status"]=="seated" for r in t),**ranges))
        table("diagnostic.csv",groups)
        for mode in ("cached","fresh"):
            x=[r for r in groups if r["mode"]==mode]
            print(mode,sum(0<r["seats"]<3 for r in x),"variable sets,",sum(r["seats"] for r in x),"seats",
                  {k:fmean(v[k] for v in x) for k in ranges})
    index=hashes([*sorted((root/"audit/attempts").glob("*/receipt.json")),
                  *sorted((root/"audit/instrumentation").glob("*/trace.json")),
                  *sorted((root/"interventions").glob("*.json")),sealed,root/"readback.json",
                  REPORT/(stage+"-attempts.csv")])
    import json
    checked_save(root/"evaluated.json",(json.dumps(index,sort_keys=True,indent=2)+"\n").encode())
    print(stage,len(trials),Counter(r["status"] for r in trials),sum(r["steps"] or 0 for r in trials))


if __name__=="__main__":
    grade(sys.argv[1])
