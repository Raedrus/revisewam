"""Post-run verifier. Physical state enters only here for grading and integrity."""
import csv,sys
from collections import Counter
from training.revision_qualification.campaign import validate_trace
from training.revision_qualification.geometry import verify_geometry
from training.revision_stage2.verify_execution import _branch,_encoders,_seat
from .protocol import (OUT,REPORT,ROOT,HERE,checked,branch,require,hashes,
                       digest,verify,read)
from .sensors import store,table
from .rank import run


def grade():
    spec=checked()
    require(read(REPORT/"boundary.json")["exact"],"Unverified sensor boundary")
    verify(ROOT,read(OUT/"measurements.json"))
    with (REPORT/"sensors.csv").open() as f:
        sensors=list(csv.DictReader(f))
    require(len(sensors)==spec["count"]==1944,"Incomplete measurement stream")
    ids=[j["scene_id"] for j in spec["scenes"]]
    verify(OUT,read(OUT/"decisions.sha256.json"))
    seal=digest(OUT/"decisions.sha256.json")
    replay=read(OUT/"readback.json")
    ranks=read(OUT/"decisions.json")
    require(ranks["issued"]<= (OUT/"decisions.sha256.json").stat().st_mtime_ns<=replay["verified_ns"]
            and replay["seal"]==seal and replay["exact"],"Unverified ranking")
    require(run(ids)==ranks["scenes"],"Frozen ranking mismatch")
    tids={job["trial"] for j in spec["scenes"] for job in j["jobs"]}
    for name in ("trials","scoring","live","audit/attempts","audit/instrumentation","audit/trials","audit/transport"):
        require({p.name for p in (OUT/name).iterdir()}==tids,"Unexpected trial population "+name)
    require({p.name for p in (OUT/"interventions").iterdir()}==
        {f"{phase}-{sid}.json" for sid in ids for phase in ("capture","execute")},"Unexpected intervention log")
    require({p.name for p in (OUT/"starts").iterdir()}==set(ids),"Start coverage")
    logs=[read(p) for p in (OUT/"logs").glob("*.json")]
    require(Counter((r["index"],r["phase"]) for r in logs if r["code"]==0)==
            Counter((k,s) for k in range(len(ids)) for s in ("capture","execute")),"Session mismatch")
    rows=[]
    files=[HERE/"evaluate.py",OUT/"measurements.json"]
    for j in spec["scenes"]:
        sid=j["scene_id"]
        geom=OUT/"interventions"/("capture-"+sid+".json")
        actual=OUT/"interventions"/("execute-"+sid+".json")
        verify_geometry(j,read(geom))
        require(read(geom)==read(actual),"Changed physical layout")
        support=OUT/"audit/support"/("execute-"+sid+".json")
        require(read(support)==read(OUT/"audit/support"/("capture-"+sid+".json")),"Changed support")
        files.extend([actual,support])
        capture=read(OUT/"audit/capture-geometry"/(sid+".json"))
        _seat(capture,j["carry_goal_pose"])
        start=OUT/"starts"/sid
        verify(start,read(start/"receipt.json"))
        q=_encoders(start)
        session=next(r for r in logs if r["phase"]=="execute" and r["index"]==j["reset"] and r["code"]==0)
        require(replay["verified_ns"]<session["start"],"Early motion")
        prev=session["start"]
        for job in j["jobs"]:
            t,c=job["trial"],job["command"]
            row=sensors[len(rows)]
            require(all(row[k]==str(v) for k,v in job.items()) and row["scene"]==sid,"Pair order")
            require(all(int(row["choice_"+k])==v for k,v in ranks["scenes"][sid]["choices"].items()),"Changed picks")
            tr=read(OUT/"audit/instrumentation"/t/"trace.json")
            require(prev<=tr["start_ns"]<=tr["end_ns"]<=session["end"],"Out of order")
            prev=tr["end_ns"]
            b=branch(j,job)
            status,event=_branch(OUT,b,c,seal,replay["verified_ns"],q,capture)
            info=validate_trace(OUT,b,c,event,seal)
            require(abs(event["start_tab_rgb_delta_mm"]-float(row["tab_xyz_mm"]))<1e-8,"Localization mismatch")
            require(info.get("total_commands",0)==int(row["place_steps"]),"Command count mismatch")
            released=info.get("released",False)
            require(status!="seated" or released,"Seat without release")
            rows.append(row|dict(status=status,lifted=int(event["lifted"]),arrived=int(event["arrived"]),
                      released=int(released),stop=info.get("stop_type","transport_failure"),
                      descent=info.get("descent_commands"),seated=int(status=="seated")))
        print("Verified condition",j["reset"]+1,flush=True)
    table("attempts.csv",rows)
    files.extend((OUT/"logs").glob("*.json"))
    store(OUT/"evaluated.json",hashes(files+[REPORT/"attempts.csv"]))
    print(len(rows),Counter(x["status"] for x in rows),sum(int(x["place_steps"]) for x in rows))


if __name__=="__main__":
    grade()
