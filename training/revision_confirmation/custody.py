"""Reconcile all failed setup processes, reserved paths and successful sessions at closure."""
from .protocol import RUN, ROOT, OUT, REPORT, read, verify, checked, require, hashes, digest
from .sensors import store
from .precision_audit import verify_setups


def main():
    m = checked()
    verify(ROOT, read(RUN/"precision.json")["files"])
    verify(ROOT, read(RUN/"reset-recovery.json")["files"])
    verify(ROOT, read(RUN/"reset-recovery.json")["prior_receipts"])
    verify(ROOT, read(RUN/"serial.json")["files"])
    headers=verify_setups(("capture","execute"))
    require(headers==read(REPORT/"heading.json"),"Missing angle receipts")
    files=[]
    seal=digest(OUT/"decisions.sha256.json")
    jobs=[(j["reset"],x["trial"]) for j in m["scenes"] for x in j["jobs"]]
    require(len(jobs)==len(set(tid for _,tid in jobs))==1944,"Duplicate assignment")
    sessions={r["index"]:r for r in [read(p) for p in (OUT/"logs").glob("execute-*.json")]}
    require(len(sessions)==216 and all(r["code"]==0 for r in sessions.values()),"Session coverage")
    starts={tid:read(OUT/"audit/instrumentation"/tid/"trace.json")["start_ns"] for _,tid in jobs}
    for index,folder,limit in [(113,"stalled-reset",1017),(143,"stalled-init",1296)]:
        d=RUN/folder
        witness=read(d/"witness.json")
        files.extend(p for p in d.rglob("*") if p.is_file())
        stopped=read(next(d.rglob(f"execute-{index}-*.json")))
        earlier=[tid for tid,stamp in starts.items() if stamp<witness["at"]]
        require(witness["seal"]==seal and witness["completed"]==limit==len(earlier)
            and stopped["start"]<witness["at"]<stopped["end"]<sessions[index]["start"]
            and stopped["code"]==-9 and stopped["index"]==index
            and not set(earlier).intersection(t for i,t in jobs if i==index),"Interrupted process scope")
        if index==113:
            require(witness["no_live_frame"] and len(witness["empty_paths"])==5,"Missing pre-sensor witness")
            for p in witness["empty_paths"]:
                from pathlib import Path
                kept=d/Path(p).relative_to(OUT)
                require(kept.is_dir() and not list(kept.iterdir()),"Unexpected first-frame or action bytes")
            for p in [*list((d/"interventions").glob("*.json")),*list((d/"audit/support").glob("*.json"))]:
                require(digest(p)==digest(OUT/p.relative_to(d)),"Setup changed")
        else:
            require(witness["attempts"]==0 and not witness["setup_written"],"Late initialization")
    for p in (RUN/"setup-fault",RUN/"heading",RUN/"interrupted"):
        files.extend(q for q in p.rglob("*") if q.is_file())
    keys=["interrupted/incident.json","setup-fault/note.json","reset-recovery.json","serial.json"]
    store(REPORT/"custody.json",dict(incidents=keys,attempts=len(jobs),physical_replays=0,
        reserved_empty_directories=5,decision_seal=seal,successful_motion_sessions=len(sessions),
        files=hashes(files)))
    print("Verified custody, unchanged setup and no duplicated command execution")


if __name__=="__main__":
    main()
