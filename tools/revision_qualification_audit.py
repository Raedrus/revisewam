"""Independent count audit for closed development runs. No fitting or simulation."""
from collections import Counter
import csv
import io
import json
from statistics import median
import sys

import numpy as np

from training.revision_qualification.protocol import Study, COMMANDS, ROOT, read, require, verify, digest
from training.revision_stage2.verify_execution import verify_execution
from training.revision_study.receipts import publish

REPORT=ROOT/"reports/revision-qualification-20261212"
ARMS=("incumbent","structured","direct","direct_aux")


def output(name, data):
    stream=io.StringIO()
    writer=csv.DictWriter(stream,fieldnames=list(data[0]))
    writer.writeheader()
    writer.writerows(data)
    buf=stream.getvalue().encode()
    path=REPORT/name
    if path.exists():
        require(path.read_bytes()==buf, f"Changed table {name}")
    else:
        publish(path,buf)


def audit(name):
    st=Study(name)
    out=st.out
    receipt=read(out/"closed.json")
    require(receipt["evaluation"]==digest(out/"evaluated.sha256.json"),"Wrong evaluation hash")
    verify(out,read(out/"evaluated.sha256.json"))
    plan=st.plan()
    decision_hash,issued=st.choices(plan)
    jobs=verify_execution(out,plan,decision_hash)
    results=read(out/"results/diagnosis.json")
    rows={j["scene_id"]:j for j in read(out/"results/rows.json")}
    summary=read(out/"results/summary.json")
    require(receipt["gate"]==summary["gate"], "Gate mismatch")
    extras=read(out/"historical-controls.json") if name!="coverage" else {}
    executions=[]
    choices=[]
    for job in sorted(jobs,key=lambda x:(x["reset"],x["side"],x["lip"],x.get("layout",""),x.get("variant",""))):
        sid=job["scene_id"]
        row=rows[sid]
        forecast=issued["scenes"][sid]
        require(all(row[k]==v for k,v in (job|forecast).items()),"Panel join changed")
        success=[c for c,y in zip(COMMANDS,job["status"],strict=True) if y=="seated"]
        identity=dict(reset=job["reset"],held_out_repeat=job["repeat"],side=job["side"],lip=job["lip"],
                      layout=job.get("layout","B"),variant=job.get("variant","base"),scene_id=sid)
        for i,cmd in enumerate(COMMANDS):
            tid=job["branches"][str(cmd)]
            t=row["traces"][i]
            e=job["outcomes"][i]
            path=out/"audit/instrumentation"/tid
            meta=read(path/"trace.json")
            verify(path,meta["files"])
            motion=summary["gate"].get("execution",{}).get(sid,{}).get("grasp",[{}]*3)[i]
            if motion:
                require(motion["trial_id"]==tid,"Grasp join error")
            executions.append(dict(**identity,command_mm=cmd,trial_id=tid,status=job["status"][i],
                    lifted=e["lifted"],arrived=e["arrived"],arrival_offset_mm=e["held_offset"],
                    start_rgb_delta_mm=e["start_tab_rgb_delta_mm"],opportunity=bool(success),
                    **{k:t.get(k) for k in ("correction_mm","decision_z_mm","true_min_tip_z_mm",
                    "decision_xy_error_mm","decision_gap_mm","stop_type","z_failed","xy_failed","gap_failed",
                    "stalled","jammed","released","total_commands","max_command_abs_error")},
                    **{k:motion.get(k) for k in ("tip_slide_mm","tab_slide_mm","tab_x_before_mm","tab_x_end_mm")}))
        for seed,models in forecast["seeds"].items():
            extra=extras.get(sid,{}).get(seed,{})
            for arm,r in (models|extra).items():
                choice=COMMANDS[int(np.argmax(r["weighted"]))]
                require(r["choices"]["weighted"]==choice,"Argmax error")
                sub=row["observed"].get(seed) if arm in ("structured","incumbent") else None
                alternate=sub["choices"]["weighted"] if sub else None
                choices.append(dict(**identity,seed=seed,arm=arm,choice_mm=choice,success=int(choice in success),
                    seat_only_mm=r["choices"]["seat"],max_weighted=max(r["weighted"]),opportunity=bool(success),
                    observed_mm=alternate,observed_success=int(alternate in success) if sub else None,
                    gap_rule_mm=forecast["references"]["gap_aware"],gap_rule_success=int(forecast["references"]["gap_aware"] in success)))
    require(len({x["trial_id"] for x in executions})==plan["count"]==len(executions),"Wrong count")
    for arm in ARMS:
        for seed in ("0","1","2"):
            subset=[r for r in choices if r["seed"]==seed and r["arm"]==arm]
            require(len(subset)==len(jobs) and sum(r["success"] for r in subset)==
                    results["seeds"][seed][arm]["weighted"]["successes"],"Mismatched success counts")
    output(f"{name}-executions.csv",executions)
    output(f"{name}-choices.csv",choices)
    logs=[read(p) for p in (out/"logs").glob("*.json")]
    print(name,receipt["counts"],"launches",len(logs),"errors",sum(x["returncode"]!=0 for x in logs),
          "wall time",round((max(x["end_ns"] for x in logs)-min(x["start_ns"] for x in logs))/1e9,1),
          "commands",sum(r["total_commands"] or 0 for r in executions),
          "replay error",max(r["max_command_abs_error"] or 0 for r in executions))
    for side in ("left","right"):
        panel=[r for r in executions if r["side"]==side]
        if not panel:
            continue
        print(side,Counter(r["stop_type"] for r in panel),Counter(r["status"] for r in panel))
        for arm in sorted(set(r["arm"] for r in choices)):
            print(arm,[sum(r["success"] for r in choices if r["side"]==side and r["arm"]==arm and r["seed"]==s)
                       for s in ("0","1","2")])
        print("RGB",sum(r["gap_rule_success"] for r in choices if r["side"]==side and r["arm"]=="incumbent" and r["seed"]=="0"))


if __name__=="__main__":
    for name in sys.argv[1:]:
        audit(name)
