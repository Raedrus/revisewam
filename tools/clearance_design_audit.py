"""Fresh verification of the locked clearance contrast, sensor readout and grip errors."""
import csv
import io
import math
from statistics import mean

from training.revision_clearance.panel import Panel, ROOT, COMMANDS, read, digest, verify, require
from training.revision_clearance.vision import STROKE_MM, clearance_mm
from training.revision_study.contracts import load_start
from training.revision_study.receipts import publish

REPORT=ROOT/"reports/revision-clearance-20261212"


def table(name,rows):
    stream=io.StringIO()
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    path=REPORT/name
    content=stream.getvalue().encode()
    if path.exists():
        require(path.read_bytes()==content,"Table changed")
    else:
        publish(path,content)


def audit(study):
    out=study.out
    plan=study.plan()
    receipt=read(out/"closed.json")
    require(receipt["evaluation"]==digest(out/"evaluated.sha256.json"),"Wrong closure")
    verify(out,read(out/"evaluated.sha256.json"))
    _,choices=study.choices(plan)
    jobs=read(out/"results/rows.json")
    logs=receipt["gate"]["execution"]
    physical,forecasts=[],[]
    for j in sorted(jobs,key=lambda x:(x["reset"],x["body_mm"])):
        sid=j["scene_id"]
        start=study.start(j)
        gap=clearance_mm(load_start(start,j["carry_goal_pose"],start).ws_pickup)
        require(j["seeds"]==choices["scenes"][sid]["seeds"],"Modified decisions")
        meta=dict(block=j["reset"],repeat=j["repeat"],condition=j["layout"],scene_id=sid,
                  body_mm=j["body_mm"],rgb_gap_mm=gap)
        for k,c in enumerate(COMMANDS):
            tid=j["branches"][str(c)]
            log=logs[sid]["motion"][k]
            require(log["trial_id"]==tid and log["command_mm"]==c,"Command mismatch")
            trace=j["traces"][k]
            y=j["outcomes"][k]
            gt=read(out/f"audit/trials/{tid}/ground-truth.json")["verdict"]
            require(gt["status"]==j["status"][k],"Verdict mismatch")
            physical.append(dict(**meta,trial_id=tid,command=c,verdict=gt["status"],lift=y["lifted"],
                arrived=y["arrived"],arrival_offset_mm=y["held_offset"],tab_slide_mm=log["tab_slide_mm"],
                tip_slide_mm=log["tip_slide_mm"],reset_discrepancy_mm=y["start_tab_rgb_delta_mm"],
                release=trace.get("released"),decision_z_mm=trace.get("decision_z_mm"),
                xy_mm=trace.get("decision_xy_error_mm"),stop=trace.get("stop_type"),
                command_count=trace.get("total_commands",0),max_action_error=trace.get("max_command_abs_error"),
                failed_checks=" ".join(f for f,v in gt["checks"].items() if not v)))
        for s,models in j["seeds"].items():
            actual=j["observed"].get(s)
            for arm,scores in models.items():
                mm=scores["choices"]["weighted"]
                obs=actual["choices"]["weighted"] if actual and "code" in scores else None
                errors=[math.dist(a,b) for a,b in zip(scores["code"],actual["code"])] if obs else [None]*3
                forecasts.append(dict(**meta,seed=s,arm=arm,choice=mm,seated=int(j["status"][COMMANDS.index(mm)]=="seated"),
                    observed_choice=obs,observed_seated=int(j["status"][COMMANDS.index(obs)]=="seated") if obs else None,
                    code_l2_neg12=errors[0],code_l2_pos12=errors[1],code_l2_pos32=errors[2],
                    forecast_seat12=scores["seat"][1],forecast_seat32=scores["seat"][2],
                    obs_seat12=actual["seat"][1] if obs else None,obs_seat32=actual["seat"][2] if obs else None))
    require(len(physical)==len(set(x["trial_id"] for x in physical))==plan["count"],"Lost outcomes")
    for b in receipt["gate"]["blocks"]:
        for label in ("tight","open"):
            require([x["command"] for x in physical if x["block"]==b["reset"] and x["condition"]==label
                     and x["verdict"]=="seated"]==b[label],"Failed independent winner check")
    table(study.name+"-trials.csv",physical)
    table(study.name+"-forecasts.csv",forecasts)
    # One start image per three executions. Descriptive only, no calibration or fit.
    print("RGB slide MAE in mm",mean(abs(min(STROKE_MM,max(0,x["rgb_gap_mm"]))-x["tab_slide_mm"])
                                    for x in physical))
    print(receipt["counts"],receipt["gate"]["blocks"])
    print("Controller steps",sum(x["command_count"] for x in physical),
          "max discrepancy",max(x["max_action_error"] for x in physical if x["max_action_error"] is not None))
    for arm in ("structured","direct","direct_aux","incumbent"):
        print(arm,[sum(x["seated"] for x in forecasts if x["seed"]==s and x["arm"]==arm) for s in "012"])
    return physical,forecasts


if __name__=="__main__":
    from training.revision_clearance.replicate import Replication
    audit(Panel())
    audit(Replication())
