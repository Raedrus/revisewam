"""Post-execution physical checks, kept separate from training labels."""
import sys
import numpy as np
from training.fixture_seat_evaluation.terminal import score_terminal,SeatGeometry
from training.fixture_b_zeroshot.common import receipt_files
from training.revision_qualification.campaign import validate_trace
from training.revision_stage2.verify_execution import _seat
from training.rack_skills import tip_pose,finger_gap_m
from training.revision_discovery.data import checked_save
from .collect import OUT,STAGES,HOLDS,load,seal,write,read,require,digest,verify,check_geometry


def gate(rows):
    hits = []
    for b in range(3):
        group = [r for r in rows if r["reset"]==b and r["fixture"]=="B"]
        a,z = [next(r for r in group if r["hold"]==c) for c in (-21,2)]
        correct = (a["arrived"] and z["arrived"] and a["offset"] is not None and z["offset"] is not None
                   and -23<=a["offset"]<=-19 and 0<=z["offset"]<=4)
        w = [r["hold"] for r in (a,z) if r["status"]=="seated"]
        hits.append(w[0] if correct and len(w)==1 else None)
    return dict(winners=hits,passed=hits[-1] is not None and hits.count(hits[-1])>=2)


def grade(phase):
    _,jobs = load(phase)
    folder = OUT/phase
    decision = digest(OUT/"lock.json")
    records = []
    for j in jobs:
        sid = j["scene_id"]
        check_geometry(j,read(folder/"layout"/f"{sid}.json"))
        capture = read(folder/"audit/capture-geometry"/f"{sid}.json")
        _seat(capture,j["carry_goal_pose"])
        start = folder/"starts"/sid
        verify(start,read(start/"receipt.json"))
        times = []
        for h in j["order"]:
            tid=j["branches"][str(h)]
            r = read(folder/"audit/attempts"/tid/"receipt.json")
            require((r["scene_id"],r["trial_id"],r["command_mm"],r["decision_seal_sha256"])==
                    (sid,tid,h,decision) and set(r["files_sha256"])==set(receipt_files(tid)),"Identity")
            verify(folder,r["files_sha256"])
            times.append(r["started_ns"])
            audit = folder/"audit/trials"/tid
            event = read(audit/"outcomes.json")
            proof = validate_trace(folder,j,h,event,decision)
            gt = read(audit/"ground-truth.json")
            require(gt["terminal_tick"]==event["withdrawn_tick"]+45 and gt["decision_seal_sha256"]==decision
                    and gt["usd_prim_bounds"]==capture["usd_prim_bounds"] and
                    gt["seat_geometry"]==capture["seat_geometry"],"Terminal state changed")
            joints = np.array(gt["terminal_joints"],dtype=np.float32)
            v = gt["verdict"]
            require(score_terminal(v["root_link_state_w"],SeatGeometry(**gt["seat_geometry"]),
                    tip_z_m=float(tip_pose(joints)[0][2]),finger_gap_m=finger_gap_m(joints))==v,"Grade drift")
            records.append(dict(trial=tid,scene=sid,session=j["session_id"],fixture=j["fixture"],reset=j["reset"],
                    hold=h,arrived=event["arrived"],offset=event.get("held_offset"),depth=event.get("depth_mm"),
                    released=proof.get("released",False),stop=proof.get("stop_type"),status=v["status"],
                    steps=proof.get("total_commands",0),error=proof.get("max_command_abs_error",0)))
        require(times==sorted(set(times)) and times[0]>read(OUT/"precommit.json")["time_ns"],"Order")
    require(len({r["trial"] for r in records})==8*STAGES[phase][1] and
            {p.name for p in (folder/"audit/attempts").iterdir()}=={r["trial"] for r in records},"Incomplete")
    report = dict(records=records,arrived=sum(r["arrived"] for r in records),
                  seats=sum(r["status"]=="seated" for r in records),steps=sum(r["steps"] for r in records),
                  max_error=max(r["error"] for r in records))
    if phase=="qualify":
        report.update(gate(records))
    if (folder/"closed.json").exists():
        verify(folder,read(folder/"closed.json"))
        require(report==read(folder/"grade.json"),"Results differ")
    else:
        write(folder/"grade.json",report)
        paths = [p.relative_to(folder) for p in folder.rglob("*") if p.is_file() and
                 (p.suffix in (".json",".log") and "blind" not in str(p))]
        write(folder/"closed.json",seal(folder,sorted(paths)))
    print({k:v for k,v in report.items() if k!="records"})
    return report


if __name__=="__main__":
    grade(sys.argv[1])
