"""Choice sealing, forced bank replay and post-withdrawal diagnostics."""
import argparse
from collections import Counter
import time

import cv2
import numpy as np
import torch

from training.fixture_b_zeroshot.common import seal
from training.revision_stage2.diagnose import diagnose
from training.revision_stage2.predict import load_panel, predict, observed
from training.revision_stage2.verify_execution import verify_execution, _seat, _encoders
from training.revision_study.contracts import COMMANDS
from training.revision_study.receipts import write, verify, digest
from .protocol import CODE, ROOT, PILOT, PILOT_HASH, Study, read, require, decision_members
from .trace_check import verify_trace


def lock(study):
    out = study.out
    plan = study.plan()
    panel = load_panel()
    files = [CODE/"campaign.py", CODE/"trace_check.py", PILOT/"complete.json", *PILOT.glob("seed-*/models/*.pt"),
             *(ROOT/"outputs/wm-full-v1").glob("seed_*/bundle.pt"),
             *(ROOT/"outputs/breakaway-hold-repair-v3/models/rvq-v3").glob("*.pt")]
    require(not (out/"audit/attempts").exists(), "Existing attempts")
    for job in plan["scenes"]:
        folder = study.start(job)
        _encoders(folder)
        path = out/"audit/capture-geometry"/(job["scene_id"]+".json")
        _seat(read(path), job["carry_goal_pose"])
        files.extend([path, folder/"receipt.json"])
    if study.name != "coverage":
        files.extend(study.config.validate_capture(out,plan))
    hashes = seal(ROOT, sorted(p.relative_to(ROOT) for p in files))
    hashes.update(read(out/"precommit.json")["sources"])
    hashes.update(read(PILOT/"sources.json"))
    verify(ROOT,hashes)
    write(out/"lock.json",dict(files=hashes, pilot=PILOT_HASH, precommit=digest(out/"precommit.sha256.json"),
          manifest=digest(out/"manifest.json"), commands_mm=list(COMMANDS), primary="weighted",
          teachers={str(s):entry.teacher.provenance for s,entry in panel.items()},
          frozen_at_ns=time.time_ns(), purpose="development", controller="training/rack_skills.py",
          evaluator="training/fixture_seat_evaluation/terminal.py"))
    print("Locked",len(plan["scenes"]),"starts",flush=True)


def forecast(study,plan):
    panel = load_panel()
    return dict(commands_mm=list(COMMANDS),primary="weighted",scenes={
        j["scene_id"]:predict(panel,study.start(j),j["carry_goal_pose"]) for j in plan["scenes"]})


def issue(study, replay=False):
    out,plan=study.out,study.plan()
    require(not (out/"audit/attempts").exists(),"Already executed")
    record=read(out/"lock.json")
    verify(ROOT,record["files"])
    require(record["precommit"]==digest(out/"precommit.sha256.json"),"Protocol mismatch")
    if not replay:
        write(out/"decisions-issued.json",dict(issued_ns=time.time_ns(),scene_count=len(plan["scenes"]),
              lock_sha256=digest(out/"lock.json")))
        write(out/"decisions.json",forecast(study,plan))
        write(out/"decisions.sha256.json",seal(out,decision_members(plan)))
        print("Sealed",study.choices(plan)[0],flush=True)
    else:
        sha, issued = study.choices(plan)
        require(issued==forecast(study,plan),"Changed winner or score")
        write(out/"independent-readback.json",dict(decision_hash=sha,exact=True,
              scenes=len(issued["scenes"]),seeds=plan["seeds"],verified_ns=time.time_ns()))
        print("Exact prediction replay passed",flush=True)


def validate_trace(out, job, cmd, event, decision_hash):
    tid = job["branches"][str(cmd)]
    folder = out/"audit/instrumentation"/tid
    record = read(folder/"trace.json")
    receipt = out/"audit/attempts"/tid/"receipt.json"
    require((record["trial_id"],record["scene_id"],record["command_mm"],record["decision_hash"],
             record["receipt"]) == (tid,job["scene_id"],cmd,decision_hash,digest(receipt)), "Trace lineage")
    require(set(record["files"])=={"reset-wrist.png","reset-workspace.png","sensors.npz"},"Missing stream")
    verify(folder,record["files"])
    frames = record["frames"]
    require(len(frames)==4 and frames[-1]["tick"]==event["withdrawn_tick"]+45, "Frame alignment")
    times=[record["start_ns"],read(receipt)["started_ns"],*[r["host_ns"] for r in frames],record["end_ns"]]
    require(times==sorted(times), "Time reversal")
    with np.load(folder/"sensors.npz",allow_pickle=False) as a, np.load(
            out/"trials"/tid/"encoders.npz",allow_pickle=False) as b:
        require(np.array_equal(a["q_reset"],b["q_start"]), "Measured reset differs")
        place = record["place"]
        require((place is not None)==event["arrived"], "Observation and controller disagree")
        if place is None:
            return dict(stage="transport_failure")
        ticks = np.arange(frames[2]["tick"],event["withdrawn_tick"]+1)
        require(np.array_equal(ticks,a["ticks"]) and len(ticks)==len(a["q_place"])
                and np.array_equal(b["q_arrival_hist"][-1],a["q_place"][0]), "PLACE trace boundary")
        result=verify_trace(place,a["q_place"],a["targets"])
        return dict(**result, correction_mm=place["grasp_mm"],nest_xy=place["nest_xy"],
                    rack_axis=place["rack_axis"],arrival_tick=int(ticks[0]),
                    decision_tick=int(ticks[result["descent_commands"]]))


def summarize(rows):
    branches = []
    starts = []
    for job in rows:
        for i,c in enumerate(COMMANDS):
            info=job["traces"][i]
            status=job["status"][i]
            if info.get("stage")=="transport_failure":
                stage="transport_failure"
            elif not info["released"]:
                stage="release_withheld"
            else:
                stage="seated" if status=="seated" else "release_without_seat"
            branches.append(dict(trial_id=job["branches"][str(c)],command_mm=c,stage=stage,
                            status=status,**{k:job[k] for k in ("scene_id","reset","lip","side","repeat")},
                            stop_type=info.get("stop_type")))
        starts.append(dict(scene_id=job["scene_id"],reset=job["reset"],lip=job["lip"],side=job["side"],
                          seated=[c for c,y in zip(COMMANDS,job["status"],strict=True) if y=="seated"],
                          release=[c for c,t in zip(COMMANDS,job["traces"],strict=True) if t.get("released")]))
    return dict(starts=starts,branches=branches,stage_counts=dict(Counter(x["stage"] for x in branches)))


def coverage_gate(summary):
    right={}
    for lip in ("near","far"):
        hits=[s["reset"] for s in summary["starts"] if s["side"]=="right" and s["lip"]==lip and s["seated"]]
        right[lip]=sorted(hits)
    return dict(right_opportunity_blocks=right,
                passed=all(len(hits)>=2 and 2 in hits for hits in right.values()))


def collect(study):
    out,plan=study.out,study.plan()
    sha,choices=study.choices(plan)
    check=read(out/"independent-readback.json")
    require(check["decision_hash"]==sha and check["exact"],"No independent predictions")
    jobs=verify_execution(out,plan,sha)
    expected={t for j in jobs for t in j["branches"].values()}
    require({p.name for p in (out/"audit/instrumentation").iterdir()}==expected,"Incomplete trace panel")
    panel=load_panel()
    rows=[]
    for j in jobs:
        issued=choices["scenes"][j["scene_id"]]
        folder=study.start(j)
        goal=j["carry_goal_pose"]
        times=[read(out/"audit/attempts"/j["branches"][str(c)]/"receipt.json")["started_ns"] for c in j["order"]]
        require(times==sorted(set(times)) and times[0]>check["verified_ns"],"Invalid attempt order")
        traces=[validate_trace(out,j,c,e,sha) for c,e in zip(COMMANDS,j["outcomes"],strict=True)]
        if all(o["arrived"] for o in j["outcomes"]):
            trials=[out/"trials"/j["branches"][str(c)] for c in COMMANDS]
            replacement=observed(panel,folder,goal,trials,issued)
        else:
            require(predict(panel,folder,goal)==issued,"Prediction mismatch")
            replacement={}
        rows.append(j | issued | dict(observed=replacement,traces=traces))
    result=diagnose(rows)
    summary=summarize(rows)
    summary["gate"]=coverage_gate(summary) if study.name=="coverage" else study.config.assess(out,rows)
    return {"rows":rows,"diagnosis":result,"summary":summary}


def evaluate(study,mode):
    out=study.out
    root=out/"results"
    if mode!="evaluate":
        verify(out,read(out/"evaluated.sha256.json"))
    results=collect(study)
    if mode=="evaluate":
        for k,record in results.items():
            write(root/(k+".json"),record)
        paths=[*root.glob("*.json"),out/"decisions.sha256.json",out/"independent-readback.json",
               *(out/"logs").glob("*"),*(out/"audit/attempts").glob("*/receipt.json"),
               *(out/"audit/instrumentation").glob("*/trace.json"),*(out/"interventions").glob("*.json")]
        write(out/"evaluated.sha256.json",seal(out,sorted(p.relative_to(out) for p in paths)))
    else:
        for name,value in results.items():
            require(value==read(root/(name+".json")),"Metric or record mismatch")
        evidence=digest(out/"evaluated.sha256.json")
        if mode=="close":
            write(out/"closed.json",dict(evaluation=evidence,stage=study.name,verified_ns=time.time_ns(),
                purpose="development",incumbent_unchanged=True,counts=results["diagnosis"]["counts"],
                gate=results["summary"]["gate"]))
        else:
            require(read(out/"closed.json")["evaluation"]==evidence,"Modified evidence")
    print(mode,results["diagnosis"]["counts"],results["summary"]["gate"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study")
    parser.add_argument("phase",choices=("lock","issue","replay","evaluate","close","audit"))
    args=parser.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    study=Study(args.study)
    if args.phase=="lock":
        lock(study)
    elif args.phase in ("issue","replay"):
        issue(study,args.phase=="replay")
    else:
        evaluate(study,args.phase)
