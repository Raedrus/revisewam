"""Audit lineage and report all first choices including the hindsight control."""
from collections import Counter
import json
import torch
from training.revision_discovery.data import checked_save
from training.revision_study.decide import rank
from training.revision_stage2.predict import load_panel
from training.fixture_seat_evaluation.terminal import score_terminal, SeatGeometry
from .study import REPORT, Grip, require, digest, read, verify, COMMANDS, arrival, ROOT
from .forecast import issue
from .probe import table


@torch.no_grad()
def run():
    study = Grip()
    out = study.out
    plan = study.plan()
    sha,_ = study.choices(plan)
    close = read(out/"closed.json")
    verify(out,{"evaluated.sha256.json":close["evaluation"]})
    verify(out,read(out/"evaluated.sha256.json"))
    extra = read(out/"extra.json")
    replay = read(out/"extra-replay.json")
    lock = read(out/"lock.json")
    require(lock["files"][str((out/"extra.json").relative_to(ROOT))]==replay["digest"]==digest(out/"extra.json"),
            "Missing sealed extras")
    require(extra==issue(study,plan),"Prediction replay drift")
    jobs = sorted(read(out/"results/rows.json"),key=lambda j:(j["reset"],j["layout"]))
    choices,trials = [],[]
    first = read(out/"independent-readback.json")
    require(first["exact"] and first["decision_hash"]==sha and first["verified_ns"]<=replay["ns"],"Readback drift")
    for j in jobs:
        sid = j["scene_id"]
        base = dict(reset=j["reset"],layout=j["layout"],scene=sid)
        for k,c in enumerate(COMMANDS):
            tid = j["branches"][str(c)]
            receipt = read(out/"audit/attempts"/tid/"receipt.json")
            require(replay["ns"]<receipt["started_ns"] and receipt["decision_seal_sha256"]==sha,"Late choices")
            verify(out,receipt["files_sha256"])
            gt = read(out/"audit/trials"/tid/"ground-truth.json")
            v = gt["verdict"]
            require(score_terminal(v["root_link_state_w"],SeatGeometry(**gt["seat_geometry"]),
                  tip_z_m=v["tip_z_m"],finger_gap_m=v["finger_gap_m"])==v and
                  v["status"]==j["status"][k],"Grade changed")
            t = j["traces"][k]
            trials.append(base|dict(trial=tid,command=c,status=v["status"],arrived=j["outcomes"][k]["arrived"],
                released=t.get("released",False),stop=t.get("stop_type"),z_mm=t.get("decision_z_mm"),
                offset_mm=j["outcomes"][k].get("held_offset"),steps=t.get("total_commands",0),
                error=t.get("max_command_abs_error",0),**arrival(out,tid)))
        for s in ("0","1","2"):
            arms = j["seeds"][s]|extra[sid][s]
            if j["observed"]:
                arms["observed"] = j["observed"][s]
            transport = arms["incumbent"]["transport"]
            for mode,a in arms.items():
                require(a["transport"]==transport,"Different transport model")
                calc = rank(COMMANDS,torch.tensor(transport),torch.tensor(a["logits"]))
                require(all(a[k]==v for k,v in calc.items()),"Decision drift")
                cmd = calc["choices"]["weighted"]
                choices.append(base|dict(seed=s,mode=mode,choice=cmd,raw=calc["choices"]["seat"],
                    hit=int(j["status"][COMMANDS.index(cmd)]=="seated"),available=int("seated" in j["status"]),
                    margin=calc["weighted"][0]-calc["weighted"][1],logit_gap=a["logits"][0]-a["logits"][1],
                    minus12=calc["weighted"][0],plus12=calc["weighted"][1],plus32=calc["weighted"][2]))
    require(len(trials)==len(set(r["trial"] for r in trials))==36,"Missing trial")
    table("executions.csv",trials)
    table("choices.csv",choices)
    totals = {mode:{group:[sum(r["hit"] for r in choices if r["mode"]==mode and r["seed"]==s
              and (group=="all" or r["layout"]==group)) for s in "012"] for group in ("all","near","far","IO","OI")}
              for mode in sorted({r["mode"] for r in choices})}
    result = dict(decision=sha,extra=replay["digest"],closure=digest(out/"closed.json"),counts=close["counts"],
                  gate=close["gate"],hits=totals,place_steps=sum(x["steps"] for x in trials),
                  max_error=max(x["error"] for x in trials))
    checked_save(REPORT/"results.json",(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n").encode())
    print(result)


if __name__=="__main__":
    run()
