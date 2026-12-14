"""Read-only scoring on locked decisions. Never imported into a model process."""
from collections import Counter
import sys
import numpy as np
from training.revision_v2.contracts import check,digest,load
from training.revision_v2.evaluate import envelope
from training.revision_v2.sensors import tip_pose,finger_gap_m
from training.fixture_seat_evaluation.terminal import score_terminal
from .contracts import OUT,REPORT,HERE,once
from .audit import grade,summary


def staged():
    d=OUT/"review"
    cal=REPORT/"review-calibration.json"
    outcome=load(cal)
    source=REPORT/"review-challenge.json" if outcome["threshold"] is not None else cal
    rec=load(source)
    if source!=cal:
        check("passed" in rec and rec["predictions"]==digest(REPORT/"review-predictions.json"),
              "Secure challenge first")
    # Do not reveal unused challenge cases after a calibration failure.
    active=("judge_fit","judge_cal") if source==cal else ("judge_fit","judge_cal","judge_challenge")
    batches={}
    for role in active:
        ref=load(d/role/"consensus.json")
        check(ref["primary"]==digest(d/role/"primary.json"),"Changed blind reference")
        calls={}
        if role=="judge_challenge":
            calls={r["id"]:r["called"] for r in rec["rows"]}
        rows=[]
        for r in ref["rows"]:
            token=r["id"]
            path=d/"audit_only"/(token+".json")
            a=load(path)
            check(a["seal"]==r["seal"]==digest(d/"pairs"/token/"seal.json"),"Detached score")
            q=np.array(a["q"],np.float32)
            result=score_terminal(a["state"],envelope(a["boxes"]),
                  tip_z_m=float(tip_pose(q)[0][2]),finger_gap_m=finger_gap_m(q))
            # No gripper action occurred in a staged review.
            object_ok=bool(all(v for k,v in result["checks"].items() if k!="gripper_clear"))
            rows.append(dict(id=token,source=digest(path),object_only=object_ok,
                          primary=r["first"],secondary=r["second"],consensus=r["consensus"],
                          called=calls.get(token),failed=[k for k,v in result["checks"].items()
                                                       if not v and k!="gripper_clear"]))
        comparisons={}
        for key in ("primary","secondary","consensus","called"):
            known=[r for r in rows if r[key] in ("s","m")]
            comparisons[key]=dict(known=len(known),false_positive=sum(r[key]=="s" and not r["object_only"] for r in known),
                    false_negative=sum(r[key]=="m" and r["object_only"] for r in known))
        batches[role]=dict(n=len(rows),object_only=sum(r["object_only"] for r in rows),
            comparisons=comparisons,rows=rows)
        print(role,batches[role]["object_only"],comparisons)
    once(REPORT/"review-external.json",dict(closed=digest(source),batches=batches,source=digest(HERE/"external.py"),
          interpretation="Post-seal disagreement audit of staged object only. No attempted placement or actor credit."))


def policy(role):
    check(role in ("actor_qualify","controls","live_review_qualify"),"No confirmation access")
    path=REPORT/(role+".json")
    decision=load(path)
    check("passed" in decision and decision["authority"]==digest(REPORT/(role+"-authority.json")),"Open decision")
    if role=="live_review_qualify":
        check(decision["source"]==digest(REPORT/"live-review-locked.json"),"Changed forecasts")
        decision=load(REPORT/"live-review-locked.json")
    data=[]
    for r in decision["rows"]:
        data.append(dict(slot=r["slot"],layout=r["layout"],goal=r["goal"],group=r["group"],
                         arm=r["arm"],Y=r["Y"],**grade(r["slot"],r["seal"])))
    check(len({r["slot"] for r in data})==len(data)==load(REPORT/(role+"-authority.json"))["context"]["n"],
          "Missing physical attempt")
    totals={k:summary([r for r in data if r["arm"]==k]) for k in sorted({r["arm"] for r in data})}
    once(REPORT/(role+"-external.json"),dict(decision=digest(path),source=digest(HERE/"external.py"),totals=totals,rows=data))
    print(totals)


if __name__=="__main__":
    if sys.argv[1]=="review":
        staged()
    else:
        policy(sys.argv[1])
