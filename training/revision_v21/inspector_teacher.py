"""Collection side only. A1 has one closed set of admissible training examples."""
from collections import Counter
import time
import numpy as np
from training.fixture_seat_evaluation.terminal import score_terminal
from training.revision_v2.contracts import check,digest,load,verify,ROOT
from training.revision_v2.evaluate import envelope
from training.revision_v2.registry import scheduled
from training.revision_v2.sensors import tip_pose,finger_gap_m
from .contracts import HERE,OLD,OUT,REPORT,once
from .journal import consumed,verify_authority
from .events import reduce_events

PLAN=ROOT/"plans/revision-v21-inspector.json"
PRE=REPORT/"inspector-plan-authority.json"
STORE=OUT/"inspector"
DATA=STORE/"initial-targets.json"
AUDIT=REPORT/"inspector-eligibility.json"
FRAMES=tuple(f"{t}-{v}.png" for t in ("start","settled") for v in ("comparison","workspace"))


def disjoint(a,b):
    for k in ("slot","jitter","group"):
        def values(rows):
            return {tuple(r[k]) if k=="jitter" else r[k] for r in rows if r.get(k) is not None}
        check(values(a).isdisjoint(values(b)),"Reviewer split collision on "+k)


def fit_only(rows):
    selected=[r for r in rows if r["role"]=="judge_fit"]
    check(len(selected)==len({r["slot"] for r in selected})==len({r["group"] for r in selected})==48,
          "Expected exactly the dedicated 48 independent fits")
    disjoint(selected,[r for r in rows if r["role"]!="judge_fit"])
    return selected


def object_measure(a):
    q=np.asarray(a["q"],np.float32)
    v=score_terminal(a["state"],envelope(a["boxes"]),tip_z_m=float(tip_pose(q)[0][2]),
                     finger_gap_m=finger_gap_m(q))
    c=v["checks"]
    h=float(v["max_bottom_clearance_mm"])
    return dict(seat=all(b for k,b in c.items() if k!="gripper_clear"),physical=bool(v["success"]),
                clear=bool(c["gripper_clear"]),mm=[float(v[k]) for k in ("min_bottom_clearance_mm",
                   "max_bottom_clearance_mm","bottom_height_spread_mm")],
                slight=bool(1.5<h<=4.5 and c["footprint_fits"] and c["keyed_end_correct"] and c["stationary"]))


def inventory():
    prior=scheduled()
    for p in sorted((OLD/"cohorts").glob("*/schedule.json")):
        check(digest(p)==p.with_suffix(".sha256").read_text().strip(),"Legacy registry drift")
        prior+=load(p)["rows"]
    legacy={}
    for k,n in sorted(Counter(r["role"] for r in prior).items()):
        row=dict(assigned=n,reason="protected or assessment")
        if k in ("judge_fit","demo_fit","actor_rollin_fit","A_fit","B_old_fit"):
            fs=[OLD/"slots"/r["slot"] for r in prior if r["role"]==k]
            row.update(four_frames=sum(all((f/x).is_file() for x in FRAMES) for f in fs),
                       settled_pairs=sum(all((f/x).is_file() for x in FRAMES[2:]) for f in fs),
                       reason="older non-dedicated or incomplete reference packet")
        legacy[k]=row
    nonfit=[]
    cur=[]
    for key in ("review-assignments","place-schedule","motion-assignments","qualification-assignments",
                "handoff-assignments"):
        cur+=load(REPORT/(key+".json"))["rows"]
    fit=fit_only(cur)
    disjoint(fit,prior)
    roll=Counter()
    for r in cur:
        if r["role"]!="actor_rollin_fit":
            continue
        f=OUT/"slots"/r["slot"]
        roll["assigned"]+=1
        if not (f/"seal.json").is_file():
            roll["charged_incomplete"]+=1
            continue
        receipt=load(f/"seal.json")
        verify(f,{k:receipt[k] for k in ("outcome.json","motion.npz","started.json")})
        check(load(f/"started.json")["role"]==r["role"],"Roll-in mismatch")
        info=load(f/"outcome.json")
        if info["status"]!="withdrawn":
            roll["no_withdrawal"]+=1
            continue
        check(all(k in receipt for k in FRAMES),"Missing training views")
        roll["four_frames"]+=1
        with np.load(f/"motion.npz",allow_pickle=False) as m:
            ev=reduce_events(m,info)
        if ev.O.value is True and ev.W.value is True:
            roll["O_and_W"]+=1
        # These are inventoried, never exported as A1 training data.
    return fit,dict(legacy=legacy,v21_assigned=dict(Counter(r["role"] for r in cur)),rollin=dict(roll),
         excluded="All non-judge_fit roles. No evaluation images or grades enumerated. Original scheduled cohorts only.")


def export():
    check(not (OUT/"contrast_blind/anonymous.json").exists(),"A1 enrollment closed")
    verify_authority("inspector-plan",digest(PRE))
    auth=digest(REPORT/"review-acquisition-authority.json")
    verify_authority("review-acquisition",auth)
    rows,info=inventory()
    fitdir=OUT/"review"
    tokens={r["id"]:r["seal"] for r in load(fitdir/"anonymous/judge_fit.json")["entries"]}
    check(set(tokens)=={r["slot"] for r in rows},"Fit list drift")
    out=[]
    counts=Counter()
    evidence=[]
    for r in rows:
        i=r["slot"]
        f=fitdir/"pairs"/i
        check(consumed(f,r,auth) and digest(f/"seal.json")==tokens[i],"Wrong split")
        path=fitdir/"audit_only"/(i+".json")
        a=load(path)
        check(a["seal"]==tokens[i],"Detached grade")
        g=object_measure(a)
        opaque=r["mode"]=="occluded"
        visible=r["mode"]!="empty" and not opaque
        label="u" if opaque else ("s" if g["seat"] else "m")
        counts[label]+=1
        counts["clearance_targets"]+=int(visible)
        counts["slight"]+=int(visible and g["slight"])
        counts["small_high"]+=int(visible and 1.5<g["mm"][1]<=4.5)
        out.append(dict(id=i,seal=tokens[i],target=label,mm=g["mm"] if visible else None))
        evidence.append(dict(id=i,seal=tokens[i],audit=digest(path)))
    once(DATA,dict(plan=digest(PRE),rows=out))
    once(AUDIT,dict(**info,teachers=dict(counts),eligible=evidence,targets=digest(DATA),
                     reader=digest(HERE/"inspector_teacher.py"),registered=digest(PRE)))
    print(info["rollin"],counts,[(k,v.get("four_frames")) for k,v in info["legacy"].items() if "four_frames" in v])


if __name__=="__main__":
    export()
