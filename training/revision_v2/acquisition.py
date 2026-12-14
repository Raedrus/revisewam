"""Old-task selection and one-time qualification. Only the RGB judge grades these receipts."""
from argparse import ArgumentParser
import numpy as np
from .contracts import ROOT,HERE,REPORT,OUT,check,digest,publish,load,verify,DEST
from .registry import MANIFEST,PLAN,scheduled
from .replay import audit,camera
from .qualify import study
from .sensors import tip_pose,Q_MIN,Q_MAX
from .handoff import centre
from .actuator import ARM_LIMIT

SUPPLEMENT=ROOT/"plans/revision-v2-policy-controls.json"
ALLOCATION=OUT/"manifests/validation.json"


def pin(names):
    check(len(names)==len(set(names))==2,"Two unique candidates required")
    check(not any((OUT/"slots"/r["slot"]).exists() for r in scheduled()
              if r["role"] in ("actor_valid","actor_qualify")),"Late assignment")
    variants=[]
    for name in names:
        f=OUT/"actors"/name
        verify(f,load(f/"bundle.json"))
        check(load(f/"fit.json")["registry"]==digest(MANIFEST),"Training lineage")
        variants.append(dict(name=name,bundle=digest(f/"bundle.json")))
    publish(ALLOCATION,dict(variants=variants,registry=digest(MANIFEST),controls=digest(SUPPLEMENT),
                            judge=digest(REPORT/"judge.json"),selection=digest(HERE/"acquisition.py")))


def candidates():
    d=load(ALLOCATION)
    check(d["controls"]==digest(SUPPLEMENT) and d["registry"]==digest(MANIFEST)
          and d["judge"]==digest(REPORT/"judge.json") and d["selection"]==digest(HERE/"acquisition.py"),
          "Validation configuration changed")
    return d["variants"]


def ordering(s):
    nfail=sum(n for name,n in s["by_status"].items() if name.startswith(("abort_","timeout_","sensor_fault")))
    ok=(s["attempts"]==28 and s["draws"]==4 and s["lift"]>=22 and s["arrived"]>=.75*s["lift"]
        and s["placed"]>=20 and nfail<=5 and s["visual_wins"]>=6 and sum(x>=.5 for x in s["contacts"])>=3)
    return [ok,s["visual_wins"],s["placed"],s["arrived"]]


def select():
    choices=candidates()
    scores=[]
    hashes=[]
    for i,r in enumerate(choices):
        study("actor_valid",4*i,4*i+4,True)
        p=REPORT/f"actor_valid-{4*i}-{4*i+4}.json"
        v=load(p)
        check(v["actor"]==r["bundle"],"Unregistered validation bundle")
        scores.append(ordering(v["metrics"]))
        hashes.append(digest(p))
    best=max(range(len(scores)),key=lambda i:scores[i])
    sel=choices[best] if scores[best][0] else dict(name=None,bundle=None)
    result=dict(assignment=digest(ALLOCATION),scores=scores,validation=hashes,**sel)
    path=OUT/"actor_selection.json"
    if not path.exists():
        publish(path,result)
    check(load(path)==result,"Changed selection")
    if not (REPORT/"actor-selection.json").exists():
        publish(REPORT/"actor-selection.json",result)
    print(result)
    return sel


def details(row):
    f=OUT/"slots"/row["slot"]
    m,_,o=audit(row)
    b=o["boundaries"]
    raw=np.fromfile(f/"policy.bin",dtype=[("sha","u1",32),("ns","<u8"),("v","<f4",152)])
    keep=m["stage"]<3
    s=m["stage"][keep]
    u=m["targets"][keep]
    q=m["q"][:-1][keep]
    a=raw["v"][:len(u),:8]
    arm=np.clip(q[:,:7]+np.clip(a[:,:7],-ARM_LIMIT,ARM_LIMIT),Q_MIN,Q_MAX)
    jaw=np.clip(a[:,7],0,.04)
    check(np.array_equal(arm.astype(np.float32),u[:,:7]) and
          np.array_equal(np.stack([jaw,jaw],1),u[:,7:]),"Different policy action sent")
    arm_clips=(abs(a[:,:7])>ARM_LIMIT).any(1)|((arm==Q_MIN)|(arm==Q_MAX)).any(1)
    jaw_clips=(a[:,7]<0)|(a[:,7]>.04)
    obj=dict(slot=row["slot"],max_ns=int(raw["ns"].max()),early=int((u[s==1,7]>=.0225).any()),
           arm_limits=int(arm_clips.sum()),jaw_limits=int(jaw_clips.sum()),ticks=len(s),
           unsafe=int(((u[:,:7]<Q_MIN-1e-6)|(u[:,:7]>Q_MAX+1e-6)).any(1).sum()),
           stages=np.bincount(s,minlength=3).tolist())
    if "arrival" in b:
        qa=m["q"][b["arrival"]]
        xy=centre(camera(f/"arrival-wrist.png"),qa)
        obj["hover_z_mm"]=float(tip_pose(qa)[0][2]*1000)
        obj["centre_mm"]=None if xy is None else float(1000*np.linalg.norm(xy-np.array(DEST[:2])))
    if "withdrawal" in b:
        obj["withdrawal_mm"]=float(tip_pose(m["q"][b["withdrawal"]])[0][2]*1000)
    return obj


def assess():
    cs=candidates()
    sel=load(OUT/"actor_selection.json")
    check(sel["name"] and sel["assignment"]==digest(ALLOCATION) and
          any(r["bundle"]==sel["bundle"] for r in cs),"Unselected")
    qa=load(REPORT/"actor_qualify-0-6.json")
    check(qa["actor"]==sel["bundle"] and qa["registry"]==digest(MANIFEST) and
          qa["judge"]==digest(REPORT/"judge.json"),"Invalid qualification")
    rows=qa["rows"]
    audits=[details(r) for r in scheduled() if r["role"]=="actor_qualify"]
    check([r["slot"] for r in rows]==[a["slot"] for a in audits],"Order")
    cfg=load(SUPPLEMENT)["individual"]
    summary=qa["metrics"]
    n=summary["arrived"]
    opened=sum(r["opening"] is True and r["seat_given_opening"] is not None for r in rows)
    withdrew=sum(r["status"]=="withdrawn" and a["withdrawal_mm"]>=90 for r,a in zip(rows,audits))
    gates=dict(registered_screen=summary["screen"],
        arrivals=n>=cfg["min_handoffs"],
        withdrawal=withdrew>=n*cfg["min_withdrawal_rate_given_arrival"],
        release=summary["released"]>=cfg["min_opening_events"],
        precision=opened>0 and summary["visual_wins"]>=opened*cfg["min_release_precision_known"],
        carry=sum(a["early"] for a in audits)<=cfg["max_early_opening_during_transport"],
        limits=sum(a["unsafe"] for a in audits)<=cfg["max_unsafe_accepted_commands"],
        latency=max(a["max_ns"] for a in audits)<=cfg["max_inference_ns"])
    receipt=dict(attempts=len(rows),selection=digest(OUT/"actor_selection.json"),
        qualification=digest(REPORT/"actor_qualify-0-6.json"),checks=gates,passed=all(gates.values()),
        audits=audits,pending="paired skill controls and independent grade")
    path=REPORT/"actor-screen.json"
    if not path.exists():
        publish(path,receipt)
    check(load(path)==receipt,"Screen changed")
    print(gates)
    return receipt["passed"]


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("task",choices=("pin","select","assess"))
    ap.add_argument("names",nargs="*")
    args=ap.parse_args()
    if args.task=="pin":
        pin(args.names)
    elif args.task=="select":
        select()
    else:
        assess()
