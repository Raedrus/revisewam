"""Independent handoff qualification. Use handoff fit only. No seat reviewer inputs."""
from contextlib import contextmanager
from unittest.mock import patch
import sys
import cv2
import numpy as np
import torch
from training.revision_v2.contracts import check,load,digest,verify
from training.revision_v2.features import dino
from training.revision_v2.handoff import arrival
from training.revision_v2.replay import camera,unpack
from . import foreground,handoff,handoff_fit as parent
from .contracts import REPORT,HERE,OUT,once
from .handoff_repair import ROLES,PLAN,LEDGER,STORE,FIT,AUTH,disturbance
from .visibility import observed_hold
from .journal import verify_authority,bind,consumed

BUNDLE=STORE/"bundle"
CAL=REPORT/"foreground-calibration.json"
PRED=REPORT/"foreground-locked.json"
RESULT=REPORT/"foreground-challenge.json"
OLD="previous"
NEW=("wrist","multi","checked")
LOCK="foreground-learning"


@contextmanager
def learner():
    # Reuse the exact isolated trainer in a single-purpose process, preserving
    # the old files, fit split, initialization, architecture and optimizer.
    with patch.object(handoff,"windows",foreground.windows),patch.multiple(parent,FIT=FIT,BUNDLE=BUNDLE):
        yield


def fit():
    check(not FIT.exists() and not LEDGER.exists(),"Fit once before allocation")
    refs=parent.refs("handoff_fit")
    check(len(refs)==48 and len({x["id"] for x in refs})==48,"Only the original handoff fit")
    files=[PLAN,parent.PLAN,parent.FIT,parent.AUTHORITY,parent.STORE/"handoff_fit/reference.json",
           *(HERE/(k+".py") for k in ("foreground_study","foreground","handoff","handoff_fit","handoff_repair",
                                      "visibility","stereo","hold_reference"))]
    bind(LOCK,files,dict(role="handoff_fit",n=48,optimizer="unchanged",feedback=False))
    with learner():
        parent.fit()
    check(load(FIT)["reference"]==digest(parent.STORE/"handoff_fit/reference.json"),"Training boundary")


def items(role):
    check(role in ROLES,"Unknown phase")
    verify_authority(LOCK,digest(REPORT/(LOCK+"-authority.json")))
    src=load(STORE/(role+".json"))
    verify_authority(AUTH,src["authority"])
    rows=[r for r in load(LEDGER)["rows"] if r["role"]==role]
    expected=set()
    for r in rows:
        f=STORE/"slots"/r["slot"]
        check(consumed(f,r,src["authority"]),"Missing attempt")
        status=load(f/"outcome.json")
        check(status["source"]=="actor" and status["assistance"]==0,"Wrong motor authority")
        if status["status"]!="handoff_only":
            continue
        m=unpack(f/"motion.npz")
        check(set(m["stage"])=={0,1} and status["boundaries"]["arrival"]==len(m["targets"]),"Unexpected skill")
        expected.add((r["slot"],"arrival",digest(f/"seal.json")))
        if r["sign"]:
            cfg=load(PLAN)
            alt=unpack(f/"shift.npz")
            check(len(alt["u"])==cfg["ramp"]+cfg["hold"]==len(alt["q"])-1 and
                  np.array_equal(alt["q"][0],m["q"][-1]),"Unpaired displacement")
            for i,u in enumerate(alt["u"],1):
                check(np.array_equal(u,disturbance(alt["q"][i-1],m["targets"][-1],i,r["sign"],cfg)),
                      "Wrong displacement")
            expected.add((r["slot"],"shift",digest(f/"seal.json")))
    check(len(expected)==len(src["items"]) and expected=={(x["id"],x["sample"],x["seal"]) for x in src["items"]},
          "Lost samples")
    return src["items"]


def images(t,ref=False):
    f=STORE/"slots"/t["id"]
    check(t["sample"] in ("shift","arrival") and t["seal"]==digest(f/"seal.json"),"Bad sample")
    stage=t["sample"]
    names=[stage+"-"+k+".png" for k in (("wrist","workspace","comparison") if ref else ("wrist","workspace"))]
    motion="motion.npz" if stage=="arrival" else "shift.npz"
    seal=load(f/"seal.json")
    verify(f,{k:seal[k] for k in names+[motion]})
    q=unpack(f/motion)["q"][-5:]
    ret=camera(f/names[0]),camera(f/names[1]),q
    return (*ret,camera(f/names[2])) if ref else ret


def annotate(role,votes=None):
    check(role in ROLES and (role==ROLES[0] or (PRED.is_file() and load(PRED)["calibration"]==digest(CAL))),
          "Predictions first")
    tokens=items(role)
    # Reuse the identical blind view and independent optical solver.
    with patch.multiple(parent,STORE=STORE,packets=images,cohort=lambda role:[dict(x,reached=True) for x in tokens],
                        ROLES=("unused",*ROLES),FIT=FIT,CAL=CAL,PRED=PRED):
        if votes is None:
            parent.panels(role)
        else:
            parent.label(role,votes)


def refs(role):
    d=STORE/role
    r=load(d/"reference.json")
    check(r["votes"]==digest(d/"votes.json") and load(d/"votes.json")["panels"]==digest(d/"panels.json"),
          "Detached optical reads")
    for t,s in zip(items(role),r["rows"],strict=True):
        check(all(t[k]==s[k] for k in t),"Wrong blind read")
    return r["rows"]


def tensorize(obs,net,fault="normal"):
    batches=[]
    for start in range(0,len(obs),12):
        pack=[]
        for w,s,q in obs[start:start+12]:
            if fault!="normal":
                w,s=w.copy(),s.copy()
                if fault=="blackout":
                    w[:]=0
                    s[:]=0
                elif fault=="occlude":
                    w[270:720]=0
                    s[:]=0
                elif fault=="truncate":
                    w[430:]=0
                else:
                    raise ValueError("Invalid fault")
            pack.append((w,s,q))
        batches.append(handoff.tensors(net,pack))
    return tuple(torch.cat(k,0) for k in zip(*batches))


def calibrate():
    check(not CAL.exists() and not PRED.exists(),"No recalibration")
    rows=refs(ROLES[0])
    use=[i for i,r in enumerate(rows) if r["pose"]]
    check(len(use)>=load(parent.PLAN)["qualification"]["min_cal_references"],"Insufficient references")
    net=dino()
    result={}
    with learner():
        x=tensorize([images(t) for t in rows],net)
        for arm in ("wrist","multi"):
            pred=parent.predict(arm,x)
            ratios=[parent.error(pred[i],rows[i])/np.linalg.norm(pred[i]["sd_mm"]) for i in use]
            result[arm]=dict(factor=float(np.quantile(ratios,.9,method="higher")),
                  threshold=max(.5,float(np.quantile([pred[i]["visible"] for i in use],.05))))
    once(CAL,dict(arms=result,n=len(rows),references=len(use),fit=digest(FIT),
                  source=digest(STORE/ROLES[0]/"reference.json")))
    print(result)


def lock():
    check(load(CAL)["fit"]==digest(FIT) and not PRED.exists() and not (STORE/ROLES[1]/"votes.json").exists(),
          "Invalid prior")
    tokens=items(ROLES[1])
    net=dino()
    rows=[]
    for start in range(0,len(tokens),16):
        current=tokens[start:start+16]
        obs=[images(t) for t in current]
        block=[dict(**t,incumbent=arrival(w,q[-1]),verified=observed_hold(w,s,q) is not None)
               for t,(w,s,q) in zip(current,obs,strict=True)]
        for mode in ("normal","blackout","truncate","occlude"):
            for old in (True,False):
                if old:
                    x=tensorize(obs,net,mode)
                    preds={OLD:parent.predict("multi",x)}
                else:
                    with learner():
                        x=tensorize(obs,net,mode)
                        preds={k:parent.predict(k,x) for k in NEW[:2]}
                    preds["checked"]=preds["multi"]
                for arm,p in preds.items():
                    cal=load(parent.CAL if old else CAL)["arms"]["wrist" if arm=="wrist" else "multi"]
                    for r,v,z,(_,_,q) in zip(block,x[2].cpu().numpy(),p,obs,strict=True):
                        call=handoff.decision(q[-1],z,v,cal,arm=="wrist")
                        if arm=="checked" and call is True:
                            # No fault flag may influence a decision. The masked
                            # sensor must already veto an incomplete packet.
                            check(mode=="normal","Unexpected accepted corruption")
                            if not r["verified"]:
                                call=None
                        if mode=="normal":
                            r[arm]=dict(**z,accepted=call)
                        else:
                            r[arm][mode]=call
        rows.extend(block)
    once(PRED,dict(calibration=digest(CAL),source=digest(STORE/(ROLES[1]+".json")),rows=rows))
    print("Locked",len(rows))


def report():
    check(load(PRED)["calibration"]==digest(CAL),"Changed calibration")
    rows=[]
    schedule={r["slot"]:r for r in load(LEDGER)["rows"] if r["role"]==ROLES[1]}
    for a,b in zip(refs(ROLES[1]),load(PRED)["rows"],strict=True):
        check(all(a[k]==b[k] for k in ("id","seal","sample")),"Wrong record")
        r=schedule[b["id"]]
        rows.append(dict(**b,group=r["group"],mode=r["mode"],valid=a["valid"],pose=a["pose"],
                         reason=a["reason"],held=a["held"]))
    cfg=load(parent.PLAN)["qualification"]
    summary={}
    for mode in ("free","flat2"):
        summary[mode]={}
        for split in ("arrival","shift","both"):
            cohort=[r for r in rows if r["mode"]==mode and split in ("both",r["sample"])]
            arms={}
            for k in ("incumbent",OLD,*NEW):
                metrics=parent.metrics(cohort,k,cfg)
                accepted=lambda r:(r[k] if k=="incumbent" else r[k]["accepted"])
                metrics["explicit_invalid_rejection"]=sum(r["valid"] is False and accepted(r) is False for r in cohort)
                metrics["unknown_invalid"]=sum(r["valid"] is False and accepted(r) is None for r in cohort)
                arms[k]=metrics
            summary[mode][split]=arms
            print(mode,split,arms["checked"])
    once(RESULT,dict(assignment=digest(LEDGER),predictions=digest(PRED),source=digest(STORE/ROLES[1]/"reference.json"),
         starts=len(schedule),natural_arrivals=sum(r["sample"]=="arrival" for r in rows),summary=summary,rows=rows,
         nominal_passed=all(x["arrival"]["checked"]["passed"] for x in summary.values()),
         warning="Shift is an instrument stress test only. No policy, planning or deployment credit."))


if __name__=="__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if sys.argv[1]=="panels":
        annotate(sys.argv[2])
    elif sys.argv[1]=="votes":
        annotate(sys.argv[2],sys.argv[3])
    else:
        {"fit":fit,"calibrate":calibrate,"lock":lock,"report":report}[sys.argv[1]]()
