"""Score precommitted responses on measured encoder motion. No terminal evaluator."""
from collections import defaultdict,Counter
import numpy as np
from training.revision_v2.contracts import check,load,digest,SKILLS
from training.revision_v2.sensors import tip_pose
from training.revision_v2.replay import unpack
from .contracts import REPORT,HERE,once
from .journal import consumed,verify_authority
from .access import contrast
from .executor import LOG
from .impulse_model import PRIOR,LEGACY,SEEDS
from .impulse_collect import STORE,PLAN,ROLE,LEDGER


def vector(q):
    q=np.asarray(q,dtype=np.float64)
    return np.r_[q[:7],tip_pose(q.astype(np.float32))[0],q[7:].sum()]


def read(row,key,ctx):
    path=STORE/"slots"/row["slot"]
    check(consumed(path,row,key),"Missing motion charge")
    o=load(path/"outcome.json")
    check(o["actor"]==ctx["bundle"] and o["arm"]==ctx["candidate"] and
          not o.get("assistance",0) and o["source"]=="actor","Wrong motion source")
    m=unpack(path/"motion.npz")
    u,s=m["targets"],m["stage"]
    issued=np.fromfile(path/"issued.bin",dtype=[("j","i1"),("row","<f4",9)])
    check(np.array_equal(u,issued["row"]) and np.array_equal(s,issued["j"]),"Incorrect command history")
    motor=np.fromfile(path/"motor.bin",dtype=LOG)
    ok=o["status"]=="one_step"
    before=len(u)-int(ok)
    check(np.array_equal(motor["target"][:before],u[:before]) and not motor["override"].any(),
          "Pre-pulse motion changed")
    out=dict(slot=row["slot"],seal=digest(path/"seal.json"),status=o["status"],ticks=len(u),
             matched=load(path/"match.json")["eligible"])
    if not ok:
        return out
    p=load(path/"forecast.json")
    d=load(path/"dose.json")
    t=p["tick"]
    check(t==len(u)-1 and s[t]==row["stage"] and int((s==s[t]).sum())==row["point"]+1 and
          p["packet"]==motor[t]["sha"].tobytes().hex() and np.array_equal(motor[t]["raw"][:8],p["raw"])
          and len(motor)==len(u),"Wrong intervention packet")
    check(p["epoch"]<d["epoch"] and d["forecast"]==digest(path/"forecast.json") and
          not (p["veto"] or d["veto"]) and d["dose"]==row["dose"] and
          np.array_equal(u[t],p["targets"][d["dose"]]) and np.array_equal(motor[t]["target"],p["targets"][1]),
          "Intervention does not follow forecast")
    check(np.array_equal(m["q"][t],p["state"][64:73]) and np.array_equal(u[t-1],p["state"][73:82]),
          "Inconsistent encoder history")
    return dict(out,forecast=d["forecast"],pre=m["q"][t].tolist(),post=m["q"][t+1].tolist(),
                action=u[t].tolist(),predicted=p["predicted"],targets=p["targets"])


def difference(observed,pred,joint):
    d=1000*(observed-pred)
    return dict(joint_mrad=float(abs(d[joint])),arm_mrad=float(np.mean(abs(d[:7]))),
       tip_mm=float(np.linalg.norm(d[7:10])),gap_mm=float(abs(d[10])),
       direction=None if abs(observed[joint])<=1e-6 else bool(observed[joint]*pred[joint]>0),
       predicted_mrad=float(1000*pred[joint]))


def compare(base,other,index,requested,cfg,bounds):
    if any(r["status"]!="one_step" for r in (base,other)):
        return dict(status="not_reached",contexts=[base["status"],other["status"]])
    j=cfg["joint"]
    q0,q1=map(lambda r:vector(r["pre"]),(base,other))
    y0,y1=map(lambda r:vector(r["post"]),(base,other))
    diff=np.abs(q0-q1)
    same=bool(all(r["matched"] for r in (base,other)) and diff[:7].max()<=cfg["max_entry_joint_difference_rad"]
        and np.linalg.norm(diff[7:10])*1000<=cfg["max_entry_tip_difference_mm"] and
        diff[10]*1000<=cfg["max_entry_gap_difference_mm"])
    a,b=[r["action"][j]-r["pre"][j] for r in (base,other)]
    support=all(bounds[0]<=z<=bounds[1] for z in (a,b))
    achieved=b-a
    own=other["action"][j]-other["targets"][1][j]
    valid=(own*requested>0 and achieved*requested>0 and min(abs(own),abs(achieved))>=1e-5)
    status="unmatched" if not same else "out_of_support" if not support else "unrealized" if not valid else "ok"
    response=(y1-q1)-(y0-q0)
    methods={}
    for k,base_preds in base["predicted"].items():
        b0=vector(base_preds[1])
        b1=vector(other["predicted"][k][index])
        fixed=vector(base_preds[index])-b0
        methods[k]=dict(motion=difference(response,(b1-q1)-(b0-q0),j),
             next_state=difference(y1-y0,b1-b0,j),same_input=difference(response,fixed,j))
    return dict(status=status,measured_mrad=float(1000*response[j]),
        actual_dose_mrad=float(1000*achieved),own_dose_mrad=float(1000*own),
        pre_joint_mrad=float(diff[j]*1000),pre_tip_mm=float(np.linalg.norm(diff[7:10])*1000),
        pre_gap_mm=float(diff[10]*1000),methods=methods)


def aggregate(rows,minimum):
    usable=[r for r in rows if r["status"]=="ok"]
    owners=[r["group"] for r in usable]
    n=len(set(owners))
    result=dict(n=len(rows),status=dict(Counter(r["status"] for r in rows)),eligible=len(usable),
           groups=n,both_signs=sum(z==2 for z in Counter(owners).values()),enough=n>=minimum)
    if not usable:
        return result
    result["doses"]={}
    for d in (-.0075,.0075):
        sub=[r for r in usable if r["requested"]==d]
        result["doses"][str(d)]=dict(n=len(sub),**{key:float(np.mean([r[key] for r in sub])) if sub else None
                                     for key in ("measured_mrad","actual_dose_mrad","own_dose_mrad")})
    for metric in ("motion","next_state","same_input"):
        summaries={}
        for model in usable[0]["methods"]:
            values=[r["methods"][model][metric] for r in usable]
            out={}
            for field in ("joint_mrad","arm_mrad","tip_mm","gap_mm","direction"):
                valid=[(v[field],g) for v,g in zip(values,owners,strict=True) if v[field] is not None]
                if valid:
                    x=defaultdict(list)
                    for y,g in valid:
                        x[g].append(float(y))
                    out[field]=float(np.mean([np.mean(z) for z in x.values()]))
                else:
                    out[field]=None
            out["direction_n"]=sum(v["direction"] is not None for v in values)
            summaries[model]=out
        result[metric]=summaries
    gains={}
    for m in ("action",*["action"+str(s) for s in SEEDS]):
        against=["blind"+m[6:],"hold","velocity","target"]
        gains[m]={}
        for name in against:
            d=[r["methods"][name]["motion"]["joint_mrad"]-
               r["methods"][m]["motion"]["joint_mrad"] for r in usable]
            gains[m][name]=contrast(d,owners)
    result["paired_error_reduction"]=gains
    return result


def close(key):
    ctx=verify_authority(ROLE,key)
    config=load(PLAN)
    cfg=load(LEGACY)["intervention"]
    check(config["joint"]==cfg["joint"] and config["deltas"]==cfg["perturb_rad"],"Dose specification")
    bounds=load(PRIOR)["bounds"]
    rows=load(LEDGER)["rows"]
    check(len(rows)==config["attempts"]==len({r["slot"] for r in rows}),"Missing probes")
    groups=defaultdict(dict)
    for r in rows:
        groups[r["stage"],r["group"]][r["dose"]]=read(r,key,ctx)
    pairs=[]
    charges=[]
    for (j,g),items in sorted(groups.items()):
        check(set(items)=={0,1,2},"Missing signed branch")
        for dose,y in items.items():
            charges.append(dict(stage=j,group=g,dose=dose,**{k:v for k,v in y.items() if k not in ("targets","predicted")}))
        for i in (0,2):
            d=config["deltas"][i]
            pairs.append(dict(stage=j,group=g,requested=d,**compare(items[1],items[i],i,d,cfg,bounds[j])))
    summary={k:aggregate([r for r in pairs if r["stage"]==j],config["minimum_groups"]) for j,k in enumerate(SKILLS)}
    once(REPORT/"motion-probe.json",dict(authority=key,code=digest(HERE/"impulse_analysis.py"),
        scope="Motion only. Historical dynamics under selected actor prefixes. No A/B training or planning claim.",
        summary=summary,pairs=pairs,charges=charges))
    for k,r in summary.items():
        print(k,r["status"],r["groups"],r.get("motion",{}).get("action"))


if __name__=="__main__":
    close(digest(REPORT/(ROLE+"-authority.json")))
