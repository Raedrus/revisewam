"""Do frozen lift-image estimates predict errors among similar starts? No motor changes."""
from statistics import mean
import json
import sys
import time
import cv2
import numpy as np
from training.revision_v2.contracts import ROOT, check, digest, load
from training.revision_v2.replay import camera, unpack
from .carry_rgb_replay import sample
from .contracts import OUT, REPORT, HERE, once
from .carry_fit import LEDGER, LOCK, FIT, TEST
from .journal import bind, verify_authority

NAME="carry-specificity"
AUTH=REPORT/(NAME+"-authority.json")
PLAN=ROOT/"plans/revision-v21-carry-specificity.json"
RESULT=REPORT/(NAME+".json")
PROOF=REPORT/"carry-reproduction.json"


def register():
    check(not (REPORT/"carry-predictions.json").exists() and not RESULT.exists(),"Late diagnostic")
    bind(NAME,[PLAN,LEDGER,LOCK,FIT,PROOF,HERE/"carry_specificity.py",HERE/"carry_rgb_replay.py",
               HERE/"stereo.py",ROOT/"training/revision_v2/replay.py"],
         dict(created_ns=time.time_ns(),training=False,confirmation=False))


def observation(slot):
    # Access only the two RGBs and the pre-PLACE encoder packet. The outcome
    # journal, actor's target, setup, posterior scores and reviews are unused.
    folder=OUT/"slots"/slot
    start=load(folder/"started.json")
    seal=load(folder/"seal.json")
    files=["started.json","motion.npz","lift-wrist.png","arrival-wrist.png"]
    check(start["authority"]==digest(LOCK) and start["slot"]==slot and start["role"]==TEST,
          "Wrong trial")
    for k in files:
        if k in seal:
            check(digest(folder/k)==seal[k],"Changed packet")
    if any(k not in seal for k in files[2:]):
        return None
    motion=unpack(folder/"motion.npz")
    index=np.flatnonzero(motion["stage"]==1)
    check(len(index)>0,"Missing CARRY")
    t=int(index[-1])+1
    check(t>=4 and t in motion["frames"] and int(index[0]) in motion["frames"],"Unaligned exposure")
    h=np.ascontiguousarray(motion["q"][t-4:t+1],dtype="<f4")
    packet=b"".join(camera(folder/k).tobytes() for k in files[2:])+h.tobytes()
    decoded=sample(packet)
    if decoded is None:
        return None
    x,y=decoded
    return dict(wire=digest(packet),x=[1.,*x],target_mm=y)


def compare(rows):
    arms=("zero","mean","own","opposite","other")
    results=[]
    for r in rows:
        if r["observation"] is None:
            continue
        other=[v for v in rows if v["layout"]==r["layout"] and v["group"]!=r["group"]
               and v["mode"]==r["mode"] and v["observation"] is not None]
        opposite=[v for v in rows if v["layout"]==r["layout"] and v["group"]==r["group"]
                  and v["mode"]!=r["mode"] and v["observation"] is not None]
        if len(opposite)!=1 or not other:
            continue
        y=r["observation"]["target_mm"]
        output=r["observation"]
        errors=dict(zero=abs(y),mean=abs(y-output["mean"]),own=abs(y-output["pred"]),
                    opposite=abs(y-opposite[0]["observation"]["pred"]),
                    other=mean(abs(y-v["observation"]["pred"]) for v in other))
        results.append(dict(slot=r["slot"],group=r["group"],mode=r["mode"],layout=r["layout"],
                            donors=len(other),errors=errors))
    def subset(values):
        if not values:
            return dict(n=0)
        e={a:mean(r["errors"][a] for r in values) for a in arms}
        groups=sorted({r["group"] for r in values})
        reduction={g:mean(r["errors"]["other"]-r["errors"]["own"] for r in values if r["group"]==g)
                   for g in groups}
        return dict(n=len(values),mae_mm=e,within_reduction_mm=reduction,
                    own_better_parents=sum(x>0 for x in reduction.values()))
    return dict(rows=results,all=subset(results),**{
        s:subset([r for r in results if r["mode"]==s]) for s in ("free","flat2")})


def read():
    cv2.setNumThreads(1)
    ctx=verify_authority(NAME,digest(AUTH))
    verify_authority(TEST,digest(LOCK))
    predictions=REPORT/"carry-predictions.json"
    check(predictions.exists() and ctx["created_ns"]<predictions.stat().st_mtime_ns,"Order")
    f=load(FIT)
    check(digest(FIT)==load(PROOF)["fit"],"Changed fit")
    items=[r for r in load(LEDGER)["rows"] if r["role"]==TEST and r["variant"]=="parent"]
    check(len(items)==len({r["slot"] for r in items})==len({(r["group"],r["layout"],r["mode"])
                                                             for r in items})==24,"Missing controls")
    rows=[]
    for r in items:
        sensor=observation(r["slot"])
        if sensor is not None:
            # Compute each forecast before attaching analysis labels.
            sensor.update(pred=float(np.dot(f["delta_mm"]["conditioned"],sensor["x"])),
                          mean=float(np.dot(f["delta_mm"]["constant"],sensor["x"])))
        rows.append({k:r[k] for k in ("slot","mode","group","layout")}|dict(observation=sensor))
    result=compare(rows)
    once(RESULT,dict(authority=digest(AUTH),closed_ns=time.time_ns(),observations=rows,**result))
    print(json.dumps(result["all"]))


if __name__=="__main__":
    {"register":register,"read":read}[sys.argv[1]]()
