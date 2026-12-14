"""Policy execution on logged observations. No claim about real task completion."""
import argparse
import time
import numpy as np
from .contracts import OUT,DEST,ControlV2,PickupV2,check,digest
from .control_data import grasp_goal,align
from .executor import Broker
from .features import wrist_points
from .registry import scheduled
from .replay import audit,unpack,camera
from .actuator import dispatch,event


def shadow(broker,row,actual=False):
    folder=OUT/"slots"/row["slot"]
    m,cmd,result=audit(row,False)
    if actual:
        check(result["source"]=="actor" and result["actor"]==broker.identity,"Wrong bundle")
        raw=np.fromfile(folder/"policy.bin",dtype=[("sha","u1",32),("elapsed","<u8"),("vals","<f4",152)])
    views=unpack(folder/"images.npz")["crops"]
    report=[]
    for s,boundary in enumerate(("start","lift","arrival")):
        if s not in m["stage"]:
            break
        pixel=wrist_points(camera(folder/(boundary+"-wrist.png")))
        lo,hi,ids,age,hist,prev=align(m,s)
        goal=grasp_goal(cmd["local"],PickupV2(*cmd["goal"])) if not s else np.array(DEST,np.float32)
        diffs=[]
        decisions=[]
        for i in range(hi-lo):
            tick=lo+i
            v=views[ids[i]]
            k,l=((0,1),(1,2),(3,2))[s]
            packet=ControlV2(hist[i],prev[i],v[l],v[k],int(tick),int(tick-age[i]),s,goal)
            chunk,logits,state,key=broker.predict(packet,pixel)
            target=dispatch(hist[i,-1],chunk[0])
            diff=abs(target-m["targets"][tick])
            decisions.append(event(logits[0]))
            diffs.append(diff)
            if actual:
                check(key==raw[tick]["sha"].tobytes().hex(),"Mismatched input")
                check(np.array_equal(np.r_[chunk.ravel(),logits.ravel(),state],raw[tick]["vals"]),"Non-reproducible actor")
                check(diff.max()==0.,"Target mismatch")
        errors=np.mean(diffs,axis=0)
        report.append([len(diffs),next((i+1 for i,x in enumerate(decisions) if x==1),None),
                       round(float(errors[:7].mean()*1000),3),round(float(errors[7]*1000),3)])
    return report


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--role",default="demo_fit")
    ap.add_argument("--draw",type=int,default=4)
    ap.add_argument("--limit",type=int,default=1)
    args=ap.parse_args()
    broker=Broker(OUT/"actors"/args.model)
    rows=[r for r in scheduled() if r["role"]==args.role and r["draw"]>=args.draw]
    for r in rows[:args.limit]:
        t=time.time()
        print(r["goal"],shadow(broker,r,actual=args.role!="demo_fit"),round(time.time()-t,1),flush=True)
    broker.close()
