"""Read-only domain check on closed learned-actor traces. Never dispatch or reselect."""
from collections import Counter
from dataclasses import asdict
import numpy as np
from .model import ProgressModel,Reading
from .shadow import PLAN,OUTPUT,sample
from training.revision_v2.contracts import REPORT,OUT,load,serial,digest,check
from training.revision_v2.registry import scheduled
from training.revision_v2.replay import unpack


def main():
    m=load(OUTPUT)
    check(m["plan"]==digest(PLAN) and m["implementation"]==digest(PLAN.parents[1]/
        "training/revision_v2_progress/model.py"),"Changed plan or policy")
    p=load(PLAN)
    demos={r["slot"]:r for r in scheduled() if r["role"]=="demo_fit"}
    def bank(split):
        return [t for slot in m["roles"][split] for t in sample(demos[slot])[0]]
    train=bank("train_draws")
    cal=[(x,label) for x,label,_ in bank("calibration_draws")]
    model=ProgressModel(train,cal,k=p['neighbors'],horizon=p['horizon'],discount=p["discount"])
    answer={}
    for phase in ("k0_choice","judge_transfer"):
        episodes=load(REPORT/("ledgers/"+phase+".json"))["episodes"]
        queries=[]
        for item in episodes:
            f=OUT/"slots"/item["slot"]
            check(digest(f/"seal.json")==item['trial'] and item['slot'] not in demos,"Not disjoint")
            seal=load(f/'seal.json')
            for name in ("motion.npz","images.npz","outcome.json"):
                check(digest(f/name)==seal[name],"Unsealed packet")
            info=load(f/"outcome.json")
            check(info["source"]=="actor","Actor only")
            motion=unpack(f/"motion.npz")
            rgb=unpack(f/"images.npz")["crops"]
            q=np.vstack([motion["initial"][:-1],motion["q"]])
            for name,label in zip(("start","lift","arrival","withdrawal"),("grasp","carry","place","stop")):
                if name not in info["boundaries"]:
                    continue
                t=info["boundaries"][name]
                k=np.flatnonzero(motion['frames']==t)
                check(len(k)==1,"Wrong exposure")
                # No logged decision, release, outcome, stage or elapsed time enters either query.
                x=Reading(rgb[k[0]].copy(),q[t:t+5].copy())
                pred=model.decide(x)
                direct=model.direct(x)
                if name=="arrival" and info.get("arrived") is not True:
                    label="blocked_arrival"
                if name=="lift" and info["status"]=="lift_failed":
                    label="blocked_lift"
                queries.append(dict(slot=item["slot"],reference=label,decision=asdict(pred),direct=direct))
        metrics={k:dict(model=dict(Counter(x['decision']['option'] for x in queries if x["reference"]==k)),
                        direct=dict(Counter(x['direct'] for x in queries if x["reference"]==k)))
                 for k in sorted({x["reference"] for x in queries})}
        print(phase,metrics,flush=True)
        answer[phase]=dict(metrics=metrics,queries=queries)
    OUTPUT.with_name("progress-transfer.json").write_bytes(serial(answer))


if __name__=="__main__":
    main()

