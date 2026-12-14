"""Offline development replay only. No execution or promotion path."""
from dataclasses import asdict
from collections import Counter
import numpy as np
from training.revision_v2.contracts import ROOT,OUT,REPORT,SPEC,check,digest,load,serial
from training.revision_v2.registry import scheduled
from training.revision_v2.replay import unpack
from .model import Reading,OPTIONS,ProgressModel

PLAN=ROOT/'plans/revision-v2-progress-shadow.json'
OUTPUT=ROOT/'reports/revision-v2-diagnosis-20261214/progress.json'


def sample(row):
    check(row["role"]=="demo_fit","No other role allowed")
    f=OUT/'slots'/row['slot']
    seal=load(f/'seal.json')
    for k in ('motion.npz','images.npz','outcome.json'):
        check(digest(f/k)==seal[k],"Input integrity")
    m=unpack(f/'motion.npz')
    img=unpack(f/'images.npz')['crops']
    o=load(f/'outcome.json')
    check(o["source"]=="teacher","Unexpected source")
    q=np.vstack([m["initial"][:-1],m["q"]])
    def snapshot(t):
        k=np.searchsorted(m["frames"],t,side="right")-1
        check(k>=0 and 0<=t-m["frames"][k]<3,"Causal image missing")
        return Reading(img[k].copy(),q[t:t+5].copy())
    # The logger provides target supervision and audit indexing only.
    times=[o['boundaries'][k] for k in ('start','lift','arrival','withdrawal')]
    check(all(i in m["frames"] for i in times),"Stale boundary")
    boundaries=[snapshot(t) for t in times]
    tr=[(r,OPTIONS[j],boundaries[min(j+1,3)]) for j,r in enumerate(boundaries)]
    mid=[snapshot(a+(b-a)//3) for a,b in zip(times,times[1:])]
    return tr,mid


def main():
    check(digest(PLAN)=="7cc1ad19bf5485764a2e2a2d338bcf1a61b041c32ca6b7787bbf1b2c362f9c4c","Changed plan")
    plan=load(PLAN)
    check(plan['parent_spec']==digest(SPEC),"Design mismatch")
    roles=[r for r in scheduled() if r['role']==plan['role']]
    evidence={r["slot"]:r["trial"] for r in load(REPORT/'ledgers/acquisition.json')['episodes']}
    banks={}
    groups=set()
    for split in ('train_draws','calibration_draws','check_draws'):
        lo,hi=plan[split]
        subset=[r for r in roles if lo<=r['draw']<=hi]
        this={r['group'] for r in subset}
        check(not this.intersection(groups) and len(subset)==7*(hi-lo+1),"Repeated lineage")
        groups.update(this)
        banks[split]=subset
    def collect(split):
        records=[]
        for r in banks[split]:
            check(digest(OUT/'slots'/r['slot']/'seal.json')==evidence[r["slot"]],"Lineage")
            records.append((r["slot"],*sample(r)))
        return records
    train=[v for _,tr,_ in collect("train_draws") for v in tr]
    cal=[(x,y) for _,tr,_ in collect("calibration_draws") for x,y,_ in tr]
    args=dict(k=plan['neighbors'],horizon=plan['horizon'],discount=plan['discount'])
    models={v:ProgressModel(train,cal,view=v,**args) for v in ("both","rgb","joint")}
    models["shuffle"]=ProgressModel(train,cal,shuffle_seed=plan["seed"],**args)
    held=collect("check_draws")
    challenges=[(slot,j,s) for slot,_,mid in held for j,s in enumerate(mid)]
    cases=[(slot,*t) for slot,tr,_ in held for t in tr]
    rng=np.random.default_rng(plan["seed"])
    rng.shuffle(cases)
    rng.shuffle(challenges)
    result=[]
    baseline=Counter(t[1] for t in train).most_common(1)[0][0]
    for slot,x,label,y in cases:
        answers={k:m.decide(x) for k,m in models.items()}
        pred=answers["both"]
        choices={k:v.option for k,v in answers.items()}
        choices.update(direct=models["both"].direct(x),constant=baseline)
        # Endpoint references are used only after prediction, conditioned on the logged action.
        from training.revision_v2.sensors import tip_pose
        err=[]
        for k in ("both","shuffle"):
            v=answers[k].expected_endpoint[OPTIONS.index(label)]
            err.append([float(1000*np.linalg.norm(tip_pose(y.q[-1])[0]-v[:3])),
                        float(1000*abs(y.q[-1,7:].sum()-v[3]))])
        result.append(dict(slot=slot,expected=label,choices=choices,prediction=asdict(pred),error_mm=err))
    mid=[dict(slot=slot,within=OPTIONS[j],decision=models['both'].decide(x).option)
         for slot,j,x in challenges]
    metrics={}
    for k in result[0]['choices']:
        metrics[k]=dict(matches=sum(t['choices'][k]==t['expected'] for t in result),
                matrix={o:dict(Counter(t['choices'][k] for t in result if t['expected']==o)) for o in OPTIONS})
    out=dict(plan=digest(PLAN),implementation=digest(PLAN.parents[1]/'training/revision_v2_progress/model.py'),
       sensor_only=True,roles={k:[r["slot"] for r in v] for k,v in banks.items()},
       metrics=metrics,queries=len(result),rows=result,mid=mid,mid_calls=dict(Counter(t['decision'] for t in mid)),
       multi_supported=sum(sum(t["prediction"]["supported"])>1 for t in result),
       changed_by_shuffle=sum(t["choices"]["both"]!=t["choices"]["shuffle"] for t in result))
    OUTPUT.write_bytes(serial(out))
    print(out["metrics"],out["mid_calls"],out["multi_supported"],out["changed_by_shuffle"])


if __name__=="__main__":
    main()

