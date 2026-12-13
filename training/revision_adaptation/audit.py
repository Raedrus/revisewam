"""Reconstruct gates from sealed scores and terminal checks without the results reducer."""
import csv,math
from collections import defaultdict
import numpy as np
from .protocol import (ROOT,OUT,REPORT,REGIMES,ARMS,COMMANDS,FIXED,checked,read,verify,require)
from .sensors import store


def index(path,keys):
    with (REPORT/path).open() as f:
        result={}
        for row in csv.DictReader(f):
            key=tuple(row[k] for k in keys)
            require(key not in result,"Duplicate row")
            result[key]=row
        return result


def independent_gate(seats,losses,switches,mse,mae):
    total={k:int(v.sum()) for k,v in seats.items()}
    p=seats["primary"]
    vs=lambda a:p-seats[a]
    more=lambda a:total["primary"]>total[a]
    return dict(utility=bool(vs("v3").sum()>=8 and (vs("v3").sum(1)>0).sum()>=5 and all(more(k) for k in FIXED)),
        retention=bool(losses==0 and min(vs("v3").sum(0)[[2,5]])>=0),
        both_switches=bool(min(vs("v3").sum(0)[[3,4]])>0 and min(map(len,switches.values()))>=2),
        mechanism=all(x["primary"][r]<x["v3"][r] for x in (mse,mae) for r in (3,4)),
        new_practice=more("archive_only") and sum(mse["primary"].values())<sum(mse["archive_only"].values()),
        learned_over_reuse=all(more(k) for k in ("archive_knn","matched_knn","reuse_forecast","bias"))
            and int((vs("matched_knn").sum(1)>0).sum())>=5)


def main():
    spec=checked()
    for file in ("evaluated","measurements"):
        verify(ROOT,read(OUT/(file+".json")))
    verify(OUT,read(OUT/"decisions.sha256.json"))
    attempts=index("attempts.csv",["trial"])
    menus=index("menus.csv",["scene","seed","rep","arm"])
    totals=index("totals.csv",["seed","regime","arm"])
    draws=index("draws.csv",["seed","draw"])
    result=read(REPORT/"summary.json")
    require((len(attempts),len(menus),len(totals),len(draws))==(432,5616,273,24),"Incomplete report")
    ranks=read(OUT/"decisions.json")["scenes"]
    subs=read(OUT/"substitutions.json")
    truth={}
    strict={}
    for j in spec["scenes"]:
        sid=j["scene_id"]
        mask=np.full((3,3),-1)
        for job in j["jobs"]:
            t=job["trial"]
            verdict=read(OUT/"audit/trials"/t/"ground-truth.json")["verdict"]
            hit=all(verdict["checks"].values())
            require(hit==verdict["success"]==bool(int(attempts[t,]["seated"])),"Terminal disagreement")
            mask[job["rep"],COMMANDS.index(job["command"])]=int(hit)
        require(mask.min()>=0,"Unknown grade")
        truth[sid]=mask
        if mask.sum()==3 and mask.sum(0).max()==3:
            strict[j["block"]+1,j["regime"]]=int(mask.sum(0).argmax())
    flips=[i for i in range(1,9) if (i,"IO_16") in strict and (i,"OI_16") in strict
           and strict[i,"IO_16"]!=strict[i,"OI_16"]]
    require(flips==result["strict"],"Strict reversal count")
    checks=[]
    count=0
    for s,summary in enumerate(result["seeds"]):
        tag=str(s)
        seats={k:np.zeros((8,6),int) for k in (*ARMS,"observed")}
        switches={"IO_16":[],"OI_16":[]}
        losses=0
        observed=0
        mse,mae=defaultdict(dict),defaultdict(dict)
        errors=defaultdict(list)
        gaps=defaultdict(list)
        for j in spec["scenes"]:
            sid=j["scene_id"]
            regime=j["regime"]
            r=REGIMES.index(regime)
            d=j["block"]
            matrix=truth[sid]
            pred=ranks[sid]["arms"][tag]
            before=int(np.argmax(pred["v3"]["weighted"]))
            after=int(np.argmax(pred["primary"]["weighted"]))
            if r in (0,1):
                losses+=int((matrix[:,before]>matrix[:,after]).sum())
            if (r,before,after) in ((3,2,1),(4,1,0)) and matrix[:,after].sum()>matrix[:,before].sum():
                switches[regime].append(d+1)
            for rep,hand in enumerate(subs[sid]):
                observed+=int(hand is not None)
                for name in seats:
                    row=menus[sid,tag,str(rep),name]
                    if name=="observed" and not hand:
                        require(row["hit"]==row["choice"]=="","Missing hand imputed")
                        continue
                    p=hand[tag] if name=="observed" else pred[name]
                    if name in FIXED:
                        pos=COMMANDS.index(FIXED[name])
                    else:
                        scores=np.asarray(p["weighted"])
                        require(p["transport"]==pred["v3"]["transport"],"Transport change")
                        estimate=[w/(1+math.exp(-v)) for w,v in zip(p["transport"],p["logits"])]
                        require(np.allclose(estimate,scores,atol=2e-7,rtol=1e-7),"Repeated sigmoid or new weight")
                        pos=int(np.argmax(scores))
                        count+=3
                    hit=matrix[rep,pos]
                    require(int(row["choice"])==COMMANDS[pos]==p["choices"]["weighted"] and
                            int(row["hit"])==hit and int(row["regret"])==max(matrix[rep])-hit and
                            int(row["net"])==hit-matrix[rep,before],"Paired result mismatch")
                    seats[name][d,r]+=hit
                    if r in (3,4) and name not in FIXED and hand:
                        delta=np.subtract(p["code"],hand[tag]["code"])
                        errors[name,r].extend((delta.ravel()**2).tolist())
                        a=1 if r==3 else 0
                        shift=np.subtract(scores,hand[tag]["weighted"])
                        gaps[name,r].append(abs(shift[a]-shift[a+1]))
        for k,arr in seats.items():
            require(summary["hits"][k]==arr.sum()==int(totals[tag,"all",k]["hits"]),"Panel mismatch")
            for r,regime in enumerate(REGIMES):
                t=totals[tag,regime,k]
                require(arr[:,r].sum()==int(t["hits"]),"Regime mismatch")
                if r in (3,4) and k not in FIXED:
                    for source,storage,field in ((errors,mse,"mse"),(gaps,mae,"margin_mae")):
                        vals=source[k,r]
                        x=math.fsum(vals)/len(vals) if vals else math.nan
                        require((not vals and not t[field]) or abs(x-float(t[field]))<1e-12,"Error metric")
                        storage[k][r]=x
            if k in ARMS:
                require(arr.sum(1).tolist()==[int(draws[tag,str(i)][k]) for i in range(1,9)],"Draw totals")
        require(summary["observed_n"]==observed and losses==summary["free_losses"]
                and switches==summary["benefits"],"Benefit/retention mismatch")
        for name,key in (("v3","net"),("matched_knn","vs_matched")):
            require((seats["primary"]-seats[name]).sum(1).tolist()==summary[key],"Contrast mismatch")
        passed=independent_gate(seats,losses,switches,mse,mae)
        require(passed==summary["gates"],"Per-seed gate disagreement")
        checks.append(passed)
    gates={k:all(d[k] for d in checks) for k in checks[0]}
    require(gates==result["gates"] and result["useful"]==all(gates[k] for k in
        ("utility","retention","both_switches")),"Overall disagreement")
    receipt=dict(terminal_checks=len(attempts),menus=len(menus),seed_regime_totals=len(totals),
                 draw_rows=len(draws),weighted_checks=count,gates=gates,exact=True)
    store(REPORT/"independent.json",receipt)
    print(receipt)


if __name__=="__main__":
    main()
