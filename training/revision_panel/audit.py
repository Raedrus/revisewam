"""Independent terminal readback, without importing the registered classifiers."""
from collections import Counter
import numpy as np
from .protocol import ROOT,OUT,REPORT,REGIMES,COMMANDS,checked,verify,read,require
from .results import rows
from .sensors import store


def main():
    spec=checked()
    verify(ROOT,read(OUT/"evaluated.json"))
    verify(ROOT,read(OUT/"measurements.json"))
    verify(OUT,read(OUT/"decisions.sha256.json"))
    summary=read(REPORT/"summary.json")
    forecasts=read(OUT/"decisions.json")["scenes"]
    subs=read(OUT/"substitutions.json")
    attempts={r["trial"]:r for r in rows("attempts.csv")}
    conditions={r["scene"]:r for r in rows("conditions.csv")}
    menus={(r["scene"],int(r["rep"]),int(r["seed"])):r for r in rows("menus.csv")}
    require(len(attempts)==len(menus)==324 and len(conditions)==36,"Readback coverage")
    records={}
    strict={}
    picks={}
    rescues=set()
    correct=[]
    def top(info):
        return int(np.argmax(info["weighted"]))
    for j in spec["scenes"]:
        sid=j["scene_id"]
        key=(j["block"]+1,j["regime"])
        result=np.zeros((3,3),int)
        for job in j["jobs"]:
            tid=job["trial"]
            verdict=read(OUT/"audit/trials"/tid/"ground-truth.json")["verdict"]
            hit=all(verdict["checks"].values())
            require(hit==bool(int(attempts[tid]["seated"]))==verdict["success"],"Terminal disagreement")
            result[job["rep"],COMMANDS.index(job["command"])]=hit
        before=[top(forecasts[sid]["details"][str(s)]) for s in range(3)]
        after=[[top(r[str(s)]) if r else None for r in subs[sid]] for s in range(3)]
        counts=result.sum(0).tolist()
        q=conditions[sid]
        require(counts==[int(q[k]) for k in ("minus12","plus12","plus32")],"Count mismatch")
        strict[key]=COMMANDS[counts.index(3)] if sum(counts)==3 and 3 in counts else None
        picks[key]=COMMANDS[before[0]] if len(set(before))==1 else None
        for s in range(3):
            for i in range(3):
                x=menus[sid,i,s]
                a=after[s][i]
                require(int(x["choice"])==COMMANDS[before[s]] and int(x["hit"])==result[i,before[s]],"Pick")
                if a is None:
                    require(x["after"]==x["sub_hit"]=="","Imputed replay")
                else:
                    require(int(x["after"])==COMMANDS[a] and int(x["sub_hit"])==result[i,a],"Replay")
        observed=set(v for seq in after for v in seq)
        if len(observed)==1 and None not in observed and counts[next(iter(observed))]==3 and all(counts[a]==0 for a in before):
            correct.append(j["reset"]+1)
            if before==[2]*3 and observed=={1}:
                rescues.add(key)
        records[key]=(result,before,after)
    require(correct==summary["solved_misses"],"Corrected membership")
    totals=rows("totals.csv")
    for row in totals:
        name=row["regime"]
        s=int(row["seed"])
        group=[d for (i,k),d in records.items() if name==k or name=="all" or (name=="without_IO_4" and k!="IO_4")]
        data=np.concatenate([r[0] for r in group])
        ref=np.concatenate([m[:,a[s]] for m,a,b in group])
        require(data.sum(0).tolist()==[int(row[k]) for k in ("minus12","plus12","plus32")] and
                int(row["best_fixed"])==data.sum(0).max() and int(row["chosen"])==ref.sum() and
                int(row["possible"])==data.any(axis=1).sum(),"Policy totals")
        paired=[(m[i,a[s]],m[i,v]) for m,a,b in group for i,v in enumerate(b[s]) if v is not None]
        require(len(paired)==int(row["sub_available"]) and sum(x<y for x,y in paired)==int(row["gains"])
                and sum(x>y for x,y in paired)==int(row["losses"]),"Pair accounting")
        if len(paired)==len(ref):
            require(int(row["sub_hits"])==sum(y for x,y in paired),"Replay total")
    draws=range(1,7)
    free=[i for i in draws if all(strict[i,k]==picks[i,k]==c for k,c in (("IO_free",12),("OI_free",-12)))]
    close=[i for i in draws if picks[i,"IO_close"]==32 and records[i,"IO_close"][0][:,2].all()]
    exclusive=[i for i in close if strict[i,"IO_close"]==32]
    oi=[strict[i,"OI_16"] for i in draws if strict[i,"OI_16"] is not None]
    flips={i:(strict[i,"IO_16"],strict[i,"OI_16"]) for i in draws
           if None not in (strict[i,"IO_16"],strict[i,"OI_16"]) and strict[i,"IO_16"]!=strict[i,"OI_16"]}
    repeated=lambda xs:max(Counter(xs).values(),default=0)>=2
    ids=dict(free_pair=free,close_retained=close,close_exclusive=exclusive,
             io16=[i for i in draws if (i,"IO_16") in rescues],io4=[i for i in draws if (i,"IO_4") in rescues],
             guide_flip=list(flips))
    status=dict(free_pair=len(free)>=4,close_retained=len(close)>=2,close_exclusive=len(exclusive)>=2,
                io16=len(ids["io16"])>=2,oi16=repeated(oi),guide_flip=repeated(flips.values()))
    core=all(status[k] for k in ("free_pair","close_retained","io16"))
    require(summary["gates"]==dict(draws=ids,passed=status,core=core),"Gate disagreement")
    report=dict(terminal_checks=len(attempts),menu_checks=len(menus),totals=len(totals),
                corrected=correct,exact=True,core=core)
    store(REPORT/"independent.json",report)
    print(report)


if __name__=="__main__":
    main()
