"""Independent readback of terminal records, choices, draw counts and paired evidence."""
from collections import Counter
import numpy as np
from .protocol import OUT,ROOT,REPORT,COMMANDS,checked,read,verify,require
from .sensors import store
from .results import read_csv


def pick(d):
    scores=d["weighted"]
    return COMMANDS[scores.index(max(scores))]


def main():
    spec=checked()
    verify(ROOT,read(OUT/"evaluated.json"))
    verify(ROOT,read(OUT/"measurements.json"))
    verify(OUT,read(OUT/"decisions.sha256.json"))
    summary=read(REPORT/"summary.json")
    ranks=read(OUT/"decisions.json")["scenes"]
    swaps=read(OUT/"substitutions.json")
    attempts={r["trial"]:r for r in read_csv("attempts.csv")}
    menus={(r["scene"],int(r["rep"]),r["seed"]):r for r in read_csv("menus.csv")}
    require(len(attempts)==144 and len(menus)==144,"Bad population")
    misses=[]
    fixed=[]
    draws=set()
    grades={}
    picks={}
    aggregate=[Counter() for _ in range(3)]
    hist=Counter()
    for j in spec["scenes"]:
        sid=j["scene_id"]
        matrix=np.zeros((3,3),int)
        for x in j["jobs"]:
            tid=x["trial"]
            truth=read(OUT/"audit/trials"/tid/"ground-truth.json")["verdict"]
            hit=all(truth["checks"].values())
            require(hit==truth["success"]==bool(int(attempts[tid]["seated"])),"Verdict discrepancy")
            matrix[x["rep"],COMMANDS.index(x["command"])]=hit
        hist.update(map(int,matrix.sum(axis=1)))
        counts=matrix.sum(axis=0)
        graded=[]
        chosen=[]
        for s in range(3):
            k=str(s)
            c=pick(ranks[sid]["details"][k])
            chosen.append(c)
            a=COMMANDS.index(c)
            observed=[]
            for i,group in enumerate(swaps[sid]):
                r=menus[sid,i,k]
                require(int(r["hit"])==matrix[i,a] and int(r["choice"])==c,"Choice selection")
                aggregate[s]["hits"]+=int(matrix[i,a])
                aggregate[s]["solvable_misses"]+=int(matrix[i].any() and not matrix[i,a])
                if group is None:
                    require(not r["observed_choice"],"Imputed hand")
                    continue
                new=pick(group[k])
                alt=matrix[i,COMMANDS.index(new)]
                observed.append(new)
                require(int(r["observed_choice"])==new and int(r["observed_hit"])==alt,"Observed rank")
                aggregate[s]["sub_hits"]+=int(alt)
                aggregate[s]["sub_available"]+=1
                aggregate[s]["gains"]+=int(alt>matrix[i,a])
                aggregate[s]["losses"]+=int(alt<matrix[i,a])
            graded.extend(observed)
        key=j["block"]+1,j["stop_gap_mm"],j["support"]
        picks[key]=chosen
        stable={c for c,n in zip(COMMANDS,counts) if n==3}
        dead={c for c,n in zip(COMMANDS,counts) if n==0}
        miss=bool(stable and set(chosen)<=dead)
        corrected=miss and len(graded)==9 and len(set(graded))==1 and set(graded)<=stable
        grades[key]=(corrected,set(chosen)<=stable)
        if miss:
            misses.append(j["reset"]+1)
        if corrected:
            fixed.append(j["reset"]+1)
            draws.add(key[0])
    for i,cnt in enumerate(aggregate):
        require(all(summary["seeds"][i][k]==cnt[k] for k in (
            "hits","solvable_misses","sub_hits","sub_available","gains","losses")),"Totals")
    require(summary["menus"]=={str(k):v for k,v in hist.items()} and
        summary["robust_miss"]==misses and summary["corrected"]==fixed and
        summary["corrected_draws"]==sorted(draws) and summary["forecast_lead"]==(len(draws)>=2),"Decision")
    for g in (4,16):
        for s,other in (("raised","flat2"),("flat2","raised")):
            ids=[b for b in range(1,5) if grades[b,g,s][0] and grades[b,g,other][1]
                 and picks[b,g,s]==picks[b,g,other]]
            require(ids==summary["specific_draws"][f"{g}_{s}"],"Support contrast")
    result=dict(terminal_checks=len(attempts),menu_checks=len(menus),robust_miss=misses,
                corrected=fixed,draws=sorted(draws),exact=True)
    store(REPORT/"independent.json",result)
    print(result)


if __name__=="__main__":
    main()
