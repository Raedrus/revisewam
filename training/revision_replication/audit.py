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
    truth_tables={}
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
        stable={c for c,n in zip(COMMANDS,counts) if n==3}
        dead={c for c,n in zip(COMMANDS,counts) if n==0}
        miss=bool(stable and set(chosen)<=dead)
        corrected=miss and len(graded)==9 and len(set(graded))==1 and set(graded)<=stable
        truth_tables[key[:2]]=(matrix,chosen,graded)
        if miss:
            misses.append(j["reset"]+1)
        if corrected:
            fixed.append(j["reset"]+1)
    for i,cnt in enumerate(aggregate):
        require(all(summary["seeds"][i][k]==cnt[k] for k in (
            "hits","solvable_misses","sub_hits","sub_available","gains","losses")),"Totals")
    require(summary["menus"]=={str(k):v for k,v in hist.items()} and
        summary["robust_miss"]==misses and summary["corrected"]==fixed,"General counts")
    draws={4:[],16:[]}
    rev=[]
    for b in range(1,9):
        for g in (4,16):
            y,c,a=truth_tables[b,g]
            if c==[32]*3 and not y[:,2].any() and y[:,1].all() and a==[12]*9:
                draws[g].append(b)
        if all(np.array_equal(truth_tables[b,g][0],np.tile(win,(3,1)))
               for g,win in [(4,[0,0,1]),(16,[0,1,0])]):
            rev.append(b)
    require(draws[16]==summary["primary_draws"] and draws[4]==summary["comparison_draws"]
            and (len(draws[16])>=2)==summary["replicated"] and rev==summary["reversal_draws"]
            and (len(rev)>=2)==summary["repeated_reversal"],"Replication disagreement")
    for row in read_csv("totals.csv"):
        select=[v for (b,g),v in truth_tables.items() if row["gap"] in ("all",str(g))]
        base=np.concatenate([v[0] for v in select])
        require(base.sum(axis=0).tolist()==[int(row[k]) for k in ("minus12","plus12","plus32")]
               and int(base.any(axis=1).sum())==int(row["possible"]),"Fixed totals")
        s=int(row["seed"])
        require(sum(int(m[:,COMMANDS.index(c[s])].sum()) for m,c,_ in select)==int(row["hits"]),"Policy totals")
        if all(len(a)==9 for _,_,a in select):
            require(sum(int(m[i,COMMANDS.index(a[3*s+i])]) for m,_,a in select
                        for i in range(3))==int(row["sub_hits"]),"Substitution totals")
    best=int(np.concatenate([v[0] for v in truth_tables.values()]).sum(0).max())
    require(best==summary["best_fixed"] and summary["policy_beats_fixed"]==all(
        x["hits"]>best for x in aggregate) and summary["replay_beats_fixed"]==all(
        x["sub_available"]==48 and x["sub_hits"]>best for x in aggregate),"Advantage check")
    result=dict(terminal_checks=len(attempts),menu_checks=len(menus),robust_miss=misses,
                corrected=fixed,replication_draws=draws[16],comparison_draws=draws[4],
                paired_reversals=rev,best_fixed=best,exact=True)
    store(REPORT/"independent.json",result)
    print(result)


if __name__=="__main__":
    main()
