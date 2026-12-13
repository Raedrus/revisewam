"""Full denominators, reset-level wins, per-command repeatability and paired attribution."""
import csv
from collections import Counter
from .protocol import OUT,REPORT,ROOT,COMMANDS,checked,verify,read,require
from .sensors import store,table


def classify(hit,choice,after):
    require(set(hit)==set(COMMANDS) and all(v in range(4) for v in hit.values()),"Invalid menu counts")
    require(len(after)==3 and choice in hit and all(v in (*COMMANDS,None) for v in after),"Invalid choices")
    stable=[c for c in COMMANDS if hit[c]==3]
    missed=hit[choice]==0 and bool(stable)
    corrected=missed and len(set(after))==1 and after[0] in stable
    return dict(missed=missed,corrected=corrected,repair=after[0] if corrected else None)


def robust(hit,choices,swaps):
    seeds=[classify(hit,c,obs) for c,obs in zip(choices,swaps,strict=True)]
    require(len(seeds)==3,"Seed coverage")
    return (all(s["missed"] for s in seeds),
            all(s["corrected"] for s in seeds) and len({s["repair"] for s in seeds})==1)


def specific(a,b):
    return a["corrected"] and a["choices"]==b["choices"] and all(b["hits"][c]==3 for c in b["choices"])


def read_csv(name):
    with (REPORT/name).open() as f:
        return list(csv.DictReader(f))


def main():
    spec=checked()
    verify(ROOT,read(OUT/"evaluated.json"))
    verify(ROOT,read(OUT/"measurements.json"))
    verify(OUT,read(OUT/"decisions.sha256.json"))
    attempts=read_csv("attempts.csv")
    require(len(attempts)==144 and len({r["trial"] for r in attempts})==144,"Incomplete trials")
    choices=read(OUT/"decisions.json")["scenes"]
    substitutions=read(OUT/"substitutions.json")
    conditions=[]
    events=[]
    cases=[]
    panel={}
    for j in spec["scenes"]:
        sid=j["scene_id"]
        meta=dict(condition=j["reset"]+1,block=j["block"]+1,gap=j["stop_gap_mm"],support=j["support"],scene=sid)
        records=[r for r in attempts if r["scene"]==sid]
        y={(int(r["rep"]),int(r["command"])):int(r["seated"]) for r in records}
        require(len(y)==len(records)==9,"Menu coverage")
        win=[[c for c in COMMANDS if y[i,c]] for i in range(3)]
        hits={c:sum(y[i,c] for i in range(3)) for c in COMMANDS}
        stable=[c for c,n in hits.items() if n==3]
        mixed=[c for c,n in hits.items() if 0<n<3]
        cs=[]
        swaps=[]
        for k in ("0","1","2"):
            before=choices[sid]["details"][k]
            c=choices[sid]["choices"][k]
            require(before["choices"]["weighted"]==c,"Unsealed pick")
            after=[]
            for i,sub in enumerate(substitutions[sid]):
                a=sub[k]["choices"]["weighted"] if sub else None
                after.append(a)
                chosen=y[i,c]
                alt=None if a is None else y[i,a]
                events.append(meta|dict(rep=i,seed=k,winners=" ".join(map(str,win[i])) or "none",
                    nwin=len(win[i]),choice=c,hit=chosen,observed_choice=a,observed_hit=alt,
                    gain=int(alt==1 and chosen==0),loss=int(alt==0 and chosen==1),
                    solvable_miss=int(chosen==0 and bool(win[i])),no_win=int(not win[i])))
            cases.append(meta|dict(seed=k,choice=c,seats=hits[c],substituted=" ".join(map(str,after)),
                                   **classify(hits,c,after)))
            cs.append(c)
            swaps.append(after)
        miss,fix=robust(hits,cs,swaps)
        panel[meta["block"],meta["gap"],meta["support"]]=dict(choices=cs,hits=hits,corrected=fix)
        conditions.append(meta|dict(minus12=hits[-12],plus12=hits[12],plus32=hits[32],
                       stable=" ".join(map(str,stable)) or "none",mixed=len(mixed),
                       choices=" ".join(map(str,cs)),missed=miss,corrected=fix,
                       fixed_alternative=swaps[0][0] if fix else None,empty=sum(map(len,win))==0))
    pairs=[]
    for b in range(1,5):
        for g in (4,16):
            single,flat=[panel[b,g,v] for v in ("raised","flat2")]
            pairs.append(dict(block=b,gap=g,matched=single["choices"]==flat["choices"],
                  raised=specific(single,flat),flat2=specific(flat,single)))
    support={f"{g}_{v}":[r["block"] for r in pairs if r["gap"]==g and r[v]]
             for g in (4,16) for v in ("raised","flat2")}
    per_seed=[]
    for s in ("0","1","2"):
        ev=[r for r in events if r["seed"]==s]
        ca=[r for r in cases if r["seed"]==s]
        require(len(ev)==48 and len(ca)==16,"Denominators")
        per_seed.append(dict(seed=s,menus=len(ev),choices=dict(Counter(r["choice"] for r in ca)),
            hits=sum(x["hit"] for x in ev),solvable_misses=sum(x["solvable_miss"] for x in ev),
            sub_available=sum(x["observed_hit"] is not None for x in ev),
            sub_hits=sum(x["observed_hit"] or 0 for x in ev),
            gains=sum(x["gain"] for x in ev),losses=sum(x["loss"] for x in ev),
            misses=[r["condition"] for r in ca if r["missed"]],
            corrected=[r["condition"] for r in ca if r["corrected"]]))
    blocks=sorted({r["block"] for r in conditions if r["corrected"]})
    counts={k:sum(int(r[k]) for r in attempts) for k in ("lifted","arrived","released","seated",
                                                           "grasp_steps","carry_steps","place_steps")}
    summary=dict(attempts=len(attempts),**counts,menus=dict(Counter(x["nwin"] for x in events if x["seed"]=="0")),
                 empty_conditions=sum(r["empty"] for r in conditions),mixed_groups=sum(r["mixed"] for r in conditions),
                 stable_available=sum(r["stable"]!="none" for r in conditions),seeds=per_seed,
                 robust_miss=[r["condition"] for r in conditions if r["missed"]],
                 corrected=[r["condition"] for r in conditions if r["corrected"]],
                 corrected_draws=blocks,forecast_lead=len(blocks)>=2,specific_draws=support,
                 support_lead=any(len(v)>=2 for v in support.values()))
    for name,rows in (("menus",events),("conditions",conditions),("seeds",cases),("pairs",pairs)):
        table(name+".csv",rows)
    store(REPORT/"summary.json",summary)
    print(summary)


if __name__=="__main__":
    main()
