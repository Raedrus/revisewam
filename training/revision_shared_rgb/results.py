"""All outcomes and contrasts. The independent unit is the draw."""
import csv
from collections import Counter
from statistics import fmean,median
from .protocol import (ROOT,HERE,OUT,REPORT,MODES,COMMANDS,read,verify,require,hashes,checked)
from .sensors import table,store

METRICS=("correction_mm","gap_mm","step90_mm","used_tab_x","used_tab_y","used_tab_z",
         "used_tab_yaw","used_nest_x","used_nest_y","used_nest_yaw")


def spread(rows,k):
    xs=[float(r[k]) for r in rows if r[k] not in ("",None)]
    return max(xs)-min(xs) if len(xs)==len(rows) else None


def eligible(winners,picks):
    """All repeats fail for each chosen command and one common alternative always seats."""
    require(len(winners)==3 and len(picks)==3,"Expected three menus and three models")
    common=set.intersection(*map(set,winners))
    by_seed=[sorted(common) if not any(p in w for w in winners) else [] for p in picks]
    return by_seed,sorted(set.intersection(*map(set,by_seed)))


def reversal(a,b):
    return len(a)==len(b)==3 and len(set(a))==len(set(b))==1 and len(a[0])==len(b[0])==1 and a[0]!=b[0]


def compare(a,b):
    return dict(shared_only=sum(x and not y for x,y in zip(a,b,strict=True)),
                recaptured_only=sum(y and not x for x,y in zip(a,b,strict=True)),
                both=sum(x and y for x,y in zip(a,b,strict=True)),
                neither=sum(not x and not y for x,y in zip(a,b,strict=True)))


def evaluate(rows):
    lookup={(int(r["condition"]),r["mode"],int(r["rep"]),int(r["command"])):r for r in rows}
    require(len(lookup)==len(rows)==216 and all(r["seated"] in ("0","1") for r in rows),"Incomplete cohort")
    groups,menus,conditions,paired=[],[],[],[]
    saved={}
    for i in range(1,13):
        for mode in MODES:
            local=[lookup[i,mode,rep,c] for rep in range(3) for c in COMMANDS]
            root=local[0]
            key=dict(condition=i,block=int(root["block"]),layout=root["layout"],mode=mode)
            picks=[int(root[f"choice_{s}"]) for s in range(3)]
            require(all([int(r[f"choice_{s}"]) for s in range(3)]==picks for r in local),"Changing choice")
            wins=[]
            for rep in range(3):
                w=tuple(c for c in COMMANDS if int(lookup[i,mode,rep,c]["seated"]))
                wins.append(w)
                menus.append(key|dict(repeat=rep+1,winners=" ".join(map(str,w)) or "none",n=len(w),
                     **{f"choice_{s}":p for s,p in enumerate(picks)},
                     **{f"seat_{s}":int(p in w) for s,p in enumerate(picks)}))
            saved[i,mode]=wins
            variable=0
            for c in COMMANDS:
                sub=[lookup[i,mode,rep,c] for rep in range(3)]
                n=sum(int(r["seated"]) for r in sub)
                variable+=int(0<n<3)
                groups.append(key|dict(command=c,seats=n,variable=int(0<n<3),
                     **{k+"_range":spread(sub,k) for k in METRICS}))
            per_seed,other=eligible(wins,picks)
            conditions.append(key|dict(variable_groups=variable,variable_menu=int(len(set(wins))>1),
                       empty=sum(not w for w in wins),multi=sum(len(w)>1 for w in wins),
                       robust=" ".join(map(str,other)),
                       **{f"alternative_{s}":" ".join(map(str,z)) for s,z in enumerate(per_seed)},
                       **{f"seats_{s}":sum(p in w for w in wins) for s,p in enumerate(picks)},
                       **{f"rescuable_{s}":sum(bool(w) and p not in w for w in wins) for s,p in enumerate(picks)}))
        for rep in range(3):
            for c in COMMANDS:
                a,b=[lookup[i,m,rep,c] for m in MODES]
                require(int(a["slot"])+int(b["slot"])==1 and a["position"]==b["position"],"Unmatched order")
                paired.append(dict(condition=i,block=int(a["block"]),layout=a["layout"],repeat=rep+1,
                       command=c,first="shared" if a["slot"]=="0" else "recaptured",
                       shared=int(a["seated"]),recaptured=int(b["seated"]),
                       delta=int(a["seated"])-int(b["seated"]),
                       **{k+"_delta":float(a[k])-float(b[k]) if a[k] and b[k] else None for k in METRICS}))
    summary={}
    for mode in MODES:
        g=[r for r in groups if r["mode"]==mode]
        cs=[r for r in conditions if r["mode"]==mode]
        t=[r for r in rows if r["mode"]==mode]
        summary[mode]=dict(attempts=len(t),statuses=dict(Counter(x["status"] for x in t)),
           arrived=sum(int(x["arrived"]) for x in t),released=sum(int(x["released"]) for x in t),
           variable_groups=sum(x["variable"] for x in g),variable_sets=sum(x["variable_menu"] for x in cs),
           empty=sum(x["empty"] for x in cs),multi=sum(x["multi"] for x in cs),
           robust_conditions=[x["condition"] for x in cs if x["robust"]],
           robust_draws=sorted({x["block"] for x in cs if x["robust"]}),
           strict_reversals=[i for i in (7,9,11) if reversal(saved[i,mode],saved[i+1,mode])],
           live_same=sum(x["live_equal_start"]=="True" for x in t),
           v3=[dict(seats=sum(x[f"seats_{s}"] for x in cs),
                    rescuable=sum(x[f"rescuable_{s}"] for x in cs),
                    missed_conditions=[x["condition"] for x in cs if x[f"alternative_{s}"]],
                    live_switches=sum(x[f"choice_{s}"]!=x[f"rerank_{s}"] for x in t)) for s in range(3)],
           commands=sum(int(x["place_steps"]) for x in t),
           step90_available=sum(bool(x["step90_mm"]) for x in t),
           localization={k:dict(median=median(float(x[k]) for x in t),maximum=max(float(x[k]) for x in t))
                         for k in ("tab_xy_mm","tab_xyz_mm","nest_xy_mm")})
    v3=[]
    for s in range(3):
        v3.append(compare(*[[r[f"seat_{s}"] for r in menus if r["mode"]==m] for m in MODES]))
    equal=[]
    for block in range(1,10):
        b=dict(block=block)
        for mode in MODES:
            sub=[x for x in conditions if x["block"]==block and x["mode"]==mode]
            for k in ("variable_groups","variable_menu","empty","seats_0","seats_1","seats_2"):
                b[mode+"_"+k]=fmean(x[k] for x in sub)
        equal.append(b)
    contrasts=dict(group_variation=compare(*[[r["variable"] for r in groups if r["mode"]==m] for m in MODES]),
                   menu_variation=compare(*[[r["variable_menu"] for r in conditions if r["mode"]==m] for m in MODES]),
                   branch_seats=compare([r["shared"] for r in paired],[r["recaptured"] for r in paired]),
                   v3=v3,draw_mean={k:fmean(r[k] for r in equal) for k in equal[0] if k!="block"})
    for m in MODES:
        sub=[r for r in paired if r["first"]==m]
        contrasts[m+"_first"]=compare([r["shared"] for r in sub],[r["recaptured"] for r in sub])
    a,b=[summary[m] for m in MODES]
    summary.update(paired=contrasts,
        stabilized=a["variable_groups"]<b["variable_groups"] and a["variable_sets"]<b["variable_sets"],
        persistent=sorted(i for i in range(1,13) if
                set.intersection(*(set(x["robust"].split()) for x in conditions if x["condition"]==i))),
        rq3_replication=len(a["robust_draws"])>=2)
    ranges=[]
    for family in ("all","IO","tight","open"):
        for mode in MODES:
            sub=[r for r in groups if r["mode"]==mode and (family=="all" or family==r["layout"])]
            stats=dict(layout=family,mode=mode,groups=len(sub),variable=sum(r["variable"] for r in sub),
                       seats=sum(r["seats"] for r in sub))
            for k in METRICS:
                vals=[r[k+"_range"] for r in sub if r[k+"_range"] is not None]
                stats[k+"_n"]=len(vals)
                stats[k+"_mean"]=fmean(vals) if vals else None
                stats[k+"_median"]=median(vals) if vals else None
            ranges.append(stats)
    return summary,dict(groups=groups,menus=menus,conditions=conditions,paired=paired,blocks=equal,ranges=ranges)


def main():
    checked()
    verify(ROOT,read(OUT/"evaluated.json"))
    verify(ROOT,read(OUT/"measurements.json"))
    with (REPORT/"attempts.csv").open() as f:
        summary,tables=evaluate(list(csv.DictReader(f)))
    for name,rows in tables.items():
        table(name+".csv",rows)
    store(REPORT/"summary.json",summary)
    print(summary)


if __name__=="__main__":
    main()
