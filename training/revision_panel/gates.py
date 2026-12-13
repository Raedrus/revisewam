"""The qualification gates run only after the frozen forecasts and substitutions are sealed."""
from collections import Counter
from .protocol import COMMANDS,N,REGIMES,require


def classify(hits,picks,sub):
    require(set(hits)==set(COMMANDS) and all(v in range(4) for v in hits.values()),"Bad counts")
    require(len(picks)==len(sub)==3 and all(len(r)==3 for r in sub),"Incomplete ranking panel")
    stable={c for c,v in hits.items() if v==3}
    sole=next(iter(stable)) if stable and sum(hits.values())==3 else None
    miss=bool(stable and all(hits[c]==0 for c in picks))
    after={c for row in sub for c in row}
    corrected=miss and len(after)==1 and after<=stable
    return dict(sole=sole,miss=miss,corrected=corrected,
        fixed=next(iter(after)) if corrected else None,
        direct=corrected and picks==[32]*3 and after=={12},
        chosen=picks[0] if len(set(picks))==1 else None,
        stable=bool(stable),empty=sum(hits.values())==0)


def decide(cells):
    require(set(cells)=={(i,k) for i in range(1,N+1) for k in REGIMES},"Missing condition")
    checks=[]
    for i in range(1,N+1):
        a,b,c,d,e,f=[cells[i,k] for k in REGIMES]
        def keep(x,target):
            return x["sole"]==target and x["chosen"]==target
        checks.append(dict(draw=i,free_pair=keep(a,12) and keep(b,-12),
              close_retained=c["hits"][32]==3 and c["chosen"]==32,
              close_exclusive=keep(c,32),io16=d["direct"],io4=f["direct"],
              oi16_sole=e["sole"],guide_flip=d["sole"] is not None and e["sole"] is not None
                  and d["sole"]!=e["sole"]))
    def ids(key):
        return [x["draw"] for x in checks if x[key]]
    winners=Counter(x["oi16_sole"] for x in checks if x["oi16_sole"] is not None)
    directions=Counter((cells[x["draw"],"IO_16"]["sole"],x["oi16_sole"]) for x in checks if x["guide_flip"])
    passed=dict(free_pair=len(ids("free_pair"))>=4,close_retained=len(ids("close_retained"))>=2,
                close_exclusive=len(ids("close_exclusive"))>=2,io16=len(ids("io16"))>=2,
                oi16=max(winners.values(),default=0)>=2,
                guide_flip=max(directions.values(),default=0)>=2)
    return checks,dict(passed=passed,core=passed["free_pair"] and passed["close_retained"] and passed["io16"],
                       draws={k:ids(k) for k in ("free_pair","close_retained","close_exclusive","io16","io4","guide_flip")})
