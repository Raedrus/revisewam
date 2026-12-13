"""Registered decisions computed from outcomes and sealed choices after scoring."""
from .protocol import COMMANDS,require


def exact_case(hits,choices,after):
    require(set(hits)==set(COMMANDS) and all(v in range(4) for v in hits.values()),"Counts")
    require(len(choices)==len(after)==3 and all(len(row)==3 for row in after),"Coverage")
    miss=all(c==32 for c in choices) and hits[32]==0 and hits[12]==3
    return miss,miss and all(c==12 for row in after for c in row)


def paired(cells):
    require(set(cells)=={(b,g) for b in range(1,9) for g in (4,16)},"Eight complete draws")
    pairs=[]
    for b in range(1,9):
        a,d=cells[b,4],cells[b,16]
        pairs.append(dict(block=b,miss4=a["miss"],miss16=d["miss"],
              corrected4=a["fix"],corrected16=d["fix"],
              preserved32=a["hits"][32]==3 and all(c==32 for c in a["choices"]),
              reversal=a["hits"]=={-12:0,12:0,32:3} and d["hits"]=={-12:0,12:3,32:0}))
    return pairs


def decision(pairs,fixed,replay,policy):
    require(len(pairs)==8 and len(fixed)==len(replay)==len(policy)==3,"Incomplete decision")
    primary=[p["block"] for p in pairs if p["corrected16"]]
    reverse=[p["block"] for p in pairs if p["reversal"]]
    best=max(fixed.values())
    return dict(primary_draws=primary,replicated=len(primary)>=2,
                reversal_draws=reverse,repeated_reversal=len(reverse)>=2,
                best_fixed=best,policy_beats_fixed=all(x>best for x in policy),
                replay_beats_fixed=all(x is not None and x>best for x in replay))
