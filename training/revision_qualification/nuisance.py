"""Right-hand fixture controls on fresh blocks, conditional on physical reversal."""
from . import guide
from .geometry import build_runner
from .protocol import ROOT, CODE, read, require, verify
from .guide import validate_capture

NAME = "revision-study-nuisance-dev-20261212-v1"
SEED = 476303
BLOCKS = 3
PLAN = "plans/revision-nuisance-qualification.md"
CELLS = [c | dict(variant=variant,shim_mm=x) for c in guide.CELLS if c["side"]=="right"
         for variant,x in (("base",-60),("finish",-60),("rim",-49))]


def parent_files():
    g=ROOT/"outputs"/guide.NAME
    verify(g,{"closed.json":"fcbeef7e0ebde2e37ff5c22f4c0be17a10e80f6fbd1e692f95fbdc1797bf0154"})
    require(read(g/"closed.json")["gate"]["passed"],"Unqualified redistribution")
    return [*guide.parent_files(), g/"closed.json", g/"manifest.json", CODE/"guide.py", ROOT/guide.PLAN]


def assess(out,rows):
    checks=guide.verified_rows(out,rows)
    pairs=[]
    contrasts=[]
    for b in range(BLOCKS):
        jobs={(j["layout"],j["variant"]):j for j in rows if j["reset"]==b}
        for variant in ("base","finish","rim"):
            io,oi=jobs["IO",variant],jobs["OI",variant]
            wins={j["layout"]:checks[j["scene_id"]]["wins"] for j in (io,oi)}
            comparable=guide.matched(io,oi)
            pairs.append(dict(reset=b,variant=variant,matched=comparable,wins=wins,
                              reversal=comparable and wins["IO"]==[12] and wins["OI"]==[-12]))
        for layout in ("IO","OI"):
            ref=jobs[layout,"base"]
            for variant in ("finish","rim"):
                new=jobs[layout,variant]
                comparable=guide.matched(ref,new)
                contrasts.append(dict(reset=b,layout=layout,variant=variant,matched=comparable,
                    base=ref["scene_id"],edited=new["scene_id"],same_status=ref["status"]==new["status"],
                    eligible=comparable and ref["status"]==new["status"] and "seated" in ref["status"]))
    passed={}
    for v in ("base","finish","rim"):
        selected=[p for p in pairs if p["variant"]==v]
        passed[v]=bool(sum(p["reversal"] for p in selected)>=2 and selected[-1]["reversal"])
    return dict(passed=passed,blocks=pairs,contrasts=contrasts,execution=checks)
