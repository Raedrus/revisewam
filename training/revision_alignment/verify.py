"""Independent raw-file and table checks, including all fixed-nest substitutions."""
from collections import Counter
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from .audit import REPORT, Alignment, PRIMARY, read, require, save, verify
from training.revision_qualification.protocol import ROOT, digest
from training.revision_alignment.study import validate_capture


def rows(name):
    with (REPORT/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def check():
    verify(ROOT,{v[66:]:v[:64] for v in (REPORT/"analysis.sha256").read_text().splitlines()})
    study=Alignment()
    out=study.out
    plan=study.plan()
    validate_capture(out,plan)
    verify(out,read(out/"evaluated.sha256.json"))
    closure=read(out/"closed.json")
    require(closure["evaluation"]==digest(out/"evaluated.sha256.json"),"Closure changed")
    by_id={r["trial"]:r for r in rows("trials")}
    arms=rows("choices")
    fixed=rows("common-nest")
    experiments=read(REPORT/"results.json")
    require(len(experiments)==4 and len(by_id)==72,"Incomplete table")
    require(read(out/"independent-readback.json")["exact"],"Missing readback")
    events=[]
    for j in plan["scenes"]:
        for c,tid in j["branches"].items():
            v=by_id[tid]
            require(int(v["command"])==int(c) and int(v["reset"])==j["reset"]
                    and int(v["body"])==j["body_mm"],"Assignment drift")
            gt=read(out/"audit/trials"/tid/"ground-truth.json")
            verdict=gt["verdict"]
            require((v["seated"]=="True")==verdict["success"],"Wrong terminal status")
            tidlog=read(out/"audit/instrumentation"/tid/"trace.json")
            events.append(tidlog["start_ns"])
            require(tidlog["frames"][-1]["tick"]==gt["terminal_tick"],"Wrong final frame")
            q=read(out/"interventions"/f"arrival-{tid}.json")
            w,x,y,z=q["pose"][3:]
            angle=np.degrees(np.arcsin((2*(w*y-z*x))/(w*w+x*x+y*y+z*z)))
            require(abs(angle-float(v["pitch_deg"]))<1e-8,"Pitch mismatch")
            require(q["tick"]==tidlog["frames"][2]["tick"],"Wrong frame")
            if v["arrived"]=="True":
                require((v["released"]=="True")==tidlog["place"]["released"],"Wrong release")
    require(min(events)>read(out/"independent-readback.json")["verified_ns"],"Premature motion")
    checks=[]
    for e in experiments:
        b=e["body"]
        c=PRIMARY[b]
        selected=[v for v in by_id.values() if int(v["command"])==c and int(v["body"])==b and
                  v["arrived"]=="True" and (e["scope"]=="all" or v["released"]=="True")]
        yes=[int(v["reset"]) for v in selected if v["seated"]=="True"]
        no=[int(v["reset"]) for v in selected if v["seated"]!="True"]
        require((len(selected),len(yes),len(no)*len(yes))==(e["n"],e["seated"],e["pairs"]),"Count drift")
        values={int(v["reset"]):v for v in selected}
        def array(ids,key):
            return np.array([float(values[k][key]) for k in ids])
        def count(delta):
            return float(np.sum(delta>0)+.5*np.sum(delta==0)) if delta.size else None
        diff={}
        for axis,key in [("pitch","pitch_deg"),("x","dx_mm")]:
            a,bad=array(yes,key)[:,None],array(no,key)[None,:]
            require(count(abs(bad)-abs(a))==e[axis+"_correct"],"Rank mismatch")
            diff[axis]=abs(a-bad)
        for axis,mask in [("x",(diff["pitch"]<=.15)&(diff["x"]>=.65)),
                          ("tilt",(diff["pitch"]>=.35)&(diff["x"]<=.25))]:
            i,j=linear_sum_assignment(mask.astype(float),maximize=True)
            require(mask.sum()==e[axis+"_matches"] and mask[i,j].sum()==len(e[axis+"_disjoint"]),
                    "Wrong disjoint pair count")
        for s in e["seeds"]:
            sub=[v for v in fixed if int(v["body"])==b and int(v["seed"])==s["seed"] and v["scope"]==e["scope"]]
            matrix={(int(v["crop_reset"]),int(v["grip_reset"])):float(v["logit"]) for v in sub}
            require(len(sub)==len(matrix)==12*len(selected),"Missing cross")
            def ranking(k):
                return count(np.array([matrix[a if k<0 else k,a]-matrix[d if k<0 else k,d]
                                       for a,d in product(yes,no)]))
            require([ranking(k) for k in range(-1,12)]==[s["correct"]]+s["fixed"],"Wrong logit ranks")
        checks.append(dict(body=b,scope=e["scope"],rankings=len(e["seeds"])*13))
    report=dict(closure=digest(out/"closed.json"),decision=digest(out/"decisions.sha256.json"),
                starts=len(plan["scenes"]),branches=len(by_id),place_steps=sum(int(v["n_place"]) for v in by_id.values()),
                max_command_error=max(float(v["error"]) for v in by_id.values() if v["error"]),
                checked=checks,counts=closure["counts"])
    save(REPORT/"verification.json",(json.dumps(report,indent=2,sort_keys=True)+"\n").encode())
    print(report)
    for b in PRIMARY:
        print("Base",b)
        for name in ("incumbent","observed","direct","structured","direct_aux"):
            print(name,[(sum(v["seated"]=="True" for v in cases),dict(Counter(v["choice"] for v in cases)))
                  for seed in range(3) for cases in [[v for v in arms if int(v["body"])==b and
                                                    v["arm"]==name and int(v["seed"])==seed]]])


if __name__=="__main__":
    check()
