"""Independent readback, trace checks and first-choice tables. No motion."""
from collections import Counter
from pathlib import Path
import csv
import io
import json
import time
import torch
from training.revision_routing.benchmark import evaluate,decide,aggregate
from training.revision_routing.fit import REPORT,OUT,ROOT,read,digest,require,verify,configure
from training.revision_routing.fresh import Fresh,Transfer,predictions,corrected
from training.revision_routing.predict import CASES,ACTIONS,EXTRAS,load
from training.revision_discovery.data import checked_save
from training.revision_discovery.diagnose import pick
from training.revision_study.contracts import COMMANDS,image
from training.revision_clearance.vision import STROKE_MM,feature
from training.world_model.dataset import PICKUP_WS_CROP_FRAC
from training.revision_qualification.protocol import Study
from training.revision_alignment.study import Alignment


def table(name,data):
    stream=io.StringIO()
    w=csv.DictWriter(stream,list(data[0]))
    w.writeheader()
    w.writerows(data)
    checked_save(REPORT/name,stream.getvalue().encode())


def save(name,result):
    checked_save(REPORT/name,(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n").encode())


def retrospective():
    rows=[]
    for study in (Study("guide"),Study("nuisance"),Study("coverage"),Alignment()):
        out=study.out
        study.choices(study.plan())
        verify(out,{"evaluated.sha256.json":read(out/"closed.json")["evaluation"]})
        verify(out,read(out/"evaluated.sha256.json"))
        for j in read(out/"results/rows.json"):
            if j["side"]=="left" and j["lip"]!="far" or study.name=="coverage" and j["side"]=="right":
                continue
            path=study.start(j)
            gap=feature(image(path/"start-workspace.png",PICKUP_WS_CROP_FRAC))*STROKE_MM
            for s in ("0","1","2"):
                arm=j["seeds"][s]["incumbent"]
                corrected_z,edge=corrected(torch.tensor(arm["logits"]),gap)
                new=pick(corrected_z,torch.tensor(arm["transport"]))
                old=arm["choices"]["weighted"]
                def hit(c):
                    return int(j["status"][COMMANDS.index(c)]=="seated")
                rows.append(dict(source=study.name,scene=j["scene_id"],block=j["reset"],side=j["side"],
                    seed=s,gap=gap,old=old,new=new,rule=edge,keep=hit(old),corrected=hit(new),direct_rule=hit(edge),
                    opportunity=int("seated" in j["status"])))
    table("edge-archive.csv",rows)
    for side in ("left","right"):
        subset=[r for r in rows if r["side"]==side]
        print("retrospective",side,len(subset)//3,{k:[sum(r[k] for r in subset if r["seed"]==s) for s in "012"]
                                            for k in ("keep","corrected","direct_rule","opportunity")})


def check(study,models):
    plan=study.plan()
    out=study.out
    decision,_=study.choices(plan)
    lock=read(out/"lock.json")
    require(lock["files"][str((out/"routing.json").relative_to(ROOT))]==digest(out/"routing.json"),"Unbound")
    logged=read(out/"routing-readback.json")
    require(logged["digest"]==digest(out/"routing.json"),"Changed extra predictions")
    closure=read(out/"closed.json")
    verify(out,{"evaluated.sha256.json":closure["evaluation"]})
    verify(out,read(out/"evaluated.sha256.json"))
    scores=read(out/"routing.json")
    require(predictions(study,plan)==scores,"Independent predictions changed")
    rows=read(out/"results/rows.json")
    issued=read(out/"independent-readback.json")["verified_ns"]
    first=min(read(out/"audit/attempts"/tid/"receipt.json")["started_ns"]
              for j in rows for tid in j["branches"].values())
    require(issued<=logged["ns"]<first and len(rows)*3==plan["count"],"Readback chronology")
    raw=evaluate(study,models,rows,scores)
    for j in rows:
        for s,arms in scores[j["scene_id"]].items():
            for name in CASES:
                for arm,v in arms["cases"][name].items():
                    require(v["choice"]==pick(torch.tensor(v["logits"]),torch.tensor(arms["transport"])),"Bad rank")
            require(arms["edge"]["choice"]==pick(torch.tensor(arms["edge"]["logits"]),
                                               torch.tensor(arms["transport"])),"Edge rank drift")
    details=dict(closure=digest(out/"closed.json"),decision=decision,routing=logged["digest"],
         count=closure["counts"],steps=sum(t["total_commands"] for j in rows for t in j["traces"]),
         max_error=max(t["max_command_abs_error"] for j in rows for t in j["traces"]))
    return rows,scores,raw,details


def main():
    configure("cpu")
    verify(OUT,read(OUT/"selection.json"))
    selected=read(OUT/"recommendations.json")
    require(decide(read(OUT/"past.json"))==selected,"Archive decision drift")
    models=load()
    rows,scores,raw,proof=check(Fresh(),models)
    primary=[]
    cases={}
    for case in CASES:
        prior=selected[case]
        method=prior["route"]
        policy=method if method in ACTIONS else "keep"
        summary,_=aggregate(raw,case)
        cases[case]=dict(recommendation=method,applied=policy,results=summary,
                         selected_hits=summary["scores"][policy])
        for r in raw:
            if r["case"]!=case:
                continue
            primary.append(dict(case=case,scene=r["scene"],reset=r["reset"],seed=r["seed"],
                          recommendation=method,selected=r["choices"][policy],success=r["hits"][policy],
                          winning=" ".join(map(str,r["winners"])),**r["choices"]))
    table("fresh-choices.csv",primary)
    proof["geometry"]=read(Fresh().out/"closed.json")["gate"]
    save("fresh.json",dict(cases=cases,audit=proof))
    print(cases,flush=True)
    left,issued,raw2,proof2=check(Transfer(),models)
    diagnostic=[]
    for j in sorted(left,key=lambda x:(x["reset"],-x["body_mm"])):
        for s,score in issued[j["scene_id"]].items():
            w=[c for c,v in zip(COMMANDS,j["status"],strict=True) if v=="seated"]
            choices={k:v["choice"] for k,v in score["cases"]["current"].items()}
            extra=score["edge"]
            diagnostic.append(dict(scene=j["scene_id"],reset=j["reset"],body=j["body_mm"],seed=s,
                winners=" ".join(map(str,w)),available=int(bool(w)),travel=extra["travel"],
                edge=extra["choice"],rule=extra["rule"],**choices,
                edge_hit=int(extra["choice"] in w),keep_hit=int(choices["keep"] in w),
                rule_hit=int(extra["rule"] in w)))
    table("transfer-choices.csv",diagnostic)
    gate=read(Transfer().out/"closed.json")["gate"]
    totals={k:[sum(x[k] for x in diagnostic if x["seed"]==s) for s in "012"]
            for k in ("available","keep_hit","edge_hit","rule_hit")}
    totals.update(aggregate(raw2,"current")[0]["scores"])
    save("transfer.json",dict(scores=totals,gate=gate["passed"],blocks=gate["blocks"],audit=proof2))
    print(totals,gate["passed"],gate["blocks"])
    executed=[]
    for j in rows+left:
        for c,y,t in zip(COMMANDS,j["status"],j["traces"],strict=True):
            executed.append(dict(trial=j["branches"][str(c)],scene=j["scene_id"],reset=j["reset"],
                       side=j["side"],layout=j["layout"],variant=j["variant"],command=c,status=y,
                       released=t["released"],decision_z=t["decision_z_mm"],place_steps=t["total_commands"],
                       error=t["max_command_abs_error"]))
    require(len(executed)==len({v["trial"] for v in executed})==54,"Duplicate or missing branch")
    table("executions.csv",executed)
    for e,*_ in models.values():
        e.assert_frozen()


if __name__=="__main__":
    import sys
    if "archive" in sys.argv:
        retrospective()
    else:
        main()
