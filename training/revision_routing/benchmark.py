"""Blind routing from archived blocks. Physical labels never enter the scoring function."""
from collections import defaultdict
from statistics import fmean
import torch
from training.revision_study.contracts import COMMANDS
from training.revision_stage2.predict import _arrival
from training.revision_study.fit import configure
from training.revision_study.receipts import write
from training.revision_discovery.diagnose import pick
from training.revision_qualification.protocol import Study
from training.revision_clearance.panel import PARENTS
from training.revision_alignment.study import Alignment
from .fit import OUT,ROOT,verify,read,require,digest,seal,CODE,PLAN
from .predict import load,issue,CASES,ACTIONS,EXTRAS
from .route import propose

PINS=PARENTS|{"alignment":"96f3d381ef66180fd61184af6c22be7654a431bcd6a6aaa180f2d33479e46057"}


def archived(name,models,side):
    study=Alignment() if name=="alignment" else Study(name)
    src=study.out
    verify(src,{"closed.json":PINS[name]})
    verify(src,{"evaluated.sha256.json":read(src/"closed.json")["evaluation"]})
    verify(src,read(src/"evaluated.sha256.json"))
    plan=study.plan()
    study.choices(plan)
    jobs=[j for j in plan["scenes"] if j["side"]==side and (side=="right" or j["lip"]=="far")]
    scores=issue(models,study,jobs)
    rows=[j for j in read(src/"results/rows.json") if j["scene_id"] in scores]
    return evaluate(study,models,rows,scores)


@torch.no_grad()
def evaluate(study,models,rows,scores):
    require(len(rows)==len(scores)==len({j["scene_id"] for j in rows}),"Partial panel")
    records=[]
    out=study.out
    for j in rows:
        sid=j["scene_id"]
        trials=[j["branches"][str(c)] for c in COMMANDS]
        for tid,status in zip(trials,j["status"],strict=True):
            verify(out,read(out/"audit/attempts"/tid/"receipt.json")["files_sha256"])
            require(read(out/"audit/trials"/tid/"ground-truth.json")["verdict"]["status"]==status,
                    "Stale grade")
        require(len(j["status"])==3 and all(x["arrived"] for x in j["outcomes"]),"Missing observations")
        hands=[_arrival(out/"trials"/tid) for tid in trials]
        wrist=torch.stack([h.wrist for h in hands])
        fingers=torch.stack([h.fingers for h in hands])
        from training.revision_study.contracts import image
        nest=image(study.start(j)/"prepickup-nest-crop.png").expand(3,-1,-1,-1)
        winners=[c for c,y in zip(COMMANDS,j["status"],strict=True) if y=="seated"]
        for s,(entry,(historical,reader,_,_),*_) in models.items():
            vs=scores[sid][str(s)]
            require(vs["transport"]==j["observed"][str(s)]["transport"],"Transport changed")
            for case in CASES:
                arms=vs["cases"][case]
                require(arms["v3"]["logits"]==j["seeds"][str(s)]["incumbent"]["logits"],"Model drift")
                observed=j["observed"][str(s)]["choices"]["weighted"]
                if case=="legacy":
                    observed=pick(historical(reader(wrist,fingers),nest),torch.tensor(vs["transport"]))
                elif case=="bottleneck":
                    observed=arms["keep"]["choice"]
                choices={arm:values["choice"] for arm,values in arms.items()}|{"observed":observed}
                records.append(dict(scene=sid,block=j["session_id"],reset=j["reset"],seed=s,case=case,
                    trials=trials,winners=winners,choices=choices,available=int(bool(winners)),
                    hits={arm:int(c in winners) for arm,c in choices.items()}))
    return records


def aggregate(records,case):
    rows=[x for x in records if x["case"]==case]
    blocks=[]
    for ident in sorted(set(r["block"] for r in rows)):
        sub=[x for x in rows if x["block"]==ident]
        split=[[r for r in sub if r["seed"]==i] for i in range(3)]
        require(all(len(s)==len({r["scene"] for r in sub}) and
                    {v["scene"] for v in s}=={v["scene"] for v in sub} for s in split),"Incomplete seeds")
        blocks.append({a:[fmean(r["hits"][a] if a!="available" else r["available"] for r in sl) for sl in split]
                       for a in (*ACTIONS,"observed","remove","available")})
    summary={k:[sum(r["hits"][k] for r in rows if r["seed"]==s) for s in range(3)]
             for k in (*ACTIONS,*EXTRAS,"observed")}
    return dict(starts=len(rows)//3,blocks=len(blocks),available=sum(x["available"] for x in rows if x["seed"]==0),
                scores=summary),blocks


def decide(records):
    result={}
    for case in CASES:
        summary,blocks=aggregate(records,case)
        result[case]=summary|propose(blocks)
    return result


def run():
    configure("cpu")
    require(digest(PLAN)==read(OUT/"train.json")["goal"],"Protocol drift")
    models=load()
    past=archived("guide",models,"right")+archived("nuisance",models,"right")
    require(len({r["scene"] for r in past})==24,"Missing historical cases")
    decisions=decide(past)
    natural=archived("coverage",models,"left")+archived("guide",models,"left")+archived("alignment",models,"left")
    left=decide(natural)["current"]
    for key,value in decisions.items():
        print(key,value["route"],value["scores"],flush=True)
    print("Natural left",left,flush=True)
    for file,data in (("past",past),("recommendations",decisions),("natural",natural),("left",left)):
        write(OUT/(file+".json"),data)
    write(OUT/"selection.json",seal(OUT,["past.json","natural.json","recommendations.json","left.json","fit.json"]))


if __name__=="__main__":
    run()
