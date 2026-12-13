"""I4 recorded-panel diagnosis and start-only counterfactual comparisons. No execution."""
from collections import Counter,defaultdict
from itertools import combinations
from statistics import fmean
import numpy as np
from scipy.special import expit
import torch

from training.revision_study.contracts import COMMANDS,load_start,command
from training.revision_study.fit import configure
from training.revision_stage2.predict import load_panel
from training.revision_alignment.study import Alignment
from training.revision_clearance.panel import Panel,passes
from training.revision_clearance.replicate import Replication
from training.revision_arrival.replay import PINS
from .data import OUT, REPORT, ROOT, read, require, digest, verify, json, checked_save, table
from .forecast import load_refit,features,mlp
from .models import OldState, Interaction, CANDIDATES
from .select_revision import recommend,summarize


def classify(labels,prior,sub):
    if len(labels)!=3 or any(v is None for v in labels):
        return "partial_diagnosis"
    require(prior in COMMANDS and sub in COMMANDS and all(type(x)==bool for x in labels),"Invalid choices")
    if not any(labels):
        return "coverage_incident"
    a,b=[labels[COMMANDS.index(c)] for c in (prior,sub)]
    return ("retained_success" if a else "unresolved_miss") if a==b else ("rescue" if b else "harm")


def pick(z,t):
    require(z.shape==t.shape==(3,) and torch.isfinite(z).all().item()
            and ((t>=0)&(t<=1)).all().item(),"Invalid decision")
    return COMMANDS[int((z.sigmoid()*t).argmax())]


def endpoint(t):
    states=load_refit(t)
    f=torch.load(OUT/f"transfer/seed-{t.seed}.pt",map_location="cpu",weights_only=True)
    require(f["teacher"]==t.digest and f["seed"]==t.seed,"Forecast pairing")
    old=OldState()
    old.load_state_dict(states["old"])
    arms={}
    for arm in CANDIDATES:
        interaction=Interaction(arm)
        interaction.load_state_dict(states[arm])
        params=f["arms"][arm]["weights"]
        model=mlp(params["xm"].numel(),interaction.width)
        model.load_state_dict(params["model"])
        arms[arm]=(interaction.eval().requires_grad_(False),model.eval().requires_grad_(False),
                   {k:params[k] for k in ("xm","xs","mu","scale")})
    return old.eval().requires_grad_(False),states["norm"],arms


@torch.no_grad()
def predict(entry,models,start):
    """Public start only. Outputs are keyed by arm and use the same transport."""
    t=entry.teacher
    old,n,arms=models
    ws,wr,q,tip,g,nest=(v.expand(3,*v.shape) for v in
             (start.ws_pickup,start.wr_start,start.q_start,start.tip_start,start.carry_goal,start.nest_crop))
    u=torch.stack([command(k) for k in COMMANDS])
    z=t.base.encode_start(ws,wr,q,tip)
    base=t.base.rollout(z,u,g)
    transport=(base["logit_lift"].sigmoid()*base["logit_arr"].sigmoid()).flatten()
    c=entry.models["incumbent"].rollout(ws,wr,q,z,base["z_lift"],u,g)["c_arr_hat"]
    fixture=((t.head.fixture(nest)-n["vm"])/n["vs"]).clamp(-6,6)
    incumbent=t.head(c,nest)
    repaired=incumbent+old(((c-n["cm"])/n["cs"]).clamp(-6,6),fixture)
    scores={"keep":incumbent,"old":repaired}
    x,_=features(t,(ws,wr,q,tip,u,g))
    for arm,(interaction,model,params) in arms.items():
        h=model(((x-params["xm"])/params["xs"]).clamp(-6,6))*params["scale"]+params["mu"]
        scores[arm]=repaired+interaction.term(h,fixture)
    return {k:dict(choice=pick(v,transport),logits=v.tolist()) for k,v in scores.items()}


def issue(study,panel):
    schedule=study.plan()
    _,issued=study.choices(schedule)
    arms={s:endpoint(v.teacher) for s,v in panel.items()}
    result={}
    for j in schedule["scenes"]:
        sid=j["scene_id"]
        start=load_start(study.start(j),j["carry_goal_pose"],study.start(j))
        result[sid]={}
        for s,e in panel.items():
            scores=predict(e,arms[s],start)
            prev=issued["scenes"][sid]["seeds"][str(s)]
            require(scores["keep"]["logits"]==prev["incumbent"]["logits"] and
                    scores["keep"]["choice"]==prev["incumbent"]["choices"]["weighted"],"Rollback mismatch")
            for name in ("structured","direct","direct_aux"):
                scores[name]=dict(choice=prev[name]["choices"]["weighted"],logits=prev[name]["logits"])
            result[sid][str(s)]=scores
    return result


def join(study,scored):
    verify(study.out,{"closed.json":"96f3d381ef66180fd61184af6c22be7654a431bcd6a6aaa180f2d33479e46057"})
    verify(study.out,read(study.out/"evaluated.sha256.json"))
    rows=read(study.out/"results/rows.json")
    require(len(rows)==len(scored)==24,"Incomplete panel")
    incidents,comparisons=[],[]
    outcomes=defaultdict(dict)
    for j in rows:
        sid=j["scene_id"]
        labels=[x=="seated" for x in j["status"]]
        wins=[c for c,w in zip(COMMANDS,labels,strict=True) if w]
        outcomes[j["reset"]][j["body_mm"]]=wins
        for seed,scores in scored[sid].items():
            original=j["seeds"][seed]["incumbent"]
            observed=j["observed"][seed]
            require(observed["transport"]==original["transport"] and observed["commands_mm"]==list(COMMANDS),
                    "Transport or order changed")
            before=scores["keep"]["choice"]
            after=observed["choices"]["weighted"]
            kind=classify(labels,before,after)
            for i,c in enumerate(COMMANDS):
                incidents.append(dict(reset=j["reset"],scene=sid,seed=seed,body=j["body_mm"],command=c,
                    trial=j["branches"][str(c)],outcome=j["status"][i],before=before,observed=after,
                    diagnosis=kind,code_error=float(np.linalg.norm(np.subtract(original["code"][i],observed["code"][i]))),
                    observed_brier=(observed["seat"][i]-labels[i])**2,transport=observed["transport"][i]))
            for arm,v in scores.items():
                comparisons.append(dict(scene=sid,reset=j["reset"],seed=seed,arm=arm,choice=v["choice"],
                   seated=int(v["choice"] in wins),opportunity=int(bool(wins)),body=j["body_mm"]))
    require(len(outcomes)==12 and all(set(x)=={142,104} for x in outcomes.values()),"Reset incomplete")
    table("incidents.csv",incidents)
    table("offline-choices.csv",comparisons)
    summary={arm:[sum(r["seated"] for r in comparisons if r["arm"]==arm and r["seed"]==s)
             for s in ("0","1","2")] for arm in sorted({r["arm"] for r in comparisons})}
    kinds=[dict(Counter(r["diagnosis"] for r in incidents if r["command"]==12 and r["seed"]==s))
           for s in ("0","1","2")]
    return dict(unique_executions=len({r["trial"] for r in incidents}),incidents=kinds,choices=summary,
                reversed_blocks=[k for k,v in outcomes.items() if v[142]==[32] and v[104]==[12]])


def menu(oof):
    """Rank previously supported preparation contrasts only. No future trial access."""
    from .data import PILOT
    info=read(PILOT/"inventory.json")["records"]["nests"]
    groups=defaultdict(lambda:defaultdict(dict))
    for src in sorted({v["source"] for v in info.values() if v["split"]=="train"}):
        root=ROOT/"outputs"/src
        for sess in read(root/"audit/jobs.json"):
            for j in sess["jobs"]:
                tid=j["trial_id"]
                if tid not in info or info[tid]["split"]!="train":
                    continue
                cfg=(j["side"],j["lip_x_mm"],j.get("guide_abs_x_mm"),j.get("negative_guide_abs_mm"),
                     j.get("positive_guide_abs_mm"),j.get("grasp_z_m"))
                groups[(src,cfg)][sess["session_id"]][j["grasp_offset_mm"]]=tid
    rows=[]
    for (src,cfg),sessions in groups.items():
        for u,v in combinations(sorted({x for a in sessions.values() for x in a}),2):
            blocks=[(a[u],a[v]) for a in sessions.values() if u in a and v in a]
            if len(blocks)<2:
                continue
            models=("keep","old","old_plus",*CANDIDATES)
            contrast=np.array([[[expit(oof[s,m][i])-expit(oof[s,m][j]) for i,j in blocks]
                              for s in range(3)] for m in models]).mean(1)
            noise=float(np.var(contrast,axis=1,ddof=1).mean())
            disagreement=float(np.var(contrast.mean(1)))
            score=disagreement/((noise+.0001)*4)
            rows.append(dict(source=src,fixture=str(cfg),hold_a=u,hold_b=v,sessions=len(blocks),cost=4,
                             disagreement=disagreement,repeat_variance=noise,priority=score,
                             **{m:float(x.mean()) for m,x in zip(models,contrast,strict=True)}))
    require(rows,"No training-supported comparisons")
    rows.sort(key=lambda r:-r["priority"])
    table("menu.csv",rows)
    return rows[0]


def physical_support():
    """Use only registered qualification panels. Never reinterpret development starts as repeats."""
    tests=[]
    for cohort,label in ((Panel(),"design"),(Replication(),"replication")):
        verify(cohort.out,{"closed.json":PINS[label]})
        gate=read(cohort.out/"closed.json")["gate"]
        require(gate["passed"]==passes(gate["blocks"]),"Qualification drift")
        tests.append(gate["passed"])
    return any(tests)


def run():
    configure("cpu")
    verify(OUT,read(OUT/"transfer.json"))
    screen,oof=summarize()
    best=menu(oof)
    panel=load_panel()
    study=Alignment()
    issued=issue(study,panel)
    checked_save(OUT/"offline.json",(json.dumps(issued,sort_keys=True,allow_nan=False)+"\n").encode())
    panel_report=join(study,issued)
    for v in panel.values():
        v.assert_frozen()
    # The existing development panel cannot replace an independent qualification or confirmation.
    proposal=recommend(screen,coverage=physical_support(),avoidable=any(x.get("rescue",0)>0 for x in panel_report["incidents"]),
                       forecast_supported=all(x>y for x,y in zip(panel_report["choices"]["structured"],
                                                              panel_report["choices"]["keep"],strict=True)))
    outcome=dict(panel=panel_report,proposal=proposal,menu_top=best,rollback=read(OUT/"protocol.json")["parent"],
                 incumbent={s:v.teacher.provenance for s,v in panel.items()},offline=digest(OUT/"offline.json"),
                 placement=screen["shortlist"],new_physical_trials=0)
    checked_save(REPORT/"decision.json",(json.dumps(outcome,indent=2,sort_keys=True,allow_nan=False)+"\n").encode())
    print(panel_report,proposal,best)


if __name__=="__main__":
    run()
