"""Frozen IO replication results. Join physical outcomes only after sensor replay."""
from collections import Counter
import csv
import io
import json
from statistics import fmean

import numpy as np
import torch
from training.fixture_b_zeroshot.common import load_local
from training.revision_discovery.data import checked_save
from training.revision_forecast.fit import Frozen,load_panel,_arrival,enc
from training.revision_sliding.audit import camera,no_files,replay_place
from training.revision_sliding.sensors import load
from training.revision_study.decide import rank
from .study import OUT,REPORT,N,LOCAL,Repeat,COMMANDS,verify,require,read,digest,event,decision


def save(name,rows):
    buf=io.StringIO()
    w=csv.DictWriter(buf,list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    checked_save(REPORT/(name+".csv"),buf.getvalue().encode())


def replay(tid):
    sensor=OUT/"audit/instrumentation"/tid
    trace=read(sensor/"trace.json")
    verify(sensor,trace["files"])
    if trace["place"] is None:
        return dict(steps=0,error=None)
    trial=OUT/"trials"/tid
    offset=load_local("io_visual_offset","outputs/mini-pilot-v2/held_offset.py").held_offset
    images=[camera(sensor/f"reset-{k}.png") for k in ("workspace","wrist")]
    lift=camera(trial/"lift-wrist.png")
    with np.load(sensor/"sensors.npz",allow_pickle=False) as a,np.load(trial/"encoders.npz",allow_pickle=False) as b:
        q0,history,targets,ql=a["q_reset"],a["q_place"],a["targets"],b["q_lift"]
    with no_files():
        loc,delta,actual,released=replay_place(*images,q0,lift,ql,offset,history)
    saved=trace["place"]
    require(np.array_equal(loc["nest_xy"],saved["nest_xy"]) and np.array_equal(loc["rack_axis"],saved["rack_axis"])
            and delta==saved["grasp_mm"] and np.array_equal(actual,targets)
            and released==saved["released"],"Controller mismatch")
    return dict(steps=len(actual),error=float(np.abs(actual-targets).max()))


def nearest(x,labels):
    """Mean credit over ties between nearest same and nearest opposite class."""
    require(len(x)==len(labels) and min(labels.count(0),labels.count(1))>=2,"Insufficient examples")
    d=torch.cdist(x.flatten(1).double(),x.flatten(1).double(),compute_mode="donot_use_mm_for_euclid_dist")
    items=[]
    for i,y in enumerate(labels):
        a,b=[min(float(d[i,j]) for j,v in enumerate(labels) if i!=j and v==k) for k in (y,1-y)]
        items.append(dict(same=a,other=b,credit=1. if a<b else .5 if a==b else 0.))
    return items


def inspect(rows,measured):
    candidates=[r for r in rows if r["cohort"]=="broad" and r["command"]==32 and r["released"]
                and r["status"] in ("seated","failed")]
    y=[int(r["status"]=="seated") for r in candidates]
    stats=dict(seated=sum(y),failed=y.count(0),recall={})
    if min(y.count(1),y.count(0))<2:
        return stats
    hands=[_arrival(OUT/"trials"/r["trial"]) for r in candidates]
    x=dict(wrist=torch.stack([h.wrist for h in hands]),finger=torch.stack([h.fingers for h in hands]))
    for seed in ("0","1","2"):
        x["code_"+seed]=torch.tensor([measured[r["trial"]][seed] for r in candidates])
    log=[]
    for name,values in x.items():
        matches=nearest(values,y)
        recall=[fmean(m["credit"] for m,label in zip(matches,y,strict=True) if label==k) for k in (0,1)]
        stats["recall"][name]=dict(miss=recall[0],seat=recall[1],balanced=fmean(recall))
        for item,m in zip(candidates,matches,strict=True):
            log.append(dict(reset=item["reset"],trial=item["trial"],feature=name,status=item["status"],**m))
    save("neighbors",log)
    return stats


def strict(checks):
    return (not checks["bottom_flush"] and not checks["footprint_fits"] and checks["stationary"]
            and checks["gripper_clear"] and checks["keyed_end_correct"])


def summarize(attempts,blocks,choices):
    output={}
    for tag,n in (("broad",N),("local",LOCAL)):
        group=[r for r in blocks if r["cohort"]==tag]
        hits=[r["reset"] for r in group if r["event"]]
        require(len(group)==n,"Wrong cohort")
        patterns=Counter(r["winners"] for r in group)
        counts={h:dict(Counter(r["status"] for r in attempts if r["cohort"]==tag and r["command"]==h))
                for h in COMMANDS}
        output[tag]=dict(events=hits,matching_signature=[r["reset"] for r in group if r["signature"]],
            winners=dict(patterns),counts=counts,models={})
        for arm in ("incumbent","aware","measured"):
            stats=[]
            for s in ("0","1","2"):
                rows=[r for r in choices if r["cohort"]==tag and r["arm"]==arm and r["seed"]==s]
                stats.append(dict(total=len(rows),picks32=sum(r["choice"]==32 for r in rows),
                       hits=sum(r["hit"] for r in rows),
                       event_picks32=sum(r["choice"]==32 and r["event"] for r in rows)))
            output[tag]["models"][arm]=stats
    return output


@torch.no_grad()
def run():
    enc.configure("cpu")
    st=Repeat()
    plan=st.plan()
    st.choices(plan)
    closed=read(OUT/"closed.json")
    verify(OUT,{"evaluated.sha256.json":closed["evaluation"]})
    verify(OUT,read(OUT/"evaluated.sha256.json"))
    jobs=sorted(read(OUT/"results/rows.json"),key=lambda j:j["reset"])
    require(decision(jobs)==closed["gate"],"Gate drift")
    require(digest(OUT/"issued.json")==read(OUT/"replayed.json")["hash"],"Wrong predictions")
    forecast=read(OUT/"issued.json")
    panel=load_panel()
    frozen={str(s):Frozen(e) for s,e in panel.items()}
    attempts,blocks,choices=[],[],[]
    measured={}
    for j in jobs:
        i=j["reset"]
        meta=dict(cohort="broad" if i<N else "local",reset=i+1 if i<N else i+1-N,scene=j["scene_id"])
        pred=forecast[j["scene_id"]]
        require(pred["panel"]==j["seeds"],"Incorrect pre-action predictions")
        obs=load(st.start(j))
        nest=obs.nest_crop.expand(3,-1,-1,-1)
        wins=[c for c,t in zip(COMMANDS,j["status"],strict=True) if t=="seated"]
        if j["observed"]:
            for cmd in COMMANDS:
                tid=j["branches"][str(cmd)]
                measured[tid]={s:record["code"][COMMANDS.index(cmd)] for s,record in j["observed"].items()}
        for seed,head in frozen.items():
            ref=pred["panel"][seed]["incumbent"]
            results=pred["panel"][seed]|pred["forecasts"][seed]
            if j["observed"]:
                obs_hand=j["observed"][seed]
                require(obs_hand["transport"]==ref["transport"],"Changed transport weights")
                score=head(torch.tensor(obs_hand["code"]),head.t.head.fixture(nest))
                results["measured"]=rank(COMMANDS,torch.tensor(ref["transport"]),score)
            for arm,score in results.items():
                choice=score["choices"]["weighted"]
                choices.append(dict(**meta,seed=seed,arm=arm,event=event(j),choice=choice,hit=int(choice in wins),
                    raw=score["choices"]["seat"],**{f"seat_{c}":v for c,v in zip(COMMANDS,score["seat"],strict=True)},
                    margin32_12=score["weighted"][2]-score["weighted"][1]))
        for cmd,ev,tr,status in zip(COMMANDS,j["outcomes"],j["traces"],j["status"],strict=True):
            tid=j["branches"][str(cmd)]
            proof=replay(tid)
            require(proof["steps"]==tr.get("total_commands",0) and ev["trial_id"]==tid,"Bad replay")
            verdict=read(OUT/"audit/trials"/tid/"ground-truth.json")["verdict"]
            require(verdict["status"]==status,"Terminal discrepancy")
            attempts.append(dict(**meta,trial=tid,command=cmd,arrived=ev["arrived"],released=tr.get("released",False),
                stop=tr.get("stop_type"),status=status,**proof,**verdict["checks"],
                spread_mm=verdict["bottom_height_spread_mm"]))
        blocks.append(dict(**meta,winners=" ".join(map(str,wins)) or "none",event=event(j),
            signature=event(j) and strict(attempts[-1]),released32=attempts[-1]["released"],
            **{f"status_{c}":v for c,v in zip(COMMANDS,j["status"],strict=True)}))
    for s,e in panel.items():
        frozen[str(s)].check()
        e.assert_frozen()
    require(len(attempts)==len({r["trial"] for r in attempts})==48,"Missing attempts")
    summary=summarize(attempts,blocks,choices)
    summary.update(repeatable=closed["gate"]["repeatable"],counts=closed["counts"],arrival=inspect(attempts,measured),
                   place_commands=sum(r["steps"] for r in attempts),max_error=max((r["error"] or 0) for r in attempts))
    for name,data in (("executions",attempts),("resets",blocks),("choices",choices)):
        save(name,data)
    checked_save(REPORT/"results.json",(json.dumps(summary,sort_keys=True,indent=2)+"\n").encode())
    print(summary)


if __name__=="__main__":
    run()
