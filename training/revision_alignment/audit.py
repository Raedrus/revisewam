"""Post-closure evaluation of alignment, observed-grip readouts and fixed-crop ranks."""
import csv
import io
import json
from itertools import product
from unittest.mock import patch

import cv2
import numpy as np
import torch
from scipy.stats import spearmanr

from training.revision_arrival.audit import sensors, save, STUDIES, load_panel
from training.revision_arrival.metrics import assess, concordance, distance
from training.revision_study.registry import SEEDS
from .study import Alignment, COMMANDS, PRIMARY, ROOT, arrival, read, verify, require

REPORT = ROOT/"reports/revision-alignment-20261212"


def table(name,rows):
    buf=io.StringIO()
    writer=csv.DictWriter(buf,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    save(REPORT/(name+".csv"),buf.getvalue().encode())


def distinct(edges):
    """Maximum number of reset-disjoint success/failure pairs, via augmenting paths."""
    options={}
    for i,j in edges:
        options.setdefault(i,[]).append(j)
    matches={}
    def augment(i,seen):
        for j in options[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in matches or augment(matches[j],seen):
                matches[j]=i
                return True
        return False
    for i in options:
        augment(i,set())
    return sorted((v,k) for k,v in matches.items())


def contrast(a,b):
    dx=abs(a["dx_mm"]-b["dx_mm"])
    dp=abs(a["pitch_deg"]-b["pitch_deg"])
    return dict(delta_x_mm=dx,delta_pitch_deg=dp,tilt_contrast=dx<=.25 and dp>=.35,
                x_contrast=dp<=.15 and dx>=.65)


def rank(values,success):
    rate=concordance(values,success)
    n=sum(success)*(len(success)-sum(success))
    return round(n*rate,1) if rate is not None else None


def collect(study,records,rows):
    out=study.out
    gate=read(out/"closed.json")["gate"]
    reference={r["trial"]:r for r in gate["records"]}
    results,choices=[],[]
    for j in sorted(rows,key=lambda v:(-v["body_mm"],v["reset"])):
        sid=j["scene_id"]
        wins=[c for c,y in zip(COMMANDS,j["status"],strict=True) if y=="seated"]
        for s in SEEDS:
            for arm,scores in list(j["seeds"][str(s)].items())+[("observed",j["observed"].get(str(s)))]:
                if scores is None:
                    continue
                choice=scores["choices"]["weighted"]
                choices.append(dict(body=j["body_mm"],reset=j["reset"],scene=sid,seed=s,arm=arm,
                               choice=choice,seated=choice in wins,winners=" ".join(map(str,wins))))
        for i,c in enumerate(COMMANDS):
            tid=j["branches"][str(c)]
            rec=records[tid]
            row=reference[tid].copy()
            trace=j["traces"][i]
            require((row["command"],row["body"],row["reset"])==(c,j["body_mm"],j["reset"]),"Bad join")
            require(all(row[k]==x for k,x in arrival(out,tid).items()),"Pose mismatch")
            gt=read(out/"audit/trials"/tid/"ground-truth.json")["verdict"]
            require(row["seated"]==gt["success"] and row["released"]==bool(trace.get("released")),"Grade mismatch")
            row.update(scene=sid,order=j["order"].index(c)+1,spread_mm=gt["bottom_height_spread_mm"],
                failed_checks=" ".join(k for k,v in gt["checks"].items() if not v),
                n_place=trace.get("total_commands",0),error=trace.get("max_command_abs_error"),
                reset_x=j["reset_jitter"][0],reset_y=j["reset_jitter"][1],reset_yaw=j["reset_jitter"][2])
            for s in SEEDS:
                feature=rec["features"][f"R_{s}"].tolist()
                if j["observed"]:
                    old=j["observed"][str(s)]
                    require(old["code"][i]==feature and old["logits"][i]==rec["logits"][s],"Changed inference")
                row[f"score_{s}"]=torch.tensor(rec["logits"][s]).sigmoid().item()
                for k,x in enumerate(feature):
                    row[f"R{s}_{k}"]=x
            results.append(row)
    require(len(results)==len(records)==len(reference)==72,"Incomplete cohort")
    table("trials",results)
    table("choices",choices)
    return results


@torch.no_grad()
def common(panel,records,group,subset,s):
    """Keep original batch of three commands to exclude numerical changes from batch size."""
    t=panel[s].teacher
    sources={r["reset"]:records[r["trial"]]["nest"] for r in group}
    matrix=[]
    for k,nest in sources.items():
        scores=[]
        for r in subset:
            codes=records[r["trial"]]["bank"][s]
            score=t.head(codes,nest.expand(3,-1,-1,-1))[COMMANDS.index(r["command"])].item()
            if k==r["reset"]:
                require(score==records[r["trial"]]["logits"][s],"Matched nest replay failed")
            scores.append(score)
        matrix.append(scores)
    return matrix


def analyze(panel,records,rows):
    alignment,comparisons,summaries,crop_rows=[],[],[],[]
    for body,c in PRIMARY.items():
        group=[v for v in rows if v["body"]==body and v["command"]==c]
        require(len(group)==len({r["reset"] for r in group})==12,"Duplicate reset")
        for scope in ("all","released"):
            selected=[r for r in group if r["arrived"] and (scope=="all" or r["released"])]
            meta=dict(body=body,command=c,scope=scope)
            wins=[v["seated"] for v in selected]
            pos=[v for v in selected if v["seated"]]
            neg=[v for v in selected if not v["seated"]]
            pairs=[dict(**meta,win=a["reset"],miss=b["reset"],**contrast(a,b)) for a,b in product(pos,neg)]
            comparisons.extend(pairs)
            x=[v["dx_mm"] for v in selected]
            p=[v["pitch_deg"] for v in selected]
            summary=meta|dict(n=len(wins),seated=sum(wins),pairs=len(pairs),repeated=min(len(pos),len(neg))>=2,
                pitch_correct=rank(-np.abs(p),wins),x_correct=rank(-np.abs(x),wins),
                rho=float(spearmanr(x,p).statistic) if len(wins)>1 and np.ptp(p) and np.ptp(x) else None)
            for axis in ("tilt","x"):
                edges=[(v["win"],v["miss"]) for v in pairs if v[axis+"_contrast"]]
                summary[axis+"_matches"]=len(edges)
                summary[axis+"_disjoint"]=distinct(edges)
            summary["seeds"]=[]
            summaries.append(summary)
            if len(selected)<2:
                continue
            features=[records[x["trial"]]["features"] for x in selected]
            for key in features[0]:
                d=distance([f[key] for f in features])
                for target,values in [("pitch_deg",p),("dx_mm",x)]:
                    metrics,_=assess(d,[v["reset"] for v in selected],values,"leave_reset")
                    alignment.append(meta|dict(feature=key,target=target,**metrics))
            for s in SEEDS:
                logits=[records[r["trial"]]["logits"][s] for r in selected]
                fixed=common(panel,records,group,selected,s)
                ranks=[rank(y,wins) for y in fixed]
                for donor,y,value in zip(group,fixed,ranks,strict=True):
                    for trial,z in zip(selected,y,strict=True):
                        crop_rows.append(meta|dict(seed=s,crop_reset=donor["reset"],grip_reset=trial["reset"],
                                            logit=z,original=records[trial["trial"]]["logits"][s],correct=value))
                scores=[r[f"score_{s}"] for r in selected]
                summary["seeds"].append(dict(seed=s,correct=rank(logits,wins),fixed=ranks,
                                             low=min(scores),high=max(scores)))
    if comparisons:
        table("pairs",comparisons)
    table("common-nest",crop_rows)
    table("alignment",alignment)
    save(REPORT/"results.json",(json.dumps(summaries,sort_keys=True,indent=2,allow_nan=False)+"\n").encode())
    for row in summaries:
        print(row)


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    study=Alignment()
    out=study.out
    plan=study.plan()
    study.choices(plan)
    verify(out,{"evaluated.sha256.json":read(out/"closed.json")["evaluation"]})
    verify(out,read(out/"evaluated.sha256.json"))
    panel=load_panel()
    items=[(study.name,j["scene_id"]) for j in plan["scenes"]]
    with patch.dict(STUDIES,{study.name:study}):
        records=sensors(panel,items)
    for j in plan["scenes"]:
        trials=[records[j["branches"][str(c)]] for c in COMMANDS]
        codes={s:torch.tensor(np.stack([r["features"][f"R_{s}"] for r in trials])) for s in SEEDS}
        for rec in trials:
            rec["bank"]=codes
    rows=collect(study,records,read(out/"results/rows.json"))
    analyze(panel,records,rows)
    for m in panel.values():
        m.assert_frozen()


if __name__=="__main__":
    main()
