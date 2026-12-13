"""Post-seal development evaluation. Only this layer joins outcomes to new rankings."""
import csv
from io import StringIO
import json
from statistics import fmean
from collections import Counter
import torch
from training.revision_discovery.data import checked_save
from .repeat import OUT, ORIGINAL, REPORT, SOURCES, COMMANDS, require, verify, read, digest, assess
from .fit import FIT, BASE
from .branches import attribution
from .discovery import ARMS, READERS


def csv_file(name, rows):
    buf = StringIO()
    writer = csv.DictWriter(buf,list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    checked_save(REPORT/name,buf.getvalue().encode())


def verified(bank):
    closed = read(bank/"closed.json")
    verify(bank,{"evaluated.sha256.json":closed["evaluation"]})
    verify(bank,read(bank/"evaluated.sha256.json"))
    return read(bank/"results/rows.json")


def incidents(jobs):
    rows, stats = [], []
    for seed in ("0","1","2"):
        predicted = [j["seeds"][seed]["incumbent"] for j in jobs]
        actual = [j["observed"][seed] for j in jobs]
        require(all(a["transport"]==b["transport"] for a,b in zip(predicted,actual,strict=True)),
                "Transport changed")
        def col(data,key):
            return torch.tensor([r[key] for r in data])
        labels = torch.tensor([[float(y=="seated") for y in j["status"]] for j in jobs])
        r = attribution(col(predicted,"code"),col(actual,"code"),col(predicted,"transport"),
                        col(predicted,"logits"),col(actual,"logits"),labels)
        stats.append(dict(rescue=int((r["effect"]>0).sum()),harm=int((r["effect"]<0).sum()),
                          changed=int((r["first"]!=r["substitution"]).sum())))
        for i,j in enumerate(jobs):
            for k,c in enumerate(COMMANDS):
                rows.append(dict(source=SOURCES[j["reset"]],replica=j["replica"],seed=seed,
                    trial=j["branches"][str(c)],command=c,status=j["status"][k],
                    before=int(r["first"][i]),observed_only=int(r["substitution"][i]),
                    effect=int(r["effect"][i]),opportunity=int(r["opportunity"][i]),
                    code_error=float(r["forecast_error"][i,k]),brier=float(r["observed_brier"][i,k]),
                    margin=float(r["margin"][i]),measured_margin=float(r["measured_margin"][i])))
    csv_file("incidents.csv",rows)
    return stats


def evaluate_risk():
    jobs = verified(BASE/"development")
    y = {j["scene_id"]:int("seated" not in j["status"]) for j in jobs}
    items = []
    for seed in range(3):
        dev = read(FIT/f"seed-{seed}/risk.json")["development"]
        require(len(dev)==len(y)==6 and {v["scene"] for v in dev}==set(y),"Missing risk records")
        items.append({arm:fmean((v[arm]-y[v["scene"]])**2 for v in dev) for arm in ("fixed","learned")})
    return dict(no_winner=sum(y.values()),menus=len(y),brier=items)


def evaluate_ranks(pred, bank, name, choices):
    stats = {}
    for j in bank:
        sid = j["scene_id"]
        wins = [c for c,y in zip(COMMANDS,j["status"],strict=True) if y=="seated"]
        for seed,modes in pred[sid].items():
            for arm,a in modes.items():
                stats.setdefault(arm,[0,0,0])[int(seed)] += int(a["choice"] in wins)
                choices.append(dict(cohort=name,scene=sid,seed=seed,method=arm,choice=a["choice"],
                                    seats=int(a["choice"] in wins),available=int(bool(wins))))
    return stats


def run():
    lock = read(OUT/"shadow-lock.json")
    verify(OUT,{"shadow-rankings.json":lock["rankings"],"shadow/fit.json":lock["fit"]})
    verify(FIT,read(FIT/"fit.json"))
    screen = read(FIT/"screen.json")
    pred = read(OUT/"shadow-rankings.json")
    new = sorted(verified(OUT),key=lambda j:(j["reset"],j["replica"]))
    old = sorted(verified(ORIGINAL),key=lambda j:j["reset"])
    gate = assess(OUT,new)
    require(gate==read(OUT/"closed.json")["gate"], "Gate mismatch")
    require(len(pred)==len(old)+len(new)==46,"Incomplete replay")
    repeat_rows = []
    for j in new:
        source = SOURCES[j["reset"]]
        orig = old[source-1]
        require(orig["reset_jitter"]==j["reset_jitter"], "Wrong condition")
        def view(k):
            a,b = [bank/"starts"/job["scene_id"]/f"start-{k}.png" for bank,job in ((ORIGINAL,orig),(OUT,j))]
            return digest(a)==digest(b)
        repeat_rows.append(dict(source=source,replica=j["replica"],original=gate["blocks"][j["reset"]]["original"],
            seated=" ".join(str(c) for c,y in zip(COMMANDS,j["status"]) if y=="seated") or "none",
            order=" ".join(map(str,j["order"])),same_order=orig["order"]==j["order"],
            same_workspace=view("workspace"),same_wrist=view("wrist"),scene=j["scene_id"]))
    csv_file("repeats.csv",repeat_rows)
    choices = []
    hits = {k:evaluate_ranks(pred,b,k,choices) for k,b in (("original",old),("repeated",new))}
    csv_file("choices.csv",choices)
    placement = {arm:{split:fmean(item[split][arm] for item in screen["placement"])
                     for split in ("folds","development")} for arm in ARMS}
    transfer = {k:fmean(t[k]["gain"] for t in screen["transfer"]) for k in READERS}
    objectives = {k:fmean(t[k] for t in screen["objectives"]) for k in screen["objectives"][0]}
    result = dict(gate=gate, repeat_counts=dict(Counter(r["seated"] for r in repeat_rows)),
                  same_order=sum(r["same_order"] for r in repeat_rows),
                  both_views_identical=sum(r["same_workspace"] and r["same_wrist"] for r in repeat_rows),
                  placement=placement,transfer_gain=transfer,archive_mse=objectives,choices=hits,
                  substitution=incidents(new),risk=evaluate_risk(),decision=screen["decision"])
    checked_save(REPORT/"summary.json",(json.dumps(result,sort_keys=True,indent=2)+"\n").encode())
    print(json.dumps({k:v for k,v in result.items() if k!="gate"},indent=2))


if __name__=="__main__":
    run()
