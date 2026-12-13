"""Independent readback of membership, repeat histories and decision receipts."""
from collections import Counter
import csv
import json
import torch

from training.revision_discovery.data import checked_save
from training.revision_study.fit import named_hashes
from training.revision_stage2.predict import load_panel
from .fit import FIT, enc
from .repeat import ROOT, OUT, REPORT, ORIGINAL, SOURCES, COMMANDS, read, require, verify, digest, Stability
from .discovery import READERS, CONTROLS


def audit():
    study = Stability()
    study.choices(study.plan())
    verify(FIT,read(FIT/"fit.json"))
    verify(ROOT,read(FIT/"protocol.json")["sources"])
    verify(OUT,read(OUT/"evaluated.sha256.json"))
    verify(OUT/"logs",read(REPORT/"interruption.json")["logs"])
    logs = [read(p) for p in (OUT/"logs").glob("*.json")]
    for phase in ("capture","execute"):
        require(sorted(l["index"] for l in logs if l["phase"]==phase and l["returncode"]==0)
                ==list(range(22)), "Missing or repeated launches")
    completed = {p.parent.name for p in (OUT/"audit/attempts").glob("*/receipt.json")}
    expected = {tid for j in study.plan()["scenes"] for tid in j["branches"].values()}
    require(completed==expected and len(completed)==66, "Wrong trial accounting")
    summary = read(REPORT/"summary.json")
    protocol = read(FIT/"protocol.json")
    sessions = protocol["sessions"]
    require(len(set(protocol["placement"]))==356 and len(set(protocol["archive"]))==180
            and not completed.intersection(protocol["placement"]+protocol["archive"]), "Training membership")
    require(not (set(sessions[:260])&set(sessions[260:])), "Overlapping development session")
    panel = load_panel()
    parity = []
    for seed,entry in panel.items():
        path = FIT/f"seed-{seed}"
        require(protocol["teacher"][str(seed)]==entry.teacher.digest,"Wrong teacher")
        seen = Counter()
        for fold in (0,1,2,3,-1):
            record = read(path/("refit.json" if fold==-1 else f"fold-{fold}.json"))
            fit,held = record["fit"],record["held"]
            require(len(set(fit))==len(fit) and set(fit)<=set(range(260)) and
                    all(protocol["folds"][i]==fold for i in held) and
                    not {sessions[i] for i in fit}&{sessions[i] for i in held}, "Fold leakage")
            require(set(fit)==set(range(260))-set(held),"Training IDs differ")
            seen.update(held)
        require(seen==Counter(range(356)), "Validation overlap")
        obj = read(path/"objectives.json")
        require(obj["supported"]==103 and len(obj["weights"])==144, "Unsupported teacher supervision")
        torch.testing.assert_close(torch.tensor(obj["weights"]).mean(1),torch.ones(144))
        old = torch.load(enc.OUT/f"{seed}-dino_early.pt",map_location="cpu",weights_only=True)["weights"]
        new = torch.load(path/"objectives.pt",map_location="cpu",weights_only=True)["uniform"]
        parity.append(max((new[k]-old[k]).abs().max().item() for k in new))
        entry.assert_frozen()
    lock = read(OUT/"shadow-lock.json")
    verify(OUT,{"shadow-rankings.json":lock["rankings"],"shadow/fit.json":lock["fit"]})
    pred = read(OUT/"shadow-rankings.json")
    for key,bank in (("original",ORIGINAL),("repeated",OUT)):
        hits = {arm:[0,0,0] for arm in summary["choices"][key]}
        starts = read(bank/"results/summary.json")["starts"]
        for row in starts:
            for s,models in pred[row["scene_id"]].items():
                for mode,score in models.items():
                    values = score["scores"]
                    choice = COMMANDS[values.index(max(values))]
                    require(choice==score["choice"] and abs(score["risk"]+max(values)-1)<1e-6,"Mismatch")
                    hits[mode][int(s)] += int(choice in row["seated"])
        require(hits==summary["choices"][key],"Choice count mismatch")
    with (REPORT/"repeats.csv").open() as f:
        rows = list(csv.DictReader(f))
    stable = Counter()
    flips = 0
    for src in SOURCES:
        group = [r for r in rows if int(r["source"])==src]
        require(len(group)==2,"Missing repetition")
        if all(r["seated"]==r["original"] for r in group):
            stable[group[0]["original"]] += 1
        flips += sum(r["seated"] in ("12","32") and r["seated"]!=r["original"] for r in group)
    require(all(stable[k]==v for k,v in summary["gate"]["stable"].items()),"Incorrect stability")
    result = dict(complete_trials=len(completed),seeds=len(panel),conditions=len(SOURCES),reversals=flips,
                  uniform_max_parameter_delta=parity,stable=summary["gate"]["stable"],
                  prior_hash=digest(ORIGINAL/"closed.json"),repeats_hash=digest(OUT/"closed.json"),
                  model_seal=lock["fit"],ranking_seal=lock["rankings"])
    checked_save(REPORT/"verification.json",(json.dumps(result,indent=2,sort_keys=True)+"\n").encode())
    print(result)


if __name__=="__main__":
    audit()
