"""Recompute development analysis from compact receipts using only the standard library."""
from hashlib import sha256
import gzip
import json
import math
from pathlib import Path
from statistics import mean
import zipfile


def digest(content):
    return sha256(content).hexdigest()


def hashed(path):
    h=sha256()
    with path.open("rb") as stream:
        for data in iter(lambda:stream.read(2**20),b""):
            h.update(data)
    return h.hexdigest()


def require(ok,message):
    if not ok:
        raise ValueError(message)


def encode(x):
    return json.dumps(x,sort_keys=True,allow_nan=False,separators=(",",":")).encode()


def flatten(x):
    if type(x) is str:
        yield x
    elif isinstance(x,dict):
        for v in x.values():
            yield from flatten(v)
    else:
        for v in x:
            yield from flatten(v)


def memory(record,sessions):
    prior=set(record["prior"])
    practice=set(record["practice"])
    require(prior=={k for k,a in sessions.items() if a["role"]=="A_fit" and a["draw"]<8}
        and practice=={k for k,a in sessions.items() if a["role"]=="A_fit" and a["draw"] in (8,9)},
        "Prior/practice role mismatch")
    for stage,items in (("A_fit",record["donors"]),("A_valid",record["validation_donors"])):
        require(set(items)=={k for k,a in sessions.items() if a["role"]==stage and
                (stage=="A_valid" or a["draw"]>=10)},"Missing context query")
        for key,bank in items.items():
            q=sessions[key]
            for j in flatten(bank):
                require(j in practice and sessions[j]["end"]<q["start"] and
                        sessions[j]["group"]!=q["group"],"Later or related support")


def audit(root,report,attempts,raw,deep):
    folder=root/"reports/revision-v2-20261214"
    data=report("model-summary.json")
    metrics=report("held-out.json")
    arch=report("archive-summary.json")
    effect=report("action-effects.json")
    schedule=report("ledgers/k0_choice-schedule.json")
    seeds=schedule["description"]["seeds"]
    require(data["plan"]==hashed(root/"plans/revision-v2-archive.json") and
           data["campaign"]==digest(encode(data["identity"])),"Study registration")
    require(arch["archive"]==effect["archive"]==hashed(folder/"ledgers/archive-schedule.json") and
            effect["registry"]==hashed(folder/"ledgers/interventions-schedule.json"),"World model registry")
    require(seeds==[17,29,53] and set(map(str,seeds))==set(metrics)==set(data["seeds"])==set(effect["seeds"]),
            "Omitted model seed")
    require(effect["attempts"]==54 and sum(a["role"]=="dynamics_intervene" for a in attempts.values())==54,
            "Incomplete perturbations")
    require(effect["sealed"]==52 and set(effect["missing"])==
            {k for k,r in attempts.items() if r["trial"] is None} and
            len(report("intervention-inputs.json")["observations"])==52,"Missing fault labels")
    for k,role in data["roles"].items():
        require({i for i,a in attempts.items() if a["role"]==k}==set(role["keys"]) and
                role["input"]==arch["splits"][k]["digest"],"Training role or digest mismatch")
    signatures=[]
    for seed in map(str,seeds):
        m=data["seeds"][seed]
        core=m["core"]
        cp=report("compact-"+seed+".json")
        signs=core["signature"]
        signatures.append(signs)
        require(cp["compact"]==core["payload"] and core["meta"]["campaign"]==data["campaign"]
             and core["actor"]==schedule["description"]["actor"] and
             signs==cp["weights"]==metrics[seed]["model"]==effect["seeds"][seed]["model"],
             "Inconsistent model chain")
        require(len(m["models"])==12 and core["meta"]["history"]==digest(encode(m["history"])),
                "Missing controls or training history")
        for name,x in m["history"].items():
            if name.endswith("forecast"):
                memory(x,attempts)
        for j in range(3):
            step=m["step"][str(j)]
            src="A_" if j<2 else "B_old_"
            for k,role in (("train","fit"),("valid","valid")):
                require(step[k]==arch["splits"][src+role]["transitions"][j]["commands"],"Training count")
            rows=[r for r in effect["seeds"][seed]["rows"] if r["stage"]==j]
            summary=effect["seeds"][seed]["summary"][str(j)]
            ok=[r for r in rows if r["status"]=="ok"]
            require(sum(r["status"]=="infrastructure_fault" for r in rows)==(3 if j==1 else 0),
                    "Missing intervention pairing")
            require(len(rows)==12 and summary["eligible_pairs"]==len(ok) and
                    summary["groups"]==len({r["draw"] for r in ok}),"Action evidence count")
            if ok:
                for control in ("action","blind","persistence"):
                    require(math.isclose(mean(a[control]["joint_mrad"] for a in ok),
                               summary[control]["joint_mrad"]),"Command effect")
        if raw:
            for k,f in (("k0","original"),("k0-compact","compact")):
                directory=raw/k/seed
                require(json.loads((directory/"core.json").read_text())["payload"]==cp[f],"Local weights")
                if deep or k=="k0-compact":
                    require(hashed(directory/"core.pt")==cp[f],"Invalid trained payload")
            if deep:
                for k,w in m["models"].items():
                    require(hashed(raw/"k0"/seed/(k+".pt"))==w["file"],"Changed intermediate")
    replay=report("planner-replay.json")
    actual=report("execution-replay.json")
    selected={k:a for k,a in attempts.items() if a["role"]=="select"}
    require(actual["choice"]==hashed(folder/"choice.json") and actual["actor"]==schedule["description"]["actor"]
        and {v["slot"] for v in actual["attempts"]}==set(selected) and
        actual["attempted"]==len(actual["attempts"])==48,"Incomplete motor replay")
    for item in actual["attempts"]:
        row=selected[item["slot"]]
        require(row["trial"]==item["seal"] and row["ticks"][3]==item["hold"] and
                row["ticks"][:3]==[s[0] for s in item["stages"]] and
                all(s[2:]==[0.0,0.0] for s in item["stages"]),"Motor replay mismatch")
    require(actual["replayed"]==sum(sum(a["ticks"][:3]) for a in selected.values()) and
            actual["holds"]==sum(a["ticks"][3] for a in selected.values()),"Wrong motor totals")
    trace=folder/"pre-contact.json.gz"
    require(replay["decision_trace"]==hashed(trace) and replay["choice"]==hashed(folder/"choice.json"),
            "Planner replay binding")
    decisions=json.loads(gzip.decompress(trace.read_bytes()))
    panels={r["decision"]:r for r in report("choice.json")["panels"]}
    require(len(decisions)==len(panels)==replay["decisions"]==16 and {x["decision"] for x in decisions}==set(panels),
            "All decision panels required")
    for row in decisions:
        key=row.pop("decision")
        first=row.pop("first")
        r=panels[key]
        require(digest(encode(row))==key and first in r["slots"] and row["models"]==signatures and
            attempts[first]["start"]<=row["issued"]<min(attempts[k]["end"] for k in r["slots"]),
            "Unverified pre-contact record")
        require([attempts[k]["requested"] for k in r["slots"]]==row["goals"],"Wrong menu")
        require(set(r["indices"])==set(row["decisions"]) and len(r["indices"])==13,"Missing comparator")
        for name,arm in row["decisions"].items():
            require(arm["index"]==r["indices"][name],"Choice changed")
            if name.startswith("constant_"):
                require(arm["index"]==int(name.split("_")[-1]),"Invalid fixed choice")
                continue
            scores=arm["per_seed"]
            require(len(scores)==3 and all(len(v)==3 for v in scores),"Incomplete ensemble")
            p=[sum(v)/3 for v in zip(*scores)]
            require(all(math.isclose(i,j,abs_tol=1e-13) for i,j in zip(p,r["scores"][name])) and
                 p.index(max(p))==arm["index"] and min(p)>=0 and max(p)<=1,"Invalid score")
        allowed={k for k,a in attempts.items() if a["role"]=="A_fit" and a["draw"] in (8,9)
                 and a["end"]<schedule["description"]["cutoff"]}
        require(set(flatten(row["support"]))<=allowed,"Planner support leak")
        without_time={k:v for k,v in row.items() if k not in ("inference_ns","issued","request_ns")}
        require(digest(encode(without_time))==replay["packets"][first]["output"],"Replay payload")
    if raw:
        package=raw/"portable/k0-planner.zip"
        require(hashed(package)==replay["sha256"],"Planning package")
        with zipfile.ZipFile(package) as f:
            files=json.loads(f.read("manifest.json"))
            require(set(f.namelist())==set(files)|{"manifest.json"},"Unexpected package member")
            for key,sha in files.items():
                require(Path(key).name not in ("scene.py","grade.py","evaluate.py","visual_judge.py",
                    "demonstrator.py","rack_skills.py") and digest(f.read(key))==sha,"Unsafe replay package")
    for i in range(3):
        w=report("window-audit-"+str(i)+".json")
        require(w["registered_planning_result"] is False and w["role"]==("A_valid" if i<2 else "B_old_valid"),
                "Diagnostic misrepresented")
        for seed,s in w["seeds"].items():
            require(s["action"]==data["seeds"][seed]["models"][f"step{i}"]["weights"] and
                  s["blind"]==data["seeds"][seed]["models"][f"blind{i}"]["weights"],"Diagnostic weights")
            for name,records in s["modes"].items():
                a,b,c=records["all"]
                require(w["usable"]==a["eligible"]>=a["matches"]>=b["eligible"]>=b["matches"]
                         >=c["eligible"]>=c["matches"],"Invalid prediction coverage")
                require(all(sum(z[j]["matches"] for z in records["by_group"].values())==r["matches"]
                    for j,r in enumerate(records["all"])),"Incorrect group totals")
    print("Three seed bundles, chronological memory, 54 interventions and 16 sealed choices verified.")
