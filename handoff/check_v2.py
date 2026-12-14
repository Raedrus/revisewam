"""Portable ReviseWAM 2.0.1 evidence audit. No Torch, simulator, or external access."""
import argparse
from collections import Counter
from pathlib import Path
from hashlib import sha256
import json
import zipfile

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/"reports/revision-v2-20261214"
SPEC="dd231b670262ce9c2dace978d174a3c88123c2f81ea96b22f1f7001b3f124486"
SIZES={"acquisition":373,"skill_controls":128,"judge_transfer":24,
       "archive":352,"interventions":54,"k0_choice":48}


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def hashed(p):
    h=sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def report(p):
    return read(REPORT/p)


def digests():
    listed=set()
    for line in (REPORT/"SHA256SUMS").read_text().splitlines():
        want,name=line.split("  ",1)
        p=(ROOT/name).resolve()
        require(ROOT in p.parents and name not in listed and hashed(p)==want,"Hash "+name)
        listed.add(name)
    require("handoff/check_v2.py" in listed and
            str((REPORT/"evidence.json").relative_to(ROOT)) in listed,"Incomplete release")
    print("Hashed components",len(listed))


def ledgers(names,local,deep):
    attempts={}
    log_actor=report("actor-selection.json")["bundle"]
    owners={}
    ancestors={}
    roles=Counter()
    faults={}
    if "interventions" in names:
        incident=report("interruption.json")
        recovery=report("recovery.json")
        faults={r["slot"]:r for r in incident["quarantined"]}
        require(incident["supervisor_exit"]==143 and len(faults)==2 and
                recovery["incident"]==hashed(REPORT/"interruption.json") and
                len(recovery["recovered"])==4 and set(recovery["recovered"])==set(incident["remaining"])
                and len(set(incident["sealed"])|set(faults)|set(incident["remaining"]))==54 and
                incident["program"]==hashed(ROOT/"training/revision_v2/quarantine.py"),
                "Incomplete interruption record")
    for name in names:
        log=report(f"ledgers/{name}.json")
        schedule=REPORT/f"ledgers/{name}-schedule.json"
        entries=read(schedule)["rows"]
        require(hashed(schedule)==log["enrollment"] and
                len(log["episodes"])==len(entries)==SIZES[name],"Enrollment "+name)
        for row,a in zip(entries,log["episodes"]):
            group=(a["group"],a["role"])
            jitter=tuple(row["jitter"])
            require(owners.setdefault(jitter,group)==group and ancestors.setdefault(group,jitter)==jitter,
                    "Physical ancestry overlap")
            slot=a["slot"]
            require(slot not in attempts and all(a[k]==row[k] for k in ("slot","group","role","layout","draw"))
                    and a["requested"]==row["goal"] and a["start"]<a["end"],"Wrong join "+slot)
            require(len(a["ticks"])==4 and min(a["ticks"])>=0 and sum(a["ticks"])>0,"Ticks "+slot)
            require(a["ticks"][3]==(45 if a["branch"]=="withdrawn" else 0),"Settlement "+slot)
            if a["role"].startswith("A_"):
                require((a["layout"],a["ticks"][2])==("tray",0),"A/B boundary")
            if a["role"].startswith("actor_") or a["role"].startswith(("A_","B_")):
                require(a["controller"] and a["source"]=="actor" and a["decisions"],"Controller "+slot)
            if name in ("archive","interventions","k0_choice"):
                require(a["controller"]==log_actor and a["source"]=="actor" and a["decisions"],
                        "World-model control mismatch "+slot)
            if slot in faults:
                failure=faults[slot]
                require(name=="interventions" and a["trial"] is None and a["measured"] is None and
                     a["branch"]==failure["status"]=="interrupted_before_carry" and
                     a["ticks"]==[failure["issued_grasp"],0,0,0] and
                     a["issued"]==failure["files"]["issued.bin"] and row["stage"]==1 and
                     a["incident"]==hashed(REPORT/"interruption.json"),"Fault hidden or retried")
                if local:
                    f=local/"slots"/slot
                    require({i.name for i in f.iterdir()}==set(failure["files"]),"New fault payload")
                    for k,v in failure["files"].items():
                        require(Path(k).name==k and hashed(f/k)==v,"Changed interrupted evidence")
            elif local:
                f=local/"slots"/slot
                require(hashed(f/"seal.json")==a["trial"],"Bad local receipt "+slot)
                d=read(f/"seal.json")
                for k,v in (("issued.bin","issued"),("policy.bin","decisions"),("motion.npz","measured"),
                            ("images.npz","rgb"),("sensors.mkv","native"),("outcome.json","terminal_stage")):
                    require(d.get(k)==a[v],"Mismatched artifact "+k)
                if deep:
                    for key,val in d.items():
                        require(Path(key).name==key and hashed(f/key)==val,"Changed payload "+slot+"/"+key)
            attempts[slot]=a
            roles[a["role"]]+=1
        misses=sum(a["slot"] in faults for a in entries)
        print(name,len(entries)-misses,"closed,",misses,"interrupted")
    require(set(faults)<=set(attempts),"Missing failed attempts")
    return attempts,roles,len(owners)


def grade(report_name,attempts):
    p=REPORT/report_name
    raw=read(p)
    independent=report("audit_only/"+report_name)
    require(independent["closed"]==hashed(p) and
            len(independent["rows"])==len(raw["rows"])==independent["attempts"],"Report mismatch")
    grades={}
    for row,v in zip(raw["rows"],independent["rows"]):
        sid=row["slot"]
        require(sid==v["slot"] and sid not in grades and attempts[sid]["trial"]==row["trial_seal"],
                "Crossed trial")
        require(v["success"]==(v["status"]=="seated"),"Endpoint status")
        require(not v["success"] or (v["checks"] and all(v["checks"].values()) and
                attempts[sid]["branch"]=="withdrawn"),"False completion")
        require(not v["unaided"] or v["success"] and attempts[sid]["source"]=="actor","Wrong authority")
        grades[sid]=v
    require(sum(v["success"] for v in grades.values())==independent["physically_seated"],"Pass count")
    return grades


def skills(attempts):
    p=report("parity.json")
    require(p["total_ticks"]==1835 and sum(r["targets"] for r in p["trials"])==16515,"Legacy parity")
    chosen=report("actor-selection.json")
    q=report("actor_qualify-0-6.json")
    graded=grade("actor_qualify-0-6.json",attempts)
    require(q["actor"]==chosen["bundle"] and len(q["rows"])==42 and
            all(attempts[r["slot"]]["controller"]==q["actor"] for r in q["rows"]),"Not the selected actor")
    counts=[sum(r[k] is True for r in q["rows"]) for k in ("lift","arrival","opening","task")]
    require(counts==[42,42,16,13] and sum(x["unaided"] for x in graded.values())==10,"Qualification totals")
    replay=report("replay-bc05-e34563c9660e722cbc5b.json")
    require({r["slot"] for r in replay["records"]}==set(graded) and
            sum(r["ticks"] for r in replay["records"])==22527 and
            all(r["seal"]==attempts[r["slot"]]["trial"] for r in replay["records"]),"Replay evidence")
    require(replay["forbidden_import"]=="blocked" and report("first-command.json")["passed"],"Isolation")
    for file in ("actor_rollin_fit-0-4.json","actor_rollin_fit-4-8.json","actor_rollin_fit-8-12.json",
                 "actor_valid-0-4.json","actor_valid-4-8.json"):
        grade(file,attempts)
    controls=report("skill-controls.json")
    g=grade("skill-controls.json",attempts)
    arms=report("audit_only/skill-comparison.json")["arms"]
    for k,s in arms.items():
        actual=[g[x["slot"]]["success"] for x in controls["rows"] if x["arm"]==k]
        require(len(actual)==16 and sum(actual)==s["physical"],"Control "+k)
    print("Qualification 10/42 physical, 13/42 visual. Selected controls",arms["selected"]["physical"],"/16")
    transfer=report("judge-transfer.json")
    exit=report("probe-exit.json")
    require(not transfer["passed"] and exit["closed"]==hashed(REPORT/"judge-transfer.json") and
            exit["action"]["attempts"]==exit["hand"]["attempts"]==0 and
            not exit["wider"] and not exit["extra"] and exit["eligible_k0"],"Unauthorized probe exit")
    print("Support feedback failed. Both development probes inconclusive. K0 only.")
    for p in REPORT.glob("*.mp4"):
        meta=read(p.with_suffix(".json"))
        a=attempts[meta["slot"]]
        require(hashed(p)==meta["sha256"] and a["controller"]==meta["model"] and
                a["issued"]==meta["executed"] and a["trial"]==meta["seal"],"Video provenance")
    package=REPORT/"sensor-policies.zip"
    require(hashed(package)==report("sensor-policies.json")["sha256"],"Policy package")
    with zipfile.ZipFile(package) as f:
        manifest=json.loads(f.read("manifest.json"))
        require(set(f.namelist())==set(manifest)|{"manifest.json"},"Additional policy files")
        for key,h in manifest.items():
            require(sha256(f.read(key)).hexdigest()==h,"Policy archive "+key)
            require(Path(key).name not in {"demonstrator.py","rack_skills.py","evaluate.py","scene.py"},
                    "Unexpected policy dependency")


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--run-dir",type=Path)
    cli.add_argument("--deep",action="store_true")
    cli.add_argument("--partial",action="store_true",help="Verify closed skill ledgers only")
    args=cli.parse_args()
    require(not args.deep or args.run_dir,"Deep audit needs raw directory")
    require(hashed(ROOT/"REVISEWAM_2_0_ARCHITECTURE_DESIGN.md")==SPEC,"Architecture changed")
    if not args.partial:
        digests()
    names=list(SIZES)[:3] if args.partial else list(SIZES)
    attempts,roles,parents=ledgers(names,args.run_dir,args.deep)
    skills(attempts)
    if args.partial:
        print("Closed skill checks only. No model result inferred.")
        return
    e=report("evidence.json")
    require(e["roles"]==dict(roles) and e["attempts"]==len(attempts) and
            e["reset_parents"]==parents and e["fully_sealed"]==len(attempts)-2 and
            set(e["interrupted"])=={k for k,v in attempts.items() if v["trial"] is None} and
            e["measured_transitions"]==sum(sum(v["ticks"]) for v in attempts.values() if v["trial"]) and
            e["interrupted_issues"]==sum(sum(v["ticks"]) for v in attempts.values() if not v["trial"]),
            "Experiment total")
    require(not any(k.startswith(("confirm","repair_verify")) for k in roles),"Unexpected reserved data")
    truth=grade("choice.json",attempts)
    from v2_checks import audit
    audit(ROOT,report,attempts,args.run_dir,args.deep)
    panels=report("choice.json")["panels"]
    result=report("audit_only/choice-analysis.json")
    require(len(panels)==16 and len(truth)==48,"Choice counts")
    for name,v in (result["metrics"] or {}).items():
        aligned=[p for p in panels if p["draw"] in result["matched_draws"]]
        n=sum(truth[p["slots"][p["indices"][name]]]["unaided"] for p in aligned)
        require(n==v["success"] and v["n"]==len(aligned),"Physical selection "+name)
    print("Record integrity verified.",len(attempts),"attempts.",parents,"reset groups.")
    print("No new-target or autonomous-repair confirmation is certified by this audit.")


if __name__=="__main__":
    main()
