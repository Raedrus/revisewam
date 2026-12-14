"""Read-only companion to check_v21.py. No simulator or grade access before closed reports."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean

ROOT=Path(__file__).resolve().parents[1]
R=ROOT/"reports/revision-v21-20261214"
OUT=ROOT/"outputs/revision-v21-20261214"
STORE=OUT/"inspector/matched"


def need(cond,why):
    if not cond:
        raise ValueError(why)


def load(path):
    return json.loads(path.read_bytes())


def report(key):
    return load(R/(key+".json"))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def bound(parent,key,name):
    need(parent[key]==sha(R/(name+".json")),"Changed "+name)


def raw(folder,seal):
    need(sha(folder/"seal.json")==seal,"Detached record")
    for key,h in load(folder/"seal.json").items():
        need(Path(key).name==key and sha(folder/key)==h,"Changed file "+str(folder/key))


def source_checks(local):
    checked=skipped=0
    for p in sorted(R.glob("*-authority.json")):
        for k,h in load(p)["sources"].items():
            f=ROOT/k
            need(ROOT in f.resolve().parents,"Foreign path")
            if not local and k.startswith("outputs/") and not f.exists():
                skipped+=1
                continue
            need(sha(f)==h,"Changed "+k)
            checked+=1
    return checked,skipped


def assignments():
    rows=[]
    cols=("place-schedule","review-assignments","handoff-assignments","qualification-assignments",
          "motion-assignments","contrast-assignments","inspector-matched-assignments","foreground-assignments",
          "height-assignments","carry-assignments","boundary-assignments","transfer-assignments")
    for k in cols:
        rows+=report(k)["rows"]
    groups={}
    resets={}
    for r in rows:
        for parents,key in ((groups,r["group"]),(resets,tuple(r["jitter"]))):
            need(parents.setdefault(key,r["role"])==r["role"],"Cross-role siblings")
        need(r["role"] not in ("M5","confirm"),"No confirmation")
    need(len(rows)==len({r["slot"] for r in rows}),"Duplicate slot")
    return {r["slot"]:r for r in rows}


def capture_inventory(table):
    """Enumerate local starts and checksums, without reading any simulator grades."""
    paths=("slots","review/pairs","motion_probe/slots","carry/practice","inspector/matched/pairs",
           "foreground/slots","handoff/slots","boundary/pairs")
    authorities={sha(p):p.name for p in R.glob("*-authority.json")}
    incident=report("rollin-interruption")["interrupted"]
    channels={"review":["settled-comparison.png","settled-workspace.png"],
              "carry":["lift-wrist.png","arrival-wrist.png"]}
    out={}
    for d in paths:
        for path in (OUT/d).glob("*/started.json"):
            s=load(path)
            i=s["slot"]
            need(i==path.parent.name and i in table and i not in out and table[i]["role"]==s["role"]
                 and s["authority"] in authorities,"Unexpected start "+i)
            seal=path.parent/"seal.json"
            record=dict(role=s["role"],group=table[i]["group"],authority=authorities[s["authority"]],
                        started_ns=s["started_ns"],seal=None,images={})
            out[i]=record
            if i==incident["slot"]:
                need(not seal.exists() and sha(path)==incident["files"]["started.json"],"Interrupted case reused")
                continue
            files=load(seal)
            need(sha(path)==files["started.json"],"Changed slot identity")
            record["seal"]=sha(seal)
            for name,keys in channels.items():
                if all(k in files for k in keys):
                    record["images"][name]=[files[k] for k in keys]
    return out


def check_inventory(table,records):
    delayed=(R/"transfer-deferred.json").exists()
    active={i for i,r in table.items() if not (delayed and r["role"]=="carry_transfer")}
    need(set(records)==active,"Missing or unassigned start")
    incident=report("rollin-interruption")["interrupted"]
    authorities={p.name for p in R.glob("*-authority.json")}
    for i,r in records.items():
        need(all(r[k]==table[i][k] for k in ("role","group")) and r["authority"] in authorities and
             (r["seal"] is None)==(i==incident["slot"]),"Wrong recorded source")
    pairs={}
    for name,fit,test in (
        ("review",{"judge_fit","inspector_fit"},{"judge_cal","judge_challenge","live_review_qualify",
         "inspector_execution","inspector_challenge","contrast_probe","height_probe","carry_comparison",
         "boundary_probe","carry_transfer"}),
        ("carry",{"carry_practice"},{"carry_comparison","carry_transfer"})):
        def images(roles):
            return [tuple(r["images"][name]) for r in records.values() if r["role"] in roles and name in r["images"]]
        a,b=images(fit),images(test)
        need(len(a)==(240 if name=="review" else 24) and b,"Missing practice or test cameras")
        overlap=set(a)&set(b)
        pairs[name]=dict(fit_pairs=len(a),assessment_pairs=len(b),identical_pair_hashes=len(overlap),
                         identical_channels=[len({p[j] for p in a}&{p[j] for p in b}) for j in range(2)])
    return dict(assigned=len(table),started=len(records),sealed=sum(bool(r["seal"]) for r in records.values()),
                reset_groups=len({r["group"] for r in records.values()}),
                per_role=dict(Counter(r["role"] for r in records.values())),pairs=pairs)


def publish_inventory():
    table=assignments()
    records=capture_inventory(table)
    totals=check_inventory(table,records)
    with (R/"capture-inventory.json").open("x") as f:
        json.dump(dict(records=records,totals=totals),f,sort_keys=True,separators=(",",":"))
        f.write("\n")
    print(totals)


def inventory(table,local):
    saved=report("capture-inventory")
    need(saved["totals"]==check_inventory(table,saved["records"]),"Wrong capture totals")
    if local:
        need(capture_inventory(table)==saved["records"],"Raw capture lineage changed")
    print("Capture inventory",saved["totals"])


def baseline_and_fit(table,local):
    first=report("inspector-plan-authority")
    need(first["context"]["before_contrast"],"Late registration")
    for name in ("live-review-locked","live_review_qualify","live_review_qualify-external",
                 "review-predictions","review-challenge","review-calibration","review-isolation"):
        path="reports/revision-v21-20261214/"+name+".json"
        need(first["sources"][path]==sha(ROOT/path),"Changed frozen control")
    old=report("live-review-locked")["rows"]
    need(len(old)==len({r["slot"] for r in old})==96 and
         Counter(r["visual"] for r in old if r["W"] is True)=={"m":59,"u":5},"Baseline changed")
    a=report("inspector-eligibility")
    fit=report("inspector-fit")
    bound(fit,"eligibility","inspector-eligibility")
    bound(fit,"plan","inspector-plan-authority")
    need(fit["before_contrast_schedule"] and fit["n"]==48 and a["targets"]==fit["targets"],"Fit source")
    need({x["id"] for x in a["eligible"]}=={k for k,v in table.items() if v["role"]=="judge_fit"}
         and len(a["eligible"])==48,"A1 leakage")
    if local:
        need(sha(OUT/"inspector/initial-targets.json")==fit["targets"],"Changed targets")
        for t in a["eligible"]:
            raw(OUT/"review/pairs"/t["id"],t["seal"])
            need(sha(OUT/"review/audit_only"/(t["id"]+".json"))==t["audit"],"Changed fit grade")
    return fit


def compare_metrics(rows,summary,arm,staged):
    raw_calls=[x for x in rows if x["graded"]]
    eligible=[x for x in raw_calls if x["eligible"]]
    for name,subset in (("settled",raw_calls),("eligible",eligible)):
        c=Counter(("s" if r["seat"] else "m")+r["calls"][arm] for r in subset)
        m=summary[name]
        need(m["n"]==len(subset) and m["accepted"]==len(subset)-c["su"]-c["mu"] and
             m["seats"]==c["ss"]+c["sm"]+c["su"] and m["misses"]==c["ms"]+c["mm"]+c["mu"] and
             [m[k] for k in ("found","missed","unknown_seats","false_seats","correct_rejections","unknown_misses")]
             ==[c[k] for k in ("ss","sm","su","ms","mm","mu")],"Wrong matrix "+arm)
    if staged:
        need("credited" not in summary and not any(r["credit"][arm] for r in rows),"Staged task credit")
    else:
        need(summary["credited"]==sum(r["credit"][arm] for r in rows) and
             summary["false_credit"]==sum(r["credit"][arm] and not r["physical"] for r in rows) and
             summary["physical"]==sum(r["physical"] for r in rows),"Task count")
        need(all(not r["credit"][arm] or r["eligible"] and r["calls"][arm]=="s" for r in rows),
             "Task credit without clearance")


def panel(table,role,local):
    first=role=="contrast_probe"
    staged=role=="inspector_challenge"
    name="inspector" if first else role
    model="inspector" if first else "inspector-matched"
    reg=report(model+"-fit")
    pred=report(name+"-predictions")
    score=report(name+"-external")
    bound(pred,"freeze",model+"-freeze-authority")
    bound(score,"sensor",("contrast" if first else role)+"-sensor")
    need(reg["frozen_ns"]<pred["locked_ns"],"Late fit")
    if first:
        bound(score,"lock","inspector-predictions")
        bound(score,"external","contrast-external")
        bound(pred,"original","context-predictions")
        bound(pred,"smoke","inspector-isolation")
        need([(r["id"],r["seal"],r["baseline"]) for r in pred["rows"]]==
             [(r["id"],r["seal"],r["calls"]["baseline"]) for r in report("context-predictions")["rows"]],
             "Changed original predictions")
    else:
        bound(report(role+"-sensor"),"predictions",role+"-predictions")
        bound(pred,"proof","inspector-matched-isolation")
        independent(role,pred)
    rows=score["rows"]
    expected={k for k,v in table.items() if v["role"]==role}
    need(len(rows)==len(expected)==128 and {r["slot"] for r in rows}==expected,"Wrong denominator")
    lookup={r["id"]:r for r in pred["rows"]}
    need(set(lookup)=={r["slot"] for r in rows if r["graded"]} and len(lookup)==len(pred["rows"]),"Unpaired images")
    for r in rows:
        i=r["slot"]
        need(r["group"]==table[i]["group"],"Lost parent")
        if i in lookup:
            need(r["calls"]=={a:lookup[i][a]["call"] for a in score["summary"]},"Changed decision")
        if local:
            f=STORE/"pairs"/i if staged else OUT/"slots"/i
            need(reg["frozen_ns"]<load(f/"started.json")["started_ns"]<pred["locked_ns"],"Late model freeze")
            if i in lookup:
                need(sha(f/"seal.json")==lookup[i]["seal"],"Changed inputs")
            if not first:
                raw(f,r["seal"])
                if i in lookup:
                    need(sha((STORE if staged else OUT)/"audit_only"/(i+".json"))==r["audit"],"Changed grade")
    for arm,v in score["summary"].items():
        compare_metrics(rows,v,arm,staged)
    print(role,len(rows),"starts",len(lookup),"image decisions per arm")


def second_fit(table,local):
    record=report("inspector-matched-eligibility")
    bound(report("inspector-matched-fit"),"teacher","inspector-matched-eligibility")
    subjects={x["id"] for x in record["receipts"]}
    need(subjects=={k for k,v in table.items() if v["role"]=="inspector_fit"} and len(subjects)==192,
         "A2 leakage")
    need(set(Counter(table[i]["group"] for i in subjects).values())=={6},"Broken pose groups")
    if local:
        need(sha(STORE/"initial.json")==record["targets"],"Detached teacher")
        for x in record["receipts"]:
            raw(STORE/"pairs"/x["id"],x["seal"])
            need(sha(STORE/"audit_only"/(x["id"]+".json"))==x["grade"],"Changed grade")


def handoff(table,local):
    active=report("foreground-challenge")
    bound(active,"predictions","foreground-locked")
    bound(report("foreground-locked"),"calibration","foreground-calibration")
    bound(report("foreground-calibration"),"fit","foreground-fit")
    need(report("foreground-fit")["reference"]==report("handoff-fit")["reference"],"Handoff fit drift")
    ids={k for k,v in table.items() if v["role"]=="foreground_challenge"}
    expected=[(r["id"],r["sample"],r["seal"]) for r in report("foreground-locked")["rows"]]
    need(len(ids)==64 and expected==[(r["id"],r["sample"],r["seal"]) for r in active["rows"]] and
         len(set(expected))==len(expected) and all(i in ids for i,_,_ in expected),"Changed handoff cases")
    need(all({s for k,s,_ in expected if k==i}=={"arrival","shift"} for i,_,_ in expected),"Unpaired challenge")
    need(active["nominal_passed"]==all(g["arrival"]["checked"]["passed"] for g in active["summary"].values()),
         "Stress cases substituted for natural arrivals")
    if local:
        for i,r in table.items():
            if r["role"].startswith("foreground_"):
                f=OUT/"foreground/slots"/i
                raw(f,sha(f/"seal.json"))
                need(load(f/"started.json")["role"]==r["role"],"Handoff source")
        for i,_,h in expected:
            need(sha(OUT/"foreground/slots"/i/"seal.json")==h,"Detached foreground record")
    print("Handoff challenge",len(ids),"starts",len(expected),"readings")


def independent(name,pred):
    ref=report(name+"-independent")
    bound(ref,"enrollment",name+"-predictions")
    bound(ref,"reference","reference-check")
    need(ref["locked_ns"]>pred["locked_ns"],"Wrong independent read order")
    tokens=[(r["id"],r["seal"]) for r in pred["rows"] if name!="carry" or r["calls"]]
    need(tokens==[(r["id"],r["seal"]) for r in ref["rows"]] and
         all(r["vote"] in ("s","m","u") for r in ref["rows"]),"Missing independent read")


def envelope_checks(score,sense):
    need(len(score)==len(sense) and all({k:r[k] for k in s}==s for s,r in zip(sense,score)),
         "Revised sensor result")
    for r in score:
        need(r["physical"]==r["audit"]["success"] and
             r["audit"]["scored"]==(r["status"]=="withdrawn"),"Unscored success")
        if r["audit"]["scored"]:
            c=r["audit"]["checks"]
            need(r["physical"]==all(c.values()) and
                 r["audit"]["object_only"]==all(a for k,a in c.items() if k!="gripper_clear"),"Changed grade")


def paired_motor(table,name,role,n,local):
    calls=report(name+"-predictions")
    sense=report(name+"-sensor")
    score=report(name+"-external")
    ready={k for k,v in table.items() if v["role"]==role}
    bound(calls,"freeze","inspector-matched-freeze-authority")
    bound(calls,"authority",role+"-authority")
    bound(sense,"forecasts",name+"-predictions")
    bound(score,"sensor",name+"-sensor")
    need(calls["locked_ns"]<score["scored_ns"],"Late decision")
    rows=sense["rows"]
    need(len(ready)==n==len(rows) and ready=={x["slot"] for x in rows},"Changed enrollment")
    envelope_checks(score["rows"],rows)
    lookup={p["id"]:p for p in calls["rows"]}
    expected=ready if name!="height" else {r["slot"] for r in rows if r["status"]=="withdrawn"}
    need(expected==set(lookup) and len(lookup)==len(calls["rows"]),"Missing paired predictions")
    for r in rows:
        i=r["slot"]
        need(all(table[i][k]==r[k] for k in ("group","layout","mode","goal","replicate","match")),"Changed assignment")
        if local:
            f=OUT/"slots"/i
            raw(f,r["seal"])
            start=load(f/"started.json")
            need(start["role"]==role and start["authority"]==calls["authority"] and
                 start["started_ns"]<calls["locked_ns"],"Reassigned motor attempt")
            if name!="height":
                need(report("carry-reproduction")["closed_ns"]<start["started_ns"],"Premature test")
        if i in lookup:
            need(lookup[i]["seal"]==r["seal"],"Wrong camera record")
            p=lookup[i] if name=="height" else lookup[i]["calls"]
            if r["status"]=="withdrawn":
                need(set(r["calls"])=={"original","visual","inspector","binary","dense","near","top"}
                     and all(r["calls"][k]==p[k]["call"] for k in r["calls"]),"Changed RGB vote")
            else:
                need(not p and not r["calls"],"Unseen picture")
        eligible=all(r[k] is True for k in "LCAOW")
        if name=="transfer":
            need(r["variant"]==table[i]["variant"] and (r["Y"] is True)==(eligible and
                 r["calls"].get("visual")=="s") and r["independent"]==lookup[i]["independent"]
                 and (r["independent"] in ("s","m","u"))==(r["status"]=="withdrawn"),"Transfer credit")
        elif name=="carry":
            need(r["variant"]==table[i]["variant"] and (r["Y"] is True)==(eligible and
                 r["calls"].get("inspector")=="s"),"Motor credit")
        else:
            need(r["eligible"]==eligible and all((v is True)==(eligible and r["calls"][k]=="s")
                 for k,v in r["credits"].items()) and r["primary"]==r["credits"]["inspector"],"Height credit")
    if local:
        for r in score["rows"]:
            if r["audit"]["scored"]:
                need(r["audit"]["source"]==sha(OUT/"audit_only"/(r["slot"]+".json")),"Replaced audit")
    if name=="height":
        need(len({r["match"] for r in rows})==32,"Incomplete height comparisons")
        for y in (13,15,17):
            need(score["summary"]["overall"]["fixed"][str(y)]==
                 sum(r["physical"] for r in score["rows"] if r["goal"]==[0,y]),"Height tally")
    elif name=="carry":
        independent(name,calls)
        need(calls["locked_ns"]<sense["closed_ns"]<score["scored_ns"],"Incorrect audit order")
        for variant in ("parent","conditioned","constant"):
            for mode in ("free","flat2"):
                for result,k in ((score,"physical"),(sense,"Y")):
                    a=[r for r in result["rows"] if r["variant"]==variant and r["mode"]==mode]
                    need(len(a)==12 and sum(r[k] is True for r in a)==result["summary"][mode]["arms"][variant]["seats"],
                         "Wrong CARRY tally")
    print(name,"complete starts",len(rows),"scored",sum(r["audit"]["scored"] for r in score["rows"]))


def specificity(table):
    x=report("carry-specificity")
    bound(x,"authority","carry-specificity-authority")
    need(report("carry-specificity-authority")["context"]["created_ns"]<report("carry-predictions")["locked_ns"],
         "Late optical diagnostic")
    expected={k for k,v in table.items() if v["role"]=="carry_comparison" and v["variant"]=="parent"}
    observations={r["slot"]:r for r in x["observations"]}
    measured={r["slot"]:r for r in report("carry-sensor")["rows"]}
    need(len(x["observations"])==24 and expected==set(observations),"Wrong donor population")
    w=report("carry-fit")["delta_mm"]
    for i,r in observations.items():
        v=r["observation"]
        need(all(r[k]==table[i][k] for k in ("group","layout","mode")) and
             (v is None)==("error_mm" not in measured[i]),"Changed exposure")
        if v is not None:
            need(abs(v["target_mm"]+measured[i]["error_mm"])<1e-6 and
                 len(v["x"])==len(measured[i]["x"])==3 and all(abs(a-b)<1e-7 for a,b in zip(v["x"],measured[i]["x"]))
                 and abs(v["mean"]-w["constant"][0])<1e-8 and
                 abs(v["pred"]-sum(a*b for a,b in zip(v["x"],w["conditioned"])))<1e-8,"Changed prediction")
    data=[r for r in observations.values() if r["observation"] is not None]
    tests={r["slot"]:r for r in x["rows"]}
    n=0
    for r in data:
        q=[d for d in data if d["layout"]==r["layout"]]
        other=[d for d in q if d["group"]!=r["group"] and d["mode"]==r["mode"]]
        opposite=[d for d in q if d["group"]==r["group"] and d["mode"]!=r["mode"]]
        if not other or not opposite:
            continue
        t=tests[r["slot"]]
        y=r["observation"]["target_mm"]
        err=lambda d:abs(y-d["observation"]["pred"])
        want=dict(zero=abs(y),mean=abs(y-w["constant"][0]),own=err(r),
                  other=mean(map(err,other)),opposite=err(opposite[0]))
        need(len(opposite)==1 and len(other)==t["donors"] and
             all(abs(t["errors"][k]-v)<1e-8 for k,v in want.items()),"Wrong donor error")
        n+=1
    need(n==len(tests)==len(x["rows"])==x["all"]["n"],"Dropped swap")
    for mode in ("all","free","flat2"):
        sub=[r for r in x["rows"] if mode=="all" or table[r["slot"]]["mode"]==mode]
        need(x[mode]["n"]==len(sub) and (not sub or all(abs(x[mode]["mae_mm"][k]-
            mean(r["errors"][k] for r in sub))<1e-8 for k in ("own","other","opposite","zero","mean"))),
            "Wrong diagnostic average")
    print("Original CARRY optical targets and paired swaps",n)


def transfer(table,local):
    plan=report("transfer-plan-authority")["context"]
    need(plan["created_ns"]<report("carry-predictions")["locked_ns"] and
         plan["bundles"]==report("carry-fit")["bundles"],"Transfer not fixed before learning results")
    minimum=load(ROOT/"plans/revision-v21-carry-transfer.json")["minimum_remaining_s"]
    if (R/"transfer-deferred.json").exists():
        info=report("transfer-deferred")
        bound(info,"plan","transfer-plan-authority")
        need(info["seconds"]<minimum and not (R/"carry_transfer-authority.json").exists(),"False deferral")
        print("No transfer execution. Time reserve not met.")
        return
    ctx=report("carry_transfer-authority")["context"]
    need(ctx["remaining_s"]>=minimum and all(ctx[k]==v for k,v in plan.items()),"Transfer authority")
    paired_motor(table,"transfer","carry_transfer",24,local)
    sense=report("transfer-sensor")
    score=report("transfer-external")
    bound(sense,"fit","carry-fit")
    need(report("boundary-predictions")["locked_ns"]<report("transfer-predictions")["locked_ns"]<
         sense["closed_ns"]<score["scored_ns"],"Transfer timing")
    for a,key in ((sense,"Y"),(score,"physical")):
        groups={}
        for r in a["rows"]:
            s=table[r["slot"]]
            need(s["gap"]==4 and s["mode"]=="flat2" and s["goal"]==[0,13],"Changed transfer condition")
            groups.setdefault((s["group"],s["layout"]),{})[s["variant"]]=r
        need(len(groups)==12 and len({g for g,_ in groups})==6 and
             all(set(d)=={"parent","conditioned"} for d in groups.values()),"Missing transfer pair")
        q=[d for d in groups.values() if all(z["matched"] for z in d.values())]
        stable=[d for d in q if all("error_mm" in z for z in d.values())]
        result=a["summary"]
        need(len(q)==result["matched"] and len(stable)==result["stable"],"Transfer support")
        for arm,other,count in (("parent","conditioned","losses"),("conditioned","parent","gains")):
            wins=[d[arm]["group"] for d in q if d[arm][key] is True and d[other][key] is False]
            m=result["arms"][arm]
            need(len(wins)==result[count] and m["seats"]==sum(d[arm][key] is True for d in groups.values()) and
                 (not stable or abs(m["mae_mm"]-mean(abs(d[arm]["error_mm"]) for d in stable))<1e-8),
                 "Transfer outcome mismatch")
        need(result["both_racks"]==sum(v==2 for v in Counter(wins).values()),"Repeated gain")


def practice(table,local):
    proof=report("carry-reproduction")
    fit=report("carry-fit")
    bound(fit,"authority","carry_practice-authority")
    bound(proof,"authority","carry-sensor-reproduction-authority")
    bound(proof,"fit","carry-fit")
    need(proof["packet_bytes"]==2*1280*960*3+5*9*4 and fit["n"]==proof["replica"]["n"]>=18
         and fit["frozen_ns"]<proof["closed_ns"],"Wrong replica source")
    ids={i for i,v in table.items() if v["role"]=="carry_practice"}
    need(ids=={a["slot"] for a in fit["rows"]} and len(fit["rows"])==len(ids)==24 and
         {r["slot"] for r in proof["inputs"]}=={r["slot"] for r in fit["rows"] if "arrival" in r},
         "Unauthorized training input")
    for arm in ("constant","conditioned"):
        need(len(proof["replica"][arm])==len(fit["delta_mm"][arm])==3 and
             all(abs(x-y)<1e-7 for x,y in zip(proof["replica"][arm],fit["delta_mm"][arm])),"Unreproduced adjustment")
    if local:
        for a in fit["rows"]:
            i=a["slot"]
            f=OUT/"carry/practice"/i
            raw(f,a["seal"])
            need(not (OUT/"audit_only"/(i+".json")).exists() and
                 not (f/"settled-comparison.png").exists() and load(f/"started.json")["role"]=="carry_practice",
                 "Training included placement")
        for arm in ("constant","conditioned"):
            d=OUT/"carry"/arm
            need(sha(d/"bundle.json")==fit["bundles"][arm],"Changed checkpoint")
            for k,h in load(d/"bundle.json").items():
                need(sha(d/k)==h,"Altered weight")
    print("CARRY practice verified from separate wrist and joint reproduction",fit["n"])


def dependence():
    d=report("reviewer-dependence")
    bound(d,"authority","reviewer_dependence-authority")
    bound(d,"lock","inspector_execution-predictions")
    raw={r["id"]:r["dense"]["call"] for r in report("inspector_execution-predictions")["rows"]}
    need(len(d["rows"])==len(raw) and raw=={r["slot"]:r["native"] for r in d["rows"]},
         "Sensitivity baseline changed")
    for key,counts in d["summary"].items():
        cases=[(r["native"],z) for r in d["rows"] for z in r[key]]
        need(len(cases)==counts["images"] and all(z in ("s","m","u") for _,z in cases) and
             counts["changed_trials"]==sum(any(z!=r["native"] for z in r[key]) for r in d["rows"]) and
             counts["miss_to_seat"]==sum(a=="m" and b=="s" for a,b in cases) and
             counts["opposite"]==sum(a!=b and b!="u" for a,b in cases),"Invalid sensitivity counts")
    movie=report("inspector-video")
    need(sha(R/"inspector-comparison.mp4")==movie["video"] and len(movie["chapters"])==8,
         "Inspector movie mismatch")


def resolution(table,local):
    spec=report("boundary_probe-authority")["context"]
    rows=report("boundary-external")
    opt=report("boundary-sensor")
    calls=report("boundary-predictions")
    bound(rows,"sensor","boundary-sensor")
    bound(opt,"predictions","boundary-predictions")
    bound(calls,"freeze","inspector-matched-freeze-authority")
    bound(calls,"authority","boundary_probe-authority")
    staged=spec["staged"]
    need(staged==rows["staged"]==(spec["remaining_s"]<1500) and spec["remaining_s"]>=600 and
         calls["locked_ns"]<opt["closed_ns"]<rows["scored_ns"],"Resolution scope changed")
    cases={i for i,c in table.items() if c["role"]=="boundary_probe"}
    need(len(cases)==len(rows["rows"])==len(opt["rows"])==64 and {r["slot"] for r in rows["rows"]}==cases,
         "Missing narrow case")
    lookup={r["id"]:r for r in calls["rows"]}
    need(len(lookup)==len(calls["rows"]) and set(lookup)=={r["slot"] for r in opt["rows"] if r["graded"]},
         "Changed resolution panel")
    groups=Counter()
    for r,s in zip(rows["rows"],opt["rows"]):
        i=r["slot"]
        c=table[i]
        groups[c["group"]]+=1
        need(all(r[k]==v for k,v in s.items()) and all(r[k]==c[k] for k in ("layout","group","band_um")) and
             abs(abs(c["shim_mm"]-1.5)*1000-c["band_um"])<1e-7,"Resolution mismatch")
        if r["graded"]:
            need(r["seal"]==lookup[i]["seal"] and r["independent"]==lookup[i]["independent"] and
                 all(r["calls"][k]==lookup[i][k]["call"] for k in rows["summary"]),"Changed resolution calls")
        if local:
            f=OUT/"boundary/pairs"/i if staged else OUT/"slots"/i
            raw(f,r["seal"])
            need(load(f/"started.json")["authority"]==calls["authority"] and
                 report("inspector-matched-fit")["frozen_ns"]<load(f/"started.json")["started_ns"]<
                 calls["locked_ns"],"Late freeze")
            if r["graded"]:
                sink=OUT/"boundary" if staged else OUT
                need(sha(sink/"audit_only"/(i+".json"))==r["audit"],"Wrong margin score")
    need(len(groups)==32 and set(groups.values())=={2},"Resolution sibling loss")
    for k,v in rows["summary"].items():
        compare_metrics(rows["rows"],v,k,staged)
    print("Resolution study",len(cases),"staged" if staged else "executed")


def film(name,table,local):
    p=report(name+"-film-replay")
    bound(p,"authority","film-replay-authority")
    carry=name=="carry"
    role="carry_comparison" if carry else "inspector_execution"
    keys={i for i,r in table.items() if r["role"]==role and r["draw"]==0}
    n=12 if carry else 8
    need(len(p["rows"])==len(keys)==n and keys=={r["slot"] for r in p["rows"]},"Film selection")
    bound(p,"scope",role+"-authority")
    counts=Counter()
    for row in p["rows"]:
        i=row["slot"]
        need(row["treatment"]==table[i].get("variant","parent"),"Wrong treatment")
        counts.update(row["commands"])
        if local:
            f=OUT/"slots"/i
            need(sha(f/"seal.json")==row["seal"] and sha(f/"exposures.json")==row["native_index"] and
                 sha(f/"motor.bin")==row["wire"],"Different film recording")
    need(p["overrides"]==0 and dict(counts)==p["totals"] and p["exact_decisions"]==sum(counts.values()),
         "Discrepant command count")
    movie=report(name+"-video")
    need(sha(R/(name+"-comparison.mp4"))==movie["film" if carry else "video"],"Video digest")
    chapters=[i for chapter in movie["chapters"] if carry or chapter["kind"]==role for i in chapter["slots"]]
    need(len(chapters)==n and set(chapters)==keys,"Replaced video case")
    if carry:
        bound(movie,"audit","carry-external")
        bound(movie,"authority","carry-film-authority")
    else:
        for k in ("inspector_execution","inspector_challenge"):
            bound(movie["records"],k,k+"-external")
    print(name,"film",n,"trajectories with",sum(counts.values()),"replayed commands")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--local",action="store_true")
    p.add_argument("--through",choices=("fit","first","matched","handoff","height","carry","boundary","all"),default="all")
    args=p.parse_args()
    table=assignments()
    print("Bindings checked and unavailable local files",source_checks(args.local))
    baseline_and_fit(table,args.local)
    if args.through!="fit":
        panel(table,"contrast_probe",args.local)
    if args.through not in ("fit","first"):
        second_fit(table,args.local)
        for role in ("inspector_challenge","inspector_execution"):
            panel(table,role,args.local)
        dependence()
        film("inspector",table,args.local)
    if args.through in ("handoff","height","carry","boundary","all"):
        handoff(table,args.local)
    if args.through in ("height","carry","boundary","all"):
        paired_motor(table,"height","height_probe",96,args.local)
    if args.through in ("carry","boundary","all"):
        practice(table,args.local)
        paired_motor(table,"carry","carry_comparison",72,args.local)
        film("carry",table,args.local)
        specificity(table)
    if args.through in ("boundary","all"):
        resolution(table,args.local)
    if args.through=="all":
        transfer(table,args.local)
        inventory(table,args.local)
    print("Verified through",args.through,"with disjoint roles. No M5 authority.")


if __name__=="__main__":
    main()
