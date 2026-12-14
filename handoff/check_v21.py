"""Audit the ReviseWAM 2.1 receipts with only the Python standard library.

Default mode verifies the portable record. --local also requires the large
machine archive, which includes actor weights and native sensors.
"""
import argparse
from collections import Counter
from pathlib import Path
from hashlib import sha256
import json

ROOT=Path(__file__).resolve().parents[1]
REL="revision-v21-20261214"
R=ROOT/"reports"/REL
OUT=ROOT/"outputs"/REL
SPEC="c1682e7a338df61b02552d02d82e78d77e1be07693e0a98e108a2a9638562244"


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def hashed(p):
    h=sha256()
    with p.open("rb") as f:
        for x in iter(lambda:f.read(1048576),b""):
            h.update(x)
    return h.hexdigest()


def load(p):
    return json.loads(p.read_bytes())


def rec(name):
    return load(R/(name+".json"))


def sources(local):
    count=0
    skipped=set()
    for ledger in sorted(R.glob("*-authority.json")):
        for k,v in load(ledger)["sources"].items():
            p=ROOT/k
            require(ROOT in p.resolve().parents,"Path leaves project")
            if not local and k.startswith("outputs/") and not p.exists():
                skipped.add(k)
                continue
            require(hashed(p)==v,"Source mismatch "+k)
            count+=1
    return count,len(skipped)


def training():
    plan=ROOT/"plans/revision-v21-place.json"
    cfg=load(plan)
    require(hashed(ROOT/"REVISEWAM_2_1_ARCHITECTURE_DESIGN.md")==cfg["design"]==SPEC and
            cfg["confirmation"] is False,"Specification drift")
    data=rec("place-schedule")
    m=rec("M1")
    require(m["schedule"]==hashed(R/"place-schedule.json")==(R/"place-schedule.sha256").read_text() and
            m["plan"]==data["plan"]==hashed(plan),"Actor schedule drift")
    rows=data["rows"]
    require(len(set(r["slot"] for r in rows))==len(rows)==176 and
            Counter(r["role"] for r in rows)=={"actor_valid":144,"actor_rollin_fit":32},"Attempt cost")
    tr=[r for r in rows if r["role"]=="actor_rollin_fit"]
    hist=rec("instrument")["attempts"]
    require({x["slot"] for x in tr}=={x["slot"] for x in hist} and len(hist)==32,"Changed training identities")
    require(sum(x.get("decisions",0) for x in hist)==m["proposals"]==17187 and
            sum(x.get("exact_replays",0) for x in hist)==m["exact_replays"]==1086,"Replayed commands")
    lost=rec("rollin-interruption")["interrupted"]
    require(lost in hist and lost["issued"]==97 and lost["charged"] and lost["query_rows"]==0 and
            m["interrupted"]==1 and not m["forbidden_retries"],"Lost attempt excluded or repeated")
    require(sum(m["phases"].values())==m["queried_states"]==4825 and
            m["recorded_regression"]["actor_qualify-0-6"]==[13,10,9],"Wrong eligibility or history")
    require(rec("actor_rollin_fit-native")["exposures"]==m["native_pairs"]==5832,"Camera count")
    fit=rec("fit")
    require(fit["parent"]==cfg["parent"] and fit["bundle"]==rec("actor-offline")["bundle"],"Model drift")
    require(set(fit["runs"])=={f"P{k}-{seed}" for k in range(1,5) for seed in cfg["fit"]["seeds"]} and
        all(x["history"][-1]["step"]==cfg["fit"]["steps"] for x in fit["runs"].values()),"Unequal fits")
    feedback=rec("feedback-check")
    for v in ("events","commands"):
        x=[s[v]["all"] for s in feedback["totals"].values()]
        require(sum(r["n"] for r in x)==sum(r["matched"] for r in x)==m["proposals"],"Alignment changed")
    vis=rec("view-check")
    require(vis["n"]==vis["core_exact"]==vis["logits_exact"]==vis["legacy_exact"]==31,"Identity mismatch")
    return rows


def screen(rows):
    d=rec("place-screen")
    proof=rec("screen-readback")
    require(proof["original"]==hashed(R/"place-screen.json") and proof["byte_exact"] and
            proof["unexplained_differences"]==proof["repeated_physical_starts"]==0 and
            proof["source"]==hashed(ROOT/"training/revision_v21/screen_readback.py"),"Readback integrity")
    truth=rec("place-external")
    expected={r["slot"]:r for r in rows if r["role"]=="actor_valid"}
    byid={r["slot"]:r for r in d["rows"]}
    grades={r["slot"]:r for r in truth["rows"]}
    require(d["plan"]==hashed(ROOT/"plans/revision-v21-place.json") and
            truth["sensor_decision"]==hashed(R/"place-screen.json"),"Unbound grade")
    require(d["bundle"]==rec("fit")["bundle"] and len(d["rows"])==len(truth["rows"])==144 and
            set(expected)==set(byid)==set(grades),"Missing screen trial")
    for k,r in byid.items():
        require(all(r[x]==expected[k][x]==grades[k][x] for x in ("layout","arm","goal","draw","match")),
                "Wrong pair")
        require(r["Y"]==grades[k]["Y"] and (r["Y"] is not True or all(r[x] is True for x in "LCAOWS")),
                "Unsupported upside")
        require(r["W"] is True or r["S"] is None,"Invalid seat supervision")
        require(r["arm"]=="P5" or not r["overrides"],"Assisted policy")
    decision=d["decision"]
    for i in range(6):
        arm=f"P{i}"
        items=[r for r in byid.values() if r["arm"]==arm]
        total=decision["totals"][arm]
        require(len(items)==total["n"]==24 and len(set(r["match"] for r in items))==24,"Arm denominator")
        require(all(sum(r[x] is True for r in items)==total[x] for x in "LCADOHWSY"),"Incorrect event totals")
        require(truth["totals"][arm]["physical"]==sum(grades[r["slot"]]["success"] for r in items),"Bad grade")
    choices=[]
    for arm in ("P1","P2","P3","P4"):
        gate=decision["gates"][arm]
        require(gate["passed"]==all(gate["checks"].values()),"Gate mismatch")
        if gate["passed"]:
            t=decision["totals"][arm]
            choices.append((-t["Y"],-t["W"],t["failure_rate"],arm))
    require(decision["candidate"]==(min(choices)[-1] if choices else None),"Different selection")
    return decision["candidate"]


def all_roles(local):
    identifiers=set()
    parents={}
    costs={}
    for file in ("place-schedule","review-assignments","handoff-assignments","qualification-assignments","motion-assignments","contrast-assignments"):
        if not (R/(file+".json")).exists():
            continue
        rows=rec(file)["rows"]
        for row in rows:
            slot,role=row["slot"],row["role"]
            require(slot not in identifiers and role not in ("confirm","M5"),"Identity reuse")
            identifiers.add(slot)
            key=tuple(row["jitter"])
            require(parents.setdefault(key,role)==role,"Reset shared across roles")
            if file=="qualification-assignments" and not (R/(role+"-authority.json")).exists():
                continue
            costs[role]=costs.get(role,0)+1
            if not local:
                continue
            location={"review-assignments":OUT/"review/pairs","handoff-assignments":OUT/"handoff/slots",
                      "motion-assignments":OUT/"motion_probe/slots"}
            f=location.get(file,OUT/"slots")/slot
            if slot==rec("rollin-interruption")["interrupted"]["slot"]:
                receipt=rec("rollin-interruption")["interrupted"]["files"]
            else:
                receipt=load(f/"seal.json")
            require(all(hashed(f/k)==v for k,v in receipt.items()),"Altered telemetry "+slot)
            start=load(f/"started.json")
            auth={"review-assignments":"review-acquisition","handoff-assignments":"handoff-acquisition"}.get(file,role)
            require(start["role"]==role and start["slot"]==slot and
                    start["authority"]==hashed(R/(auth+"-authority.json")),"Unbound start")
    return costs


def bindings():
    s=rec("place-screen")
    base={x["slot"]:x for x in s["rows"]}
    commands=rec("screen-policy-replay")
    require(commands["screen"]==hashed(R/"place-screen.json") and len(commands["rows"])==len(base),
            "Unsealed replay")
    require({r["slot"] for r in commands["rows"]}==set(base),"Missing replay")
    for row in commands["rows"]:
        source=base[row["slot"]]
        require((row["seal"],row["arm"],row["decisions"])==
                (source["seal"],source["arm"],source["decisions"]),"Replay substitution")
    require(sum(r["decisions"] for r in commands["rows"])==84632,"Actor command count")
    selected={k:v for k,v in base.items() if v["arm"]==s["decision"]["candidate"]}
    h=rec("recurrent-probe")
    require(h["screen"]==commands["screen"] and h["actor"]==s["bundle"],"GRU replay unbound")
    require(sum(r["continuous"]["n"] for r in h["aggregate"].values())==
            sum(r["decisions"] for r in selected.values()),"Recurrent coverage")
    if (R/"invocation-replay.json").exists():
        d=rec("invocation-replay")
        require(d["source"]==commands["screen"] and {r["slot"] for r in d["rows"]}==set(selected),
                "Invocation set changed")
        require(all(hashed(ROOT/"training/revision_v21"/k)==v for k,v in d["code"].items()),"Invocation code changed")
        for row in d["rows"]:
            r=selected[row["slot"]]
            require(row["seal"]==r["seal"] and sum(i["n"] for i in row["records"])==r["decisions"]
                and [i["stage"] for i in row["records"]]==[2,1,0],"Incorrect independent entry")


def instruments(local):
    h=rec("handoff-diagnosis")
    require(h["challenge"]==hashed(R/"handoff-challenge.json") and
            rec("handoff-calibration")["fit"]==hashed(R/"handoff-fit.json") and
            rec("handoff-locked")["calibration"]==hashed(R/"handoff-calibration.json"),"Unbound handoff")
    require(sum(i["n"] for i in h["roles"].values())==144 and
            sum(i["arrived"] for i in h["roles"].values())==143,"Missing handoff")
    require(rec("handoff-edges")["source"]==h["roles"]["handoff_fit"]["reference"]
            and rec("handoff-edges")["image"]==hashed(R/"handoff-edges.png"),"Failed diagnostic separation")
    for role,r in h["roles"].items():
        if local:
            require(hashed(OUT/"handoff"/role/"reference.json")==r["reference"] and
                    hashed(OUT/"handoff"/(role+".json"))==r["index"],"Changed handoff evidence")
    if local:
        for name,key in rec("handoff-fit")["models"].items():
            require(hashed(OUT/"handoff"/"bundle"/name)==key,"Changed measurement model")
    require(rec("review-predictions")["calibration"]==hashed(R/"review-calibration.json"),
            "Unbound review calibration")
    require(all(i["passed"] for i in rec("review-challenge")["families"].values())==
            rec("review-challenge")["passed"],"Incomplete staged review")


def ancillary(local):
    files={"review-challenge":"review-predictions","handoff-challenge":"handoff-locked"}
    for k,previous in files.items():
        if (R/(k+".json")).exists():
            d=rec(k)
            require(d["predictions"]==hashed(R/(previous+".json")),"Prediction changed after challenge")
    if (R/"video.json").exists():
        d=rec("video")
        require(d["panel"]==hashed(R/"place-screen.json") and d["external"]==hashed(R/"place-external.json")
                and len(d["chapters"])==6,"Video not bound to the panel")
        path=R/"place-comparison.mp4"
        if path.exists() or local:
            require(hashed(path)==d["sha256"],"Changed video")
    if (R/"actor_qualify.json").exists():
        d=rec("actor_qualify")
        require(len(d["rows"])==42 and d["passed"]==all(d["individual"].values()),"Policy qualification")
        require(rec("place-screen")["decision"]["candidate"]==rec("qualification-assignments")["candidate"],
                "Unregistered actor")
    if (R/"actor_valid-native.json").exists():
        d=rec("actor_valid-native")
        require(sum(r["frames"] for r in d["rows"])==d["exposures"] and len(d["rows"])==36,"Camera coverage")



def grade_summary(rows):
    return dict(n=len(rows),physical=sum(x["success"] for x in rows),
        object_only=sum(x["object_only"] is True for x in rows),
        sensor=sum(x["Y"] is True for x in rows),
        false_credit=sum(x["Y"] is True and not x["success"] for x in rows),
        missed_credit=sum(x["Y"] is not True and x["success"] for x in rows),
        status=dict(Counter(x["status"] for x in rows)))


def outcomes(assigned,observed,external,keys,local):
    ids={x["slot"]:x for x in assigned}
    facts={x["slot"]:x for x in external["rows"]}
    require(len(assigned)==len(ids)==len(observed)==len(facts)==len(external["rows"])
        ==len({r["slot"] for r in observed}) and set(ids)==set(facts),"Missing physical slot")
    for row in observed:
        slot=row["slot"]
        truth=facts[slot]
        require(all(row[k]==ids[slot][k]==truth[k] for k in keys) and row["Y"]==truth["Y"],
                "Sensor and grade pairing changed")
        require((row["Y"] is not True or all(row[k] is True for k in "LCAOWS")) and
                (row["W"] is True or row["S"] is None),"Ungrounded seat")
        require(not truth["success"] or truth["scored"] and all(truth["checks"].values()),
                "Missing physical criterion")
        if local:
            require(hashed(OUT/"slots"/slot/"seal.json")==row["seal"],"Detached trial")
            if truth["scored"]:
                require(hashed(OUT/"audit_only"/(slot+".json"))==truth["source"],"Detached external audit")


def qualification(local):
    plan=ROOT/"plans/revision-v21-qualification.json"
    booked=rec("qualification-assignments")
    require(booked["plan"]==hashed(plan) and booked["screen"]==hashed(R/"place-screen.json"),
            "Unfrozen actor selection")
    for role,allocation in load(plan)["roles"].items():
        assigned=[r for r in booked["rows"] if r["role"]==role]
        require(len(assigned)==allocation["n"] and
                len({r["group"] for r in assigned})==allocation["draws"],"Incorrect qualification budget")
        if not (R/(role+".json")).exists():
            continue
        decision=rec(role)
        external=rec(role+"-external")
        require(external["decision"]==hashed(R/(role+".json")) and
                external["source"]==hashed(ROOT/"training/revision_v21/external.py") and
                decision["authority"]==hashed(R/(role+"-authority.json")),"Unlocked policy assessment")
        ctx=rec(role+"-authority")["context"]
        require(ctx["candidate"]==booked["candidate"] and ctx["bundle"]==rec("place-screen")["bundle"]
                and ctx["n"]==len(assigned),"Wrong policy or assignment")
        if role=="live_review_qualify":
            pred=rec("live-review-locked")
            require(decision["source"]==hashed(R/"live-review-locked.json") and
                    pred["authority"]==decision["authority"] and
                    pred["calibration"]==hashed(R/"review-calibration.json") and
                    pred["isolation"]==hashed(R/"review-isolation.json"),"Changed optical reviewer")
            observed=pred["rows"]
            calls={v["id"]:v["call"] for v in pred["predictions"]}
            require(len(calls)==len(pred["predictions"]) and set(calls)=={
                r["slot"] for r in observed if r["status"]=="withdrawn"} and
                all(r["visual"]==calls.get(r["slot"],"u") for r in observed),"Missing optics")
            for layout in ("IO","OI"):
                fam=decision["families"][layout]
                eligible=[r for r in observed if r["layout"]==layout and r["W"] is True and r["O"] is True]
                n=len({r["group"] for r in eligible})
                require(n==fam["eligible_groups"] and len(eligible)==fam["eligible"] and
                        fam["passed"]==(fam["quality"]["passed"] and n>=16),"Review eligibility mismatch")
            require(decision["passed"]==all(d["passed"] for d in decision["families"].values()),
                    "Spurious feedback qualification")
            if local:
                require(decision["reference"]==hashed(OUT/"live_review/consensus.json"),"Changed grades")
        else:
            observed=decision["rows"]
            require(decision["code"]==hashed(ROOT/"training/revision_v21/qualify.py"),"Decision code changed")
        outcomes(assigned,observed,external,("layout","arm","group","goal"),local)
        totals={k:grade_summary([x for x in external["rows"] if x["arm"]==k])
                for k in {a["arm"] for a in assigned}}
        require(totals==external["totals"],"Incomplete score")
        if role=="controls":
            require(decision["passed"]==all(any(r["arm"]=="selected" and r["Y"] is True and
                    r["layout"]==layout for r in observed) for layout in ("IO","OI")),"Control discrepancy")
    if (R/"progress-transfer.json").exists():
        x=rec("progress-transfer")
        ids={a["slot"] for a in rec("actor_qualify")["rows"]}
        require(x["source"]==hashed(R/"actor_qualify.json") and
            x["authority"]==hashed(R/"progress_audit-authority.json") and
            Counter(r["slot"] for r in x["rows"])=={s:7 for s in ids},"Detached shadow query")
        edge=[r for r in x["rows"] if r["reference"]!="interior"]
        require(len(edge)==168 and x["metrics"]["ordered_agreement"]==sum(
                r["prediction"]["option"]==r["reference"] for r in edge),"Recognition mismatch")


def independent(local):
    if (R/"motion-probe.json").exists():
        q=rec("motion-probe")
        schedule=rec("motion-assignments")
        require(q["authority"]==hashed(R/"motion_probe-authority.json") and
                q["code"]==hashed(ROOT/"training/revision_v21/impulse_analysis.py") and
                schedule["plan"]==hashed(ROOT/"plans/revision-v21-impulse.json"),"Motion prediction changed")
        expected={r["slot"]:(r["group"],r["stage"],r["dose"]) for r in schedule["rows"]}
        require(len(expected)==len(q["charges"])==108 and len(set(expected.values()))==108 and
                expected=={r["slot"]:(r["group"],r["stage"],r["dose"]) for r in q["charges"]},
                "Missing start")
        pairs={(r["group"],r["stage"],r["requested"]) for r in q["pairs"]}
        require(len(pairs)==len(q["pairs"])==72 and pairs=={(g,j,d) for g,j,_ in expected.values()
                for d in (-.0075,.0075)},"Missing intervention contrast")
        if local:
            for trial in q["charges"]:
                path=OUT/"motion_probe/slots"/trial["slot"]
                require(trial["seal"]==hashed(path/"seal.json"),"Motion changed")
                if trial["status"]=="one_step":
                    require(trial["forecast"]==hashed(path/"forecast.json")==load(path/"dose.json")["forecast"]
                         and load(path/"forecast.json")["epoch"]<load(path/"dose.json")["epoch"],
                         "Detached motion prediction")
    if (R/"contrast-sensor.json").exists():
        x=rec("contrast-sensor")
        g=rec("contrast-external")
        schedule=rec("contrast-assignments")
        require(x["authority"]==hashed(R/"contrast_probe-authority.json") and
                g["sensor"]==hashed(R/"contrast-sensor.json") and
                g["reader"]==hashed(ROOT/"training/revision_v21/contrast_audit.py") and
                schedule["plan"]==hashed(ROOT/"plans/revision-v21-contrast.json"),"Contrast isolation")
        require(len(x["rows"])==128 and g["summary"]==grade_summary(g["rows"]),"Incomplete contrast")
        outcomes(schedule["rows"],x["rows"],g,("layout","group","goal","mode","match"),local)
        if local:
            require(x["reference"]==hashed(OUT/"contrast_blind/anonymous.json") and
                    x["proof"]==hashed(OUT/"contrast_blind/consensus.json"),"Changed contrast labels")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--local",action="store_true")
    a=p.parse_args()
    count,skipped=sources(a.local)
    rows=training()
    chosen=screen(rows)
    bindings()
    instruments(a.local)
    ancillary(a.local)
    qualification(a.local)
    independent(a.local)
    print("Verified training and screen. Learned candidate",chosen)
    print("Source comparisons",count,"unavailable local bundles",skipped)
    print("Allocated roles",all_roles(a.local))
    print("No v2.1 confirmation authority in this release.")


if __name__=="__main__":
    main()
