"""Read-only checks on the separately registered continuation of ReviseWAM 2.1."""
from collections import Counter
from math import ceil, isclose
from statistics import mean,median
import argparse
if __package__:
    from .check_feedback21 import R,OUT,ROOT,need,load,report,sha,bound,raw,source_checks,assignments,envelope_checks
else:
    from check_feedback21 import R,OUT,ROOT,need,load,report,sha,bound,raw,source_checks,assignments,envelope_checks

OPENING=OUT/"opening"
FACE=OUT/"face"
TIMING=OUT/"entry_timing"
ARMS=("arrival","constant","conditioned")
STAGE,STRESS,LIVE="face_stage","face_resolution","face_live"


def lineage():
    rows=assignments()
    old=len(rows)
    seen={tuple(r["jitter"]):r["role"] for r in rows.values()}
    groups={r["group"]:r["role"] for r in rows.values()}
    for name,plan in (("opening","opening"),("face","face"),("timing","entry-timing"),("gate","handoff-live")):
        m=report(name+"-assignments")
        p=ROOT/("plans/revision-v21-"+plan+".json")
        need(m["plan"]==sha(p) and load(p)["confirmation"] is False,"Unbound plan")
        for r in m["rows"]:
            i,k,g,s=r["slot"],r["role"],r["group"],tuple(r["jitter"])
            need(i not in rows and seen.setdefault(s,k)==k and groups.setdefault(g,k)==k,"Shared evidence")
            rows[i]=r
    counts=Counter(t["role"] for t in list(rows.values())[old:])
    need(counts==dict(opening_practice=24,opening_comparison=72,face_stage=48,face_resolution=64,face_live=64,
                      entry_timing=24,handoff_live=64),"Changed extension")
    for k in ("opening_practice","opening_comparison","face-allocation","face-freeze","entry_timing","handoff_live"):
        need(report(k+"-authority")["context"]["confirmation"] is False,"Confirmation opened")
    print("Disjoint additional assignments",dict(counts))
    return rows


def close(a,b):
    return isclose(a,b,abs_tol=1e-7,rel_tol=1e-10)


def check_practice(table,local):
    f=report("opening-fit")
    bound(f,"authority","opening_practice-authority")
    orig=report("carry-fit")
    solution=f["solver"]
    records=f["rows"]
    need(len(records)==24 and {r["slot"] for r in records}=={i for i,r in table.items() if r["role"]=="opening_practice"},
         "Practice reused")
    supported=[r for r in records if "error_mm" in r]
    need(len(supported)==solution["n"]==f["replica"]["n"]>=18 and
         len({r["group"] for r in supported})==solution["parents"]>=9 and
         all(r["group"]==table[r["slot"]]["group"] for r in records),"Insufficient practice")
    need(f["bundles"]["arrival"]==orig["bundles"]["conditioned"] and
         f["delta_mm"]["arrival"]==orig["delta_mm"]["conditioned"],"Wrong arrival calibration")
    # Solve the centered two-regressor ridge again with scalar sufficient statistics.
    x,y,z=([r["x"][j] for r in supported] for j in (0,1,2))
    need(all(v==1. for v in x),"Missing intercept")
    t=[-r["error_mm"] for r in supported]
    def standard(a):
        mu=mean(a)
        sd=max(.01,mean((v-mu)**2 for v in a)**.5)
        return mu,sd,[(v-mu)/sd for v in a]
    my,sy,u=standard(y)
    mz,sz,v=standard(z)
    dot=lambda a,b:sum(l*r for l,r in zip(a,b,strict=True))
    a,b,c=1+dot(u,u),dot(u,v),1+dot(v,v)
    d,e=dot(u,t),dot(v,t)
    cy=(c*d-b*e)/(a*c-b*b)/sy
    cz=(a*e-b*d)/(a*c-b*b)/sz
    for variant,values in (("constant",[mean(t),0.,0.]),("conditioned",[mean(t)-my*cy-mz*cz,cy,cz])):
        for j,want in enumerate(values):
            need(close(want,solution["delta_mm"][variant][j]) and close(want,f["replica"][variant][j]) and
                 close(want+f["delta_mm"]["arrival"][j],f["delta_mm"][variant][j]),"Wrong coefficients")
    lock=report("opening_comparison-authority")
    need(lock["context"]["bundles"]==f["bundles"] and
         lock["sources"]["reports/revision-v21-20261214/opening-fit.json"]==sha(R/"opening-fit.json"),
         "Wrong frozen fit")
    if local:
        for row in records:
            i=row["slot"]
            folder=OPENING/"slots"/i
            raw(folder,row["seal"])
            info=load(folder/"outcome.json")
            need(load(folder/"started.json")["authority"]==f["authority"] and
                 "settled" not in info["boundaries"] and not (OPENING/"audit_only"/(i+".json")).exists() and
                 info["carry_bundle"]==f["bundles"]["arrival"] and
                 info["finished"]<f["frozen_ns"],"Practice contains evaluation outcome")
            if "wire" in row:
                k=info["request"]
                t=info["request_exposure"]
                need(info["ticks"]==k+1 and 0<=k-t<=2 and t-info["boundaries"]["arrival"]!=90 and
                     (folder/"request-wrist.png").is_file(),"Post-event exposure")
        for k in ARMS:
            folder=OUT/"carry"/"conditioned" if k=="arrival" else OPENING/k
            need(sha(folder/"bundle.json")==f["bundles"][k],"Wrong bundle")
            for p,h in load(folder/"bundle.json").items():
                need(sha(folder/p)==h,"Changed motor file")
    print("Independent scalar solution from practice",len(supported),"of",len(records))


def motor(table,local):
    calls=report("opening-predictions")
    s=report("opening-sensor")
    e=report("opening-external")
    f=report("opening-fit")
    bound(calls,"authority","opening_comparison-authority")
    bound(calls,"freeze","inspector-matched-freeze-authority")
    bound(s,"forecasts","opening-predictions")
    bound(s,"fit","opening-fit")
    bound(e,"sensor","opening-sensor")
    need(f["frozen_ns"]<calls["locked_ns"]<s["closed_ns"]<e["scored_ns"],"Late adaptation or missing lock")
    envelope_checks(e["rows"],s["rows"])
    rx={r["id"]:r for r in calls["rows"]}
    rows=e["rows"]
    need(len(rows)==len(calls["rows"])==len(rx)==72 and set(rx)=={r["slot"] for r in rows}==
         {i for i,v in table.items() if v["role"]=="opening_comparison"},"Missing execution")
    wires={r["wire"] for r in f["rows"] if "wire" in r}
    for r in rows:
        i=r["slot"]
        p=rx[i]
        need(r["seal"]==p["seal"] and r["calls"]=={k:v["call"] for k,v in p["calls"].items()} and
             r["independent"]==p["independent"] and (r["status"]=="withdrawn")==bool(r["calls"]) and
             all(table[i][k]==r[k] for k in ("variant","mode","layout","goal","match","group")),
             "Revised sensor or assignment")
        need((r["Y"] is True)==(all(r[k] is True for k in "LCAOW") and r["calls"].get("visual")=="s")
             and r["preopening_wire"] not in wires,"Credit or fit collision")
        if local:
            folder=OPENING/"slots"/i
            raw(folder,r["seal"])
            start=load(folder/"started.json")
            info=load(folder/"outcome.json")
            need(start["authority"]==calls["authority"] and f["frozen_ns"]<start["started_ns"]<calls["locked_ns"]
                 and not info["assistance"] and not info["engineered_control"] and
                 info["carry_bundle"]==f["bundles"][r["variant"]],"Wrong control input")
            if r["audit"]["scored"]:
                need(sha(OPENING/"audit_only"/(i+".json"))==r["audit"]["source"],"Detached external grade")
    groups={}
    for r in rows:
        groups.setdefault((r["group"],r["mode"],r["layout"]),{})[r["variant"]]=r
    need(len(groups)==24 and all(set(d)==set(ARMS) for d in groups.values()),"Missing treatment")
    for record,key in ((s,"Y"),(e,"physical")):
        result=record["summary"]
        wins=Counter()
        for mode in ("free","flat2"):
            cases=[d for (_,m,_),d in groups.items() if m==mode]
            matched=[d for d in cases if all(r["matched"] for r in d.values())]
            q=result[mode]
            need(len(cases)==12 and q["matched"]==len(matched),"Wrong coverage")
            for k in ARMS:
                a=q["arms"][k]
                need(a["seats"]==sum(g[k][key] is True for g in cases) and
                     a["unknown"]==sum(g[k][key] is None for g in cases),"Wrong motor score")
            for field in ("request_mm","arrival_mm"):
                available=[g for g in matched if all(x[field] is not None for x in g.values())]
                need(len(available)==q[field]["stable"],"Changed optical coverage")
                for k in ARMS:
                    metric=q[field]["metrics"][k]
                    need(metric["coverage"]==sum(d[k][field] is not None for d in cases) and
                         (close(metric["mae"],mean(abs(g[k][field]) for g in available)) if available else
                          metric["mae"] is None),"Wrong optical estimate")
            for k in ARMS[:2]:
                need(q["paired"][k]==dict(gains=sum(g["conditioned"][key] is True and g[k][key] is False for g in matched),
                    losses=sum(g[k][key] is True and g["conditioned"][key] is not True for g in matched)),"Wrong pairing")
            if mode=="flat2":
                wins.update(g["conditioned"]["group"] for g in matched if g["conditioned"][key] is True and
                            all(g[k][key] is False for k in ARMS[:2]))
        n=sum(v==2 for v in wins.values())
        need(n==result["both_racks"] and result["repeated"]==(n>=2 and result["free"]["matched"]==12 and
             result["free"]["paired"]["arrival"]["losses"]==0),"Changed repeated gain")
    print("Pre-opening comparison",len(rows),"starts",sum(r["physical"] for r in rows),"seated across all arms")


def film(table,local):
    p=report("opening-replay")
    m=report("opening-video")
    bound(p,"authority","opening_comparison-authority")
    bound(m,"authority","opening-film-authority")
    bound(m,"replay","opening-replay")
    bound(m,"audit","opening-external")
    ids={i for i,r in table.items() if r["role"]=="opening_comparison" and r["draw"]==0}
    need(len(ids)==len(p["rows"])==12 and p["overrides"]==0 and ids=={r["slot"] for r in p["rows"]}==
         {i for t in m["chapters"] for i in t["slots"]} and m["film"]==sha(R/"opening-comparison.mp4"),
         "Wrong movie population")
    data={r["slot"]:r for r in report("opening-sensor")["rows"]}
    for r in p["rows"]:
        i=r["slot"]
        need(data[i]["seal"]==r["seal"] and data[i]["commands"]==r["commands"],"Replay count")
        if local:
            f=OPENING/"slots"/i
            need(r["motor"]==sha(f/"motor.bin") and r["exposure_index"]==sha(f/"exposures.json"),"Replay detached")
    need(p["exact_decisions"]==sum(r["commands"] for r in p["rows"]),"Lost command")
    print("Replayed film decisions",p["exact_decisions"])


def displacement(p,z,span):
    extra=max(0.,p[7]-p[6]-span)
    return max(extra,abs(p[2]-z)+.5*extra)


def visual_fit(table,local):
    f=report("face-fit")
    known=[r["pose"] for r in f["rows"] if r["reference"]=="s" and r["pose"] is not None]
    z=median(r[2] for r in known)
    span=median(r[7]-r[6] for r in known)
    q=sorted(displacement(r,z,span) for r in known)
    need(f["n"]==len(f["rows"])==48 and len(known)==f["supported_positive"]>=8 and
         f["reference"]==[z,span,max(.1,q[ceil(.9*(len(q)-1))])] and f["refit_exact"],"Face fit changed")
    original=report("capture-inventory")["records"]
    need({r["seal"] for r in f["rows"]}=={x["seal"] for x in original.values() if x["role"]=="judge_fit"},
         "Reference includes non-training images")
    if local:
        source=OUT/"review/judge_fit/consensus.json"
        labels={x["seal"]:x["consensus"] for x in load(source)["rows"]}
        need(sha(source)==f["blind"] and all(labels[r["seal"]]==r["reference"] for r in f["rows"]),"Not blind")
        need(sha(FACE/"visual.npz")==f["visual_sha"]==sha(OUT/"inspector/frozen/visual.npz") and
             sha(FACE/"optical.npz")==f["value_sha"],"Different reviewer weights")
    print("Blind visual calibration",len(known),"positive surfaces")


def review(table,role,local):
    p=report(role+"-predictions")
    s=report(role+"-sensor")
    a=report(role+"-external")
    bound(p,"authority",role+"-authority")
    bound(p,"freeze","face-freeze-authority")
    bound(s,"forecasts",role+"-predictions")
    bound(a,"sensor",role+"-sensor")
    need(p["locked_ns"]<s["closed_ns"]<a["scored_ns"],"Unsealed physical grade")
    expected={i for i,r in table.items() if r["role"]==role}
    need(len(s["rows"])==len(a["rows"])==len(p["attempts"])==len(expected) and
         expected=={r["id"] for r in s["rows"]},"Lost case")
    lookup={r["id"]:r for r in p["rows"]}
    need(len(lookup)==len(p["rows"]) and set(lookup)=={r["id"] for r in s["rows"] if r["status"] in ("withdrawn","staged")},
         "Missing RGB call")
    z,span,guard=report("face-fit")["reference"]
    original=report("capture-inventory")["records"]
    portraits={tuple(x["images"]["review"]) for x in original.values() if x["role"] in
               ("judge_fit","inspector_fit") and "review" in x["images"]}
    for m,r,x in zip(p["attempts"],s["rows"],a["rows"],strict=True):
        i=r["id"]
        need(all(r[k]==v for k,v in m.items()) and all(x[k]==v for k,v in r.items()) and
             all(r[k]==table[i][k] for k in ("layout","group")),"Reassigned evidence")
        if i in lookup:
            j=lookup[i]
            b=j["broad"]
            vote="m" if b=="m" else "u"
            if j["optics"] is not None and b!="m":
                d=displacement(j["optics"],z,span)
                if d>1.5+guard:
                    vote="m"
                elif b=="s" and d<1.5-guard:
                    vote="s"
            need(j["seal"]==r["seal"] and j["face"]==vote and r["calls"]==dict(face=vote,broad=b),
                 "Revised call")
        else:
            need(not r["eligible"] and not x["physical"],"Unknown release credited")
        if local:
            f=FACE/("slots" if role==LIVE else "pairs")/i
            raw(f,r["seal"])
            start=load(f/"started.json")
            need(start["authority"]==p["authority"] and start["started_ns"]<p["locked_ns"],"Late trial")
            if i in lookup:
                checks=load(f/"seal.json")
                need(tuple(checks[k] for k in ("settled-comparison.png","settled-workspace.png")) not in portraits,
                     "Duplicate fit pair")
                need(sha(FACE/"audit_only"/(i+".json"))==x["audit"],"Detached audit")
    if role!=STRESS:
        outcomes=[]
        for l,rack in s["results"].items():
            rows=[r for r in s["rows"] if r["layout"]==l and r["eligible"]]
            need(len({r["group"] for r in rows})==rack["eligible_parents"],"Wrong sample size")
            for k in ("broad","face"):
                m=rack[k]
                pairs=[(r["calls"][k],r["reference"]) for r in rows if r["reference"] in ("s","m")
                       and r["calls"][k] in ("s","m")]
                n=len(pairs)
                seats=sum(y=="s" for _,y in pairs)
                ok=(len(rows)>=16 and n>=.8*len(rows) and sum(c==y for c,y in pairs)>=.9*n and
                    min(seats,n-seats)>=3 and ("s","m") not in pairs)
                need(ok==m["passed"] and m["known"]==n and m["n"]==len(rows),"Wrong qualification")
            outcomes.append(rack["face"]["passed"] and rack["eligible_parents"]>=16)
        need(set(s["results"])=={"IO","OI"} and s["passed"]==all(outcomes),"Unexpected review gate")
        if local:
            d=FACE/role
            need(sha(d/"consensus.json")==s["reference"] and
                 (d/"primary.json").stat().st_mtime_ns>p["locked_ns"],"Blind order")
            by={r["id"]:r for r in load(d/"consensus.json")["rows"]}
            need(set(by)==set(lookup) and all(r["reference"]==by[r["id"]]["consensus"] for r in s["rows"]
                 if r["id"] in lookup),"Changed visual reference")
    else:
        need(not s["passed"] and s["reference"] is None and len({r["group"] for r in s["rows"]})==32,
             "Stress test cannot qualify")
        for r in s["rows"]:
            g=table[r["id"]]
            need(abs(abs(g["shim_mm"]-1.5)*1000-g["band_um"])<1e-7 and g["band_um"] in (50,100,250,500),
                 "Wrong stress distances")
    print(role,len(expected),"starts,",len(lookup),"image decisions, sensor gate",s["passed"])


def handoff(table,role,local):
    x=report(role+"-entry-predictions")
    y=report(role+"-entry-assessment")
    bound(x,"authority",role+"-authority")
    bound(x,"calibration","foreground-calibration")
    bound(y,"source",role+"-entry-predictions")
    ids={i for i,r in table.items() if r["role"]==role}
    need(len(x["attempts"])==y["attempts"]==len(ids) and {v["id"] for v in x["attempts"]}==ids,
         "Attempt loss")
    known={(r["id"],r["sample"]) for r in x["rows"]}
    need(len(known)==len(x["rows"])==len(y["rows"]) and all(i in ids for i,_ in known),"Repeated exposure")
    for a,r in zip(x["rows"],y["rows"],strict=True):
        need(all(r[k]==v for k,v in a.items()) and all(table[a["id"]][k]==r[k] for k in ("group","mode","layout")),
             "Edited handoff")
        need(r["checked"]["accepted"] is not True or r["veto_ok"] and r["multi"]["accepted"] is True,
             "Lost veto")
    if local:
        base=FACE if role==LIVE else TIMING
        reference=TIMING/"reads"/role
        need(sha(reference/"reference.json")==y["reference"] and
             x["locked_ns"]<(reference/"votes.json").stat().st_mtime_ns,"Changed handoff reading")
        for r in x["attempts"]:
            d=base/"slots"/r["id"]
            raw(d,r["seal"])
            info=load(d/"outcome.json")
            need(load(d/"started.json")["authority"]==x["authority"] and info["source"]=="actor" and
                 not info["assistance"],"Unauthorized action")
            if role!=LIVE:
                need("withdrawal" not in info["boundaries"] and "place_entry" not in info and
                     not (base/"audit_only"/(r["id"]+".json")).exists(),"Unauthorized placement")
                if "early" in info:
                    need(24<=info["boundaries"]["arrival"]-info["early"]<=26,"Wrong interruption")
    for k,arms in y["statistics"].items():
        rows=[r for r in y["rows"] if r["mode"]+"_"+r["sample"]==k]
        for name,m in arms.items():
            accepted=lambda r:(r[name] if name=="incumbent" else r[name]["accepted"]) is True
            need(len(rows)==m["reached"] and sum(r["valid"] is True and accepted(r) for r in rows)==m["accepted_valid"]
                 and sum(r["valid"] is False and accepted(r) for r in rows)==m["false_accept"] and
                 sum(r["valid"] is None and accepted(r) for r in rows)==m["unknown_accepted"],"Wrong acceptance")
    print(role,"handoff observations",len(known))



def check_gate_proof(table):
    d=report("opening-diagnosis")
    a=report("opening-handoff-shadow")
    g=report("gate-isolation")
    live=report("handoff_live-authority")["context"]
    need(sha(ROOT/"training/revision_v21/opening_diagnosis.py")==d["source"] and
         sha(ROOT/"training/revision_v21/entry_readback.py")==a["source"] and
         sha(ROOT/"training/revision_v21/gate_adapter.py")==g["adapter"],"Changed shadow software")
    bound(a,"fit","foreground-fit")
    bound(a,"calibration","foreground-calibration")
    bound(g,"source","opening-handoff-shadow")
    need(g["wire_bytes"]==1280*960*3*2+5*9*4 and live["n"]==64 and
         report("foreground-challenge")["summary"]["flat2"]["arrival"]["checked"]["passed"],"Wrong family")
    source={t["slot"]:t for t in report("opening-sensor")["rows"] if t["variant"]=="conditioned"}
    refs={r["slot"]:r for r in d["rows"]}
    ids=[]
    need(len(source)==len(refs)==len(a["rows"])==len(g["rows"])==24 and set(source)==set(refs),"Shadow population")
    for first,second in zip(a["rows"],g["rows"],strict=True):
        i=first["slot"]
        need(first["seal"]==source[i]["seal"]==refs[i]["seal"] and first["legacy"]==source[i]["A"] and
             all(second[k]==first[k] for k in ("checked","verified","slot","distance","radius")),
             "H2 replay discrepancy")
        if first["checked"] is True and first["legacy"] is False and refs[i].get("in_band") is True:
            need(table[i]["mode"]=="flat2" and first["verified"] and first["distance"]+first["radius"]<=10.,
                 "Invalid evidence for the supplied setup")
            ids.append(i)
    need(len(ids)>=2 and ids==live["differences"],"Wrong basis")
    print("Gate isolated reproduction",len(source),"prior supported disagreements",len(ids))


def gate(table,local):
    p=report("gate-predictions")
    s=report("gate-sensor")
    a=report("gate-external")
    bound(p,"authority","handoff_live-authority")
    bound(p,"freeze","face-freeze-authority")
    bound(s,"forecasts","gate-predictions")
    bound(a,"sensor","gate-sensor")
    need(p["locked_ns"]<s["closed_ns"]<a["scored_ns"],"Scoring out of order")
    envelope_checks(a["rows"],s["rows"])
    incident=report("gate-readback-incident")
    bound(incident,"predictions","gate-predictions")
    bound(incident,"allocation","gate-assignments")
    bound(incident,"replay","gate-replay")
    need(incident["reruns"]==incident["missing_starts"]==0 and
         incident["seals"]=={r["id"]:r["seal"] for r in p["rows"]},"Readback restart lost a case")
    votes={r["id"]:r for r in p["rows"]}
    need(len(votes)==len(p["rows"])==len(s["rows"])==64 and
         set(votes)=={i for i,c in table.items() if c["role"]=="handoff_live"}=={r["slot"] for r in s["rows"]},
         "Incomplete gate assessment")
    calibration={z["calibration"] for z in report("gate-isolation")["rows"]}
    trained=report("opening-fit")["bundles"]["conditioned"]
    groups={}
    for r in a["rows"]:
        i=r["slot"]
        entry=table[i]
        need(all(entry[k]==r[k] for k in ("group","match","gate","mode","goal","layout","draw")) and
             entry["mode"]=="flat2" and entry["gap"]==16 and entry["goal"]==[0,13],"Other treatment")
        v=votes[i]
        need(v["seal"]==r["seal"] and (v["verdict"] is not None)==(r["status"]=="withdrawn"),"Detached review")
        eligible=all(r[sig] is True for sig in "LCAOW")
        need((r["Y"] is True)==(eligible and v["verdict"] is not None and v["verdict"]["face"]=="s"),"Credit drift")
        d=r["decision"]
        if d is not None:
            need(d["assigned"]==r["gate"] and d["calibration"] in calibration and d[d["assigned"]]==d["used"]==r["A"]
                 and d["decided_ns"]<p["locked_ns"] and
                 (d["checked"] is not True or d["verified"] and d["distance"]+d["radius"]<=10.),
                 "Gate override")
        else:
            need(not r["physical"] and r["A"] is not True,"Unobserved admission")
        groups.setdefault((r["group"],r["layout"]),{})[r["gate"]]=r
        if local:
            folder=OUT/"handoff_live/slots"/i
            raw(folder,r["seal"])
            started=load(folder/"started.json")
            info=load(folder/"outcome.json")
            need(started["authority"]==p["authority"] and info["carry_bundle"]==trained and
                 not info["engineered_control"] and info["assistance"]==0 and
                 info["finished"]<p["locked_ns"],"Unauthorized motor")
            if d:
                need(load(folder/"admission.json")==d and started["started_ns"]<d["decided_ns"]<info["finished"]
                     and d["tick"]==info["boundaries"]["arrival"] and
                     (d["used"] is True)==("place_entry" in info),"Illegal handoff")
            if r["audit"]["scored"]:
                need(sha(OUT/"handoff_live/audit_only"/(i+".json"))==r["audit"]["source"],"Wrong grade")
    need(len(groups)==32 and len({g for g,_ in groups})==16 and
         all(set(pair)=={"legacy","checked"} for pair in groups.values()),"Missing pair")
    for src,k in ((s,"Y"),(a,"physical")):
        summary=src["summary"]
        for layout in ("IO","OI","both"):
            block=summary[layout]
            q=[pair for (_,l),pair in groups.items() if layout=="both" or l==layout]
            valid=[pair for pair in q if all(r["matched"] for r in pair.values())]
            gains=Counter(d["checked"]["group"] for d in valid if d["checked"][k] is True and d["legacy"][k] is False)
            lost=sum(d["checked"][k] is not True and d["legacy"][k] is True for d in valid)
            need(len(valid)==block["matched"] and sum(gains.values())==block["gains"] and block["losses"]==lost and
                 block["both"]==sum(n==2 for n in gains.values()),"Pair count mismatch")
            for variant in ("legacy","checked"):
                x=block["arms"][variant]
                rows=[pair[variant] for pair in q]
                passed=[r for r in rows if r["A"] is True]
                extra=[r for r in passed if r["decision"]["legacy"] is not True]
                need(len(rows)==x["n"] and len(passed)==x["entered"] and
                     x["seats"]==sum(r[k] is True for r in rows) and x["beyond_legacy"]==len(extra) and
                     x["seated_beyond_legacy"]==sum(r[k] is True for r in extra) and
                     x["invalid_accepted"]==sum(r["measurement"]["valid"] is False for r in passed) and
                     x["unmeasured_accepted"]==sum(r["measurement"]["valid"] is None for r in passed),
                     "Gate performance mismatch")
        need(summary["repeated"]==(summary["both"]["both"]>=2 and all(
             summary[l]["gains"]>=summary[l]["losses"] for l in ("IO","OI"))),"Gate repeatability changed")
    proof=report("gate-replay")
    bound(proof,"authority","handoff_live-authority")
    m=report("gate-video")
    bound(m,"audit","gate-external")
    bound(m,"authority","gate-film-authority")
    bound(m,"replay","gate-replay")
    first={r["slot"]:r for r in a["rows"] if r["draw"]==0}
    need(sha(R/"gate-comparison.mp4")==m["film"] and len(first)==len(proof["rows"])==4 and
         {i for c in m["chapters"] for i in c["slots"]}==set(first)=={r["slot"] for r in proof["rows"]} and
         all(first[r["slot"]]["commands"]==r["commands"] and first[r["slot"]]["seal"]==r["seal"]
             for r in proof["rows"]) and proof["exact_decisions"]==sum(r["commands"] for r in first.values())
         and proof["overrides"]==0,"Film custody")
    # The first parent is the registered film. Preserve all of the other
    # observations where the live choice differed, including the failure.
    examples={r["slot"]:r for r in a["rows"] if r["gate"]=="checked" and
              (r["decision"] is None or (r["A"] is True and r["decision"]["legacy"] is not True))}
    root=R/"handoff-examples"
    need({folder.name for folder in root.iterdir()}==set(examples),"Incomplete handoff examples")
    for slot,row in examples.items():
        folder=root/slot
        need(sha(folder/"seal.json")==row["seal"],"Unbound handoff example")
        seal=load(folder/"seal.json")
        files=(("lift-wrist.png","outcome.json") if row["decision"] is None else
               ("arrival-comparison.png","settled-comparison.png","settled-workspace.png"))
        need(all(sha(folder/name)==seal[name] for name in files),"Example differs from original capture")
    print("Supported gate executions",len(votes),"movie decisions",proof["exact_decisions"],
          "additional cases with original frames",len(examples))


def full_inventory(table,local):
    prior=report("capture-inventory")
    rows=prior["records"]
    seen=set(rows)
    groups={r["group"] for r in rows.values()}
    encoded=Counter()
    for r in rows.values():
        encoded[r["role"]]+=1
    endpoint_sources={
        "opening_practice":(report("opening-fit")["rows"],"slot",OPENING/"slots"),
        "opening_comparison":(report("opening-sensor")["rows"],"slot",OPENING/"slots"),
        "entry_timing":(report("entry_timing-entry-predictions")["attempts"],"id",TIMING/"slots"),
        "handoff_live":(report("gate-sensor")["rows"],"slot",OUT/"handoff_live/slots")}
    for role in (STAGE,LIVE,STRESS):
        endpoint_sources[role]=(report(role+"-predictions")["attempts"],"id",FACE/("slots" if role==LIVE else "pairs"))
    hidden={"judge_fit","inspector_fit"}
    train_frames={h for r in rows.values() if r["role"] in hidden for h in r["images"]["review"]}
    practice_frames={h for r in rows.values() if r["role"]=="carry_practice" for h in r["images"]["carry"]}
    review_pairs=0
    motor_pictures=set()
    for role,(records,k,root) in endpoint_sources.items():
        for r in records:
            i=r[k]
            need(table[i]["role"]==role and i not in seen and len(r["seal"])==64,"Missing or duplicate record")
            encoded[role]+=1
            seen.add(i)
            groups.add(table[i]["group"])
            if local:
                folder=root/i
                begin=load(folder/"started.json")
                need(begin["slot"]==i and begin["role"]==role and sha(folder/"seal.json")==r["seal"],
                     "Changed local record")
                files=load(folder/"seal.json")
                need(files["started.json"]==sha(folder/"started.json"),"Changed assignment")
                if "settled-comparison.png" in files:
                    need(role not in ("opening_practice","entry_timing") and
                         files["settled-comparison.png"] not in train_frames and files["settled-workspace.png"] not in train_frames,
                         "Reviewer training image in assessment")
                    review_pairs+=1
                for frame in ("lift-wrist.png","arrival-wrist.png","request-wrist.png"):
                    if frame not in files:continue
                    (practice_frames if role=="opening_practice" else motor_pictures).add(files[frame])
    need(set(table)==seen and len(groups)==len({tuple(r["jitter"]) for r in table.values()}),
         "Incomplete run record")
    if local:
        need(practice_frames.isdisjoint(motor_pictures),"Reused motor exposure")
        print("Additional settled pairs compared to dedicated training frames",review_pairs)
    total=dict(started=len(seen),sealed=len(seen)-1,charged_incomplete=1,reset_groups=len(groups),
               roles=dict(encoded),confirmation_starts=0)
    print("All schedules",total["started"],"starts",total["sealed"],"seals",total["reset_groups"],"groups")
    return total


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--local",action="store_true")
    p.add_argument("--through",choices=("fit","motor","film","stage","precision","timing","live","all"),default="all")
    a=p.parse_args()
    table=lineage()
    print("Recorded source bindings, unavailable local references",source_checks(a.local))
    check_practice(table,a.local)
    visual_fit(table,a.local)
    check_gate_proof(table)
    if a.through=="fit":return
    motor(table,a.local)
    if a.through=="motor":return
    film(table,a.local)
    if a.through=="film":return
    review(table,STAGE,a.local)
    if a.through=="stage":return
    review(table,STRESS,a.local)
    if a.through=="precision":return
    handoff(table,"entry_timing",a.local)
    if a.through=="timing":return
    if report(STAGE+"-sensor")["passed"]:
        review(table,LIVE,a.local)
        handoff(table,LIVE,a.local)
    else:
        need(not (R/(LIVE+"-authority.json")).exists(),"Live arm after a failed screen")
    if a.through=="live":return
    gate(table,a.local)
    full_inventory(table,a.local)
    print("Continuation records verified. M5 remains sealed.")


if __name__=="__main__":
    main()
