"""Preregistered sensor ablation. No motor changes, collection, or official grades."""
from collections import Counter
import sys
import cv2
from training.revision_v2.contracts import check,digest,load,ROOT
from .contracts import OUT,REPORT,HERE,DESIGN,once
from .journal import bind,verify_authority
from .review_labels import inputs
from .review_context import variants
from .review_isolation import isolated,PROOF
from .review_fit import CAL,BUNDLE

PLAN=ROOT/"plans/revision-v21-review-context.json"
SCHEDULE=REPORT/"contrast-assignments.json"
SENSOR=REPORT/"contrast-sensor.json"
DIR=OUT/"contrast_blind"
READY=DIR/"anonymous.json"
ROLE="contrast_image_diagnostic"
AUTH=REPORT/(ROLE+"-authority.json")
LOCK=REPORT/"context-predictions.json"


def register():
    p=load(PLAN)
    check(p["design"]==digest(DESIGN) and p["role"]==ROLE and p["margins_px"]==[8,24],
          "Wrong setup")
    check(not any(f.exists() for f in (SCHEDULE,READY,AUTH,LOCK,SENSOR)),"Late registration")
    src=[DESIGN,PLAN,CAL,PROOF,BUNDLE/"seal.json",ROOT/"plans/revision-v21-contrast.json",
         REPORT/"review-context.json",REPORT/"review-intervention.json",REPORT/"control-review.json"]
    src.extend(HERE/(k+".py") for k in ("context_shadow","review_context","review_intervention","review",
              "review_labels","reference","review_worker","review_isolation","journal","contracts"))
    print(bind(ROLE,src,dict(name="secondary optical probe",launches=0,attempts=128,training=False,
                    margins=p["margins_px"],before_contrast_registration=True)))


def query(item,judge,margins):
    packet=inputs(item,OUT/"slots"/item["id"])
    result={}
    for margin in (0,*margins):
        label="baseline" if not margin else str(margin)
        if not margin:
            candidate=packet
        else:
            try:
                candidate=variants(packet,margin)[0]["clean_both"]
            except ValueError as exc:
                if str(exc)!="Insufficient orange contour":
                    raise
                result[label]=dict(call="u",prob=None)
                continue
        c,p=judge(candidate)
        result[label]=dict(call=c,prob=p)
    return dict(id=item["id"],seal=item["seal"],calls=result)


def lock():
    check(not any(f.exists() for f in (DIR/"primary.json",DIR/"consensus.json",LOCK,SENSOR)),
          "Closed or exposed panel")
    key=digest(AUTH)
    ctx=verify_authority(ROLE,key)
    src=load(READY)
    verify_authority("contrast_probe",src["authority"])
    check(len(load(SCHEDULE)["rows"])==ctx["attempts"] and
          len({i["id"] for i in src["items"]})==len(src["items"]),"Invalid denominator")
    with isolated() as judge:
        rows=[query(x,judge,ctx["margins"]) for x in src["items"]]
    check(not (DIR/"primary.json").exists(),"Concurrent unblinding")
    once(LOCK,dict(authority=key,source=digest(READY),rows=rows))
    print("Locked optical hypotheses",len(rows),digest(LOCK))


def metrics(rows,key):
    pairs=[(x["reference"],x["calls"][key]["call"]) for x in rows]
    n=Counter(pairs)
    return dict(n=len(rows),known=sum(x!="u" and y!="u" for x,y in pairs),
        accepted=sum(y!="u" for x,y in pairs),abstained=sum(y=="u" for x,y in pairs),
        unavailable=sum(x=="u" for x,y in pairs),positive=sum(x=="s" for x,y in pairs),
        negative=sum(x=="m" for x,y in pairs),called_positive=sum(y=="s" for x,y in pairs),
        found=n["s","s"],false_seats=n["m","s"],missed=n["s","m"],unresolved_seats=n["s","u"],
        table={x+y:n[x,y] for x in "smu" for y in "smu"})


def report():
    pred,primary=load(LOCK),load(SENSOR)
    verify_authority(ROLE,pred["authority"])
    check(pred["source"]==primary["reference"]==digest(READY) and
          digest(DIR/"consensus.json")==primary["proof"],"Changed reference")
    lookup={r["id"]:r for r in pred["rows"]}
    grades={r["id"]:r for r in load(DIR/"consensus.json")["rows"]}
    check(set(lookup)==set(grades)=={r["slot"] for r in primary["rows"] if r["status"]=="withdrawn"},
          "Missing settlement")
    merged=[]
    for r in primary["rows"]:
        if r["status"]!="withdrawn":
            continue
        k=r["slot"]
        check(r["seal"]==grades[k]["seal"]==lookup[k]["seal"],"Detached call")
        merged.append(dict(id=k,calls=lookup[k]["calls"],reference=grades[k]["consensus"],
                    eligible=r["W"] is True and r["O"] is True,group=r["group"],
                    condition=r["mode"]+"-"+r["layout"]))
    def stats(subset):
        return {k:metrics(subset,k) for k in ("baseline","8","24")}
    def family(rows,starts):
        good=[x for x in rows if x["eligible"]]
        return dict(starts=starts,settled=stats(rows),eligible=stats(good),parents=len({x["group"] for x in good}))
    groups={name:family([x for x in merged if x["condition"]==name],sum(
           r["mode"]+"-"+r["layout"]==name for r in primary["rows"])) for name in primary["families"]}
    summary=family(merged,len(primary["rows"]))
    once(REPORT/"context-transfer.json",dict(lock=digest(LOCK),sensor=digest(SENSOR),groups=groups,
            summary=summary,scope="Secondary diagnostic. Ineligible as an operational review or a revised grade."))
    print(summary["eligible"])


if __name__=="__main__":
    cv2.setNumThreads(1)
    {"register":register,"lock":lock,"report":report}[sys.argv[1]]()
