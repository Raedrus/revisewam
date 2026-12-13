"""Finalize evidence without changing inputs. Re-run to verify nested receipt chains."""
import re
from .protocol import (ROOT,HERE,PLAN,RUN,FIT,PRACTICE,OUT,REPORT,checked,
                       require,verify,read,hashes,digest,ledger)
from .sensors import store
from training.revision_discovery.data import checked_save
from training.revision_study.registry import verify_parents


def verify_links(master):
    full=master.read_text()
    for p in (PLAN,HERE/"README.md",REPORT/"README.md",REPORT/"methods.md",master):
        doc=p.read_text()
        if p==master:
            doc=full.split("<!-- page: s21-35 -->")[1].split("<!-- page: s22 -->")[0]
        for url in re.findall(r'\]\(([^)]*)\)',doc):
            target,_,fragment=url.partition("#")
            if (p.parent/target).resolve()!=REPORT/"SHA256SUMS":
                require(not target or (p.parent/target).exists(),url)
            if fragment and (not target or target.endswith(master.name)):
                require(f'id="{fragment}"' in full,url)


def nested(spec):
    verify(ROOT,ledger(REPORT/"parent-v1.27.sha256"))
    verify(ROOT,read(RUN/"reporting-sources.json")["sources"])
    verify(ROOT,read(PRACTICE/"verification.json")["files"])
    verify(PRACTICE,read(PRACTICE/"issued.sha256.json"))
    verify(FIT,read(FIT/"input.json"))
    verify(FIT,read(FIT/"artifacts.json"))
    require(read(FIT/"readback.json")["audit"]["models"]==45,"Incomplete endpoints")
    for path in (*list((PRACTICE/"starts").iterdir()),*list((PRACTICE/"trials").iterdir())):
        verify(path,read(path/"receipt.json"))
    for path in ("evaluated","measurements"):
        verify(ROOT,read(OUT/(path+".json")))
    verify(OUT,read(OUT/"decisions.sha256.json"))
    for j in spec["scenes"]:
        d=OUT/"starts"/j["scene_id"]
        verify(d,read(d/"receipt.json"))
        for x in j["jobs"]:
            t=x["trial"]
            for key in ("live","audit/transport"):
                d=OUT/key/t
                verify(d,read(d/"receipt.json"))
            d=OUT/"audit/instrumentation"/t
            verify(d,read(d/"trace.json")["files"])
            verify(OUT,read(OUT/"audit/attempts"/t/"receipt.json")["files_sha256"])


def main():
    spec=checked()
    nested(spec)
    master=ROOT/"REVISEWAM_ARCHITECTURE_MASTER.md"
    verify_links(master)
    require(digest(ROOT/"REVISE_ARCHITECTURE_MASTER.pdf")==digest(
        ROOT/"outputs/revision-study-baseline-v1.8-20261212/REVISE_ARCHITECTURE_MASTER.pdf"),"PDF drift")
    decision=read(REPORT/"summary.json")
    independent=read(REPORT/"independent.json")
    evidence=read(REPORT/"boundary.json")
    protocol=read(RUN/"protocol.json")
    require({str(k):v for k,v in verify_parents().items()}==protocol["parent_models"],"Parent drift")
    require(independent["terminal_checks"]==decision["attempts"]==spec["count"]==432 and
            independent["exact"] and independent["gates"]==decision["gates"],"Independent grading")
    require(evidence["original_scores"]==432 and evidence["exact"] and
            evidence["retrospective_menus"]==sum(r["observed_n"] for r in decision["seeds"]),"Coverage")
    wire=read(REPORT/"wire-replay.json")
    require(wire["all_bytes_exact"] and wire["issue_sha256"]==digest(OUT/"decisions.json")
            and wire["wrapper"]==digest(HERE/"grade_json.py"),"Wire replay")
    require(read(OUT/"readback.json")["seed_arm_menus"]==1728 and
            read(REPORT/"retrieval.json")["verified_lookups"]==1296,"Issue/lookup coverage")
    roles=read(REPORT/"roles-audit.json")
    require(roles["overlap"]==roles["practice_placements"]==0 and
            roles["roles"]["adaptation"]["trials"]==54 and roles["roles"]["evaluation"]["trials"]==432,
            "Split verification")
    require(read(RUN/"reporting-sources.json")["time_ns"]<roles["times_ns"]["evaluation_begin"],"Late reducer")
    require(not list(RUN.rglob(".partial-*")),"Incomplete receipt")
    closed=RUN/"closed.json"
    sha=REPORT/"SHA256SUMS"
    paths=[master,PLAN,HERE/"README.md",*HERE.rglob("*.py"),*REPORT.glob("*"),
           *RUN.glob("*.json"),*FIT.glob("*.json"),*PRACTICE.glob("*.json"),
           *OUT.glob("*.json"),*(OUT/"logs").glob("*")]
    files=hashes([p for p in paths if p.is_file() and p not in (closed,sha)])
    store(closed,dict(files=files,practice=54,practice_placements=0,attempts=432,draws=8,
                       confirmation_opened=False,adapted="G only",promoted=False,
                       gates=decision["gates"],useful=decision["useful"]))
    verify(ROOT,read(closed)["files"])
    files.update(hashes([closed]))
    checked_save(sha,"".join(f"{files[k]}  {k}\n" for k in sorted(files)).encode())
    verify(ROOT,ledger(sha))
    print("Verified",len(files),"ledger entries and nested bundles for 54 starts and 486 motions")


if __name__=="__main__":
    main()
