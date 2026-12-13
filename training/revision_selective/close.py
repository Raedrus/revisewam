"""Seal report and raw evidence with independent nested verification."""
import re
from training.revision_discovery.data import checked_save
from training.revision_study.registry import verify_parents
from .protocol import (ROOT,RUN,CAL,OUT,PREVIOUS,HERE,PLAN,REPORT,checked,
                       verify,read,ledger,digest,require,hashes)
from .sensors import store


def links(master):
    full=master.read_text()
    for p in (PLAN,master,HERE/"README.md",REPORT/"README.md",REPORT/"expert-audit.md"):
        md=p.read_text()
        if p==master:
            md=md.split("<!-- page: s21-36 -->")[1].split("<!-- page: s22 -->")[0]
        for link in re.findall(r'\]\(([^)]*)\)',md):
            target,_,anchor=link.partition("#")
            if (p.parent/target).resolve()!=REPORT/"SHA256SUMS":
                require(not target or (p.parent/target).exists(),link)
            if anchor and (not target or target.endswith(master.name)):
                require(f'id="{anchor}"' in full,link)


def bundles(spec):
    verify(ROOT,ledger(REPORT/"parent-v1.29.sha256"))
    verify(ROOT,ledger(REPORT/"design.sha256"))
    verify(ROOT,read(RUN/"analysis.json")["sources"])
    require({str(k):v for k,v in verify_parents().items()}==read(PREVIOUS/"protocol.json")["parent_models"],
            "Model drift")
    verify(CAL,read(CAL/"issued.json"))
    verify(CAL,read(CAL/"verification.json")["files"])
    for d in (*list((CAL/"starts").iterdir()),*list((CAL/"trials").iterdir())):
        verify(d,read(d/"receipt.json"))
    verify(OUT,read(OUT/"decisions.sha256.json"))
    for p in ("measurements","evaluated"):
        verify(ROOT,read(OUT/f"{p}.json"))
    for j in spec["scenes"]:
        folder=OUT/"starts"/j["scene_id"]
        verify(folder,read(folder/"receipt.json"))
        for job in j["jobs"]:
            tid=job["trial"]
            for kind in ("live","audit/transport"):
                d=OUT/kind/tid
                verify(d,read(d/"receipt.json"))
            path=OUT/"audit/instrumentation"/tid
            verify(path,read(path/"trace.json")["files"])
            verify(OUT,read(OUT/"audit/attempts"/tid/"receipt.json")["files_sha256"])


def main():
    spec=checked()
    bundles(spec)
    master=ROOT/"REVISEWAM_ARCHITECTURE_MASTER.md"
    links(master)
    require(digest(ROOT/"REVISE_ARCHITECTURE_MASTER.pdf")==digest(
        ROOT/"outputs/revision-study-baseline-v1.8-20261212/REVISE_ARCHITECTURE_MASTER.pdf"),"PDF drift")
    audit=read(REPORT/"independent.json")
    support=read(REPORT/"verification.json")
    summary=read(REPORT/"summary.json")
    boundary=read(REPORT/"boundary.json")
    require(audit["exact"] and audit["terminal_checks"]==summary["attempts"]==504 and
        audit["gates"]==summary["gates"] and audit["records"]==9072,"Independent counts")
    require(support["exact"] and support["cross_role_overlap"]==0 and
            read(OUT/"readback.json")["seed_arm_menus"]==2856 and
            boundary["exact"] and boundary["original_scores"]==504,"Role or score coverage")
    require(not list(RUN.rglob(".partial-*")),"Incomplete writes")
    closed=RUN/"closed.json"
    sha=REPORT/"SHA256SUMS"
    paths=[master,PLAN,HERE/"README.md",*HERE.rglob("*.py"),*REPORT.glob("*"),
           *RUN.glob("*.json"),RUN/"selector.npz",*CAL.glob("*.json"),*OUT.glob("*.json"),
           *(OUT/"logs").glob("*")]
    files=hashes([p for p in paths if p.is_file() and p not in (closed,sha)])
    store(closed,dict(files=files,calibration=36,attempts=504,matched_menus=144,challenge_menus=24,
          weights_changed=False,confirmation_opened=False,promoted=False,gates=summary["gates"]))
    verify(ROOT,read(closed)["files"])
    files.update(hashes([closed]))
    checked_save(sha,"".join(f"{files[k]}  {k}\n" for k in sorted(files)).encode())
    verify(ROOT,ledger(sha))
    print("Verified",len(files),"entries, 68 start bundles, 36 calibration and 504 evaluation motions")


if __name__=="__main__":
    main()
