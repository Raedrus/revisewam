"""Final ledger and transitive evidence readback. No simulator or optimizer."""
import re
from .protocol import ROOT,OUT,REPORT,PLAN,HERE,checked,hashes,read,require,verify
from training.revision_pool_a_audit.common import ledger
from training.revision_discovery.data import checked_save
from .sensors import store


def main():
    spec=checked()
    for path in REPORT.glob("*.sha256"):
        verify(ROOT,ledger(path))
    for path in ("evaluated","measurements"):
        verify(ROOT,read(OUT/(path+".json")))
    verify(OUT,read(OUT/"decisions.sha256.json"))
    for j in spec["scenes"]:
        d=OUT/"starts"/j["scene_id"]
        verify(d,read(d/"receipt.json"))
        for x in j["jobs"]:
            tid=x["trial"]
            for kind in ("live","audit/transport"):
                d=OUT/kind/tid
                verify(d,read(d/"receipt.json"))
            d=OUT/"audit/instrumentation"/tid
            verify(d,read(d/"trace.json")["files"])
            verify(OUT,read(OUT/"audit/attempts"/tid/"receipt.json")["files_sha256"])
    evidence=read(REPORT/"boundary.json")
    decision=read(REPORT/"summary.json")
    independent=read(REPORT/"independent.json")
    require(decision["attempts"]==independent["terminal_checks"]==spec["count"]==324,"Terminal coverage")
    require(evidence["original_scores"]==324 and evidence["exact"] and independent["exact"],"Replay coverage")
    require(evidence["retrospective_menus"]==sum(r["sub_available"] for r in decision["seeds"]),"Swap coverage")
    roles=read(REPORT/"roles-audit.json")
    require(roles["active"]=="qualification" and roles["overlap"]==roles["reserved_captures"]==
            roles["reserved_motions"]==0 and roles["captures"]==36,"Split check")
    master=ROOT/"REVISEWAM_ARCHITECTURE_MASTER.md"
    for path in (PLAN,HERE/"README.md",REPORT/"README.md",master):
        content=path.read_text()
        if path==master:
            content=content.split("<!-- page: s21-33 -->")[1].split("<!-- page: s22 -->")[0]
        for link in re.findall(r'\]\(([^)]*)\)',content):
            if link.startswith("#"):
                require(f'id="{link[1:]}"' in master.read_text(),link)
            elif link!="SHA256SUMS":
                require((path.parent/link.split("#")[0]).exists(),link)
    closed=OUT/"closed.json"
    sha=REPORT/"SHA256SUMS"
    paths=[master,PLAN,HERE/"README.md",*HERE.rglob("*.py"),*REPORT.glob("*"),
           *OUT.glob("*.json"),*(OUT/"logs").glob("*")]
    files=hashes([p for p in paths if p.is_file() and p not in (closed,sha)])
    store(closed,dict(files=files,attempts=324,draws=6,confirmation_opened=False,training=False,
                       qualification=decision["gates"],adaptation=False,evaluation=False))
    verify(ROOT,read(closed)["files"])
    files.update(hashes([closed]))
    checked_save(sha,"".join(f"{files[k]}  {k}\n" for k in sorted(files)).encode())
    verify(ROOT,ledger(sha))
    print("Verified",len(files),"ledger entries plus 36 start and 324 trial bundles")


if __name__=="__main__":
    main()
