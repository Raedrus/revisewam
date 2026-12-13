"""Bind source, analysis and the nested sensor records after independent readback."""
import re
from .protocol import (ROOT,REPORT,OUT,HERE,PLAN,hashes,checked,read,verify,require,ledger)
from .integrity import store
from training.revision_discovery.data import checked_save


def main():
    m=checked()
    verify(ROOT,ledger(REPORT/"parent-v1.23.sha256"))
    verify(ROOT,read(OUT/"measured.json")["files"])
    verify(OUT,read(OUT/"issued.sha256.json"))
    verify(ROOT,read(OUT/"setup-check.json")["files"])
    summary=read(REPORT/"summary.json")
    evidence=read(REPORT/"boundary.json")
    cross=read(REPORT/"independent.json")
    require(cross["shared_pairs"]==16 and cross["contrasts"]==24 and cross["reader_checks"]==32,"Readback")
    require(evidence["exact"] and evidence["observations"]==3*summary["arrivals"]
            and evidence["forecasts"]==144 and summary["attempts"]==m["count"],"Counts")
    for b in m["blocks"]:
        for kind,jobs,key in (("starts",b["starts"],"scene"),("trials",b["trials"],"trial")):
            for job in jobs:
                d=OUT/kind/job[key]
                receipt=read(d/"receipt.json")
                require(set(receipt)=={f.name for f in d.iterdir()}-{"receipt.json"},"Unsealed member")
                verify(d,receipt)
    master=ROOT/"REVISEWAM_ARCHITECTURE_MASTER.md"
    for path in (PLAN,HERE/"README.md",REPORT/"README.md",master):
        content=path.read_text()
        if path==master:
            content=content.split("<!-- page: s21-30 -->")[1].split("<!-- page: s22 -->")[0]
        for link in re.findall(r'\]\(([^)]*)\)',content):
            if link.startswith("#"):
                require(f'id="{link[1:]}"' in master.read_text(),link)
            elif not link.startswith("https://") and link!="SHA256SUMS":
                require((path.parent/link.split("#")[0]).exists(),link)
    closed=OUT/"closed.json"
    sha=REPORT/"SHA256SUMS"
    paths=[master,PLAN,HERE/"README.md",*HERE.rglob("*.py"),*REPORT.glob("*"),
           *OUT.glob("*.json"),*OUT.glob("*.npz"),*(OUT/"logs").glob("*")]
    files=hashes([p for p in paths if p.is_file() and p not in (closed,sha)])
    store(closed,dict(files=files,attempts=m["count"],arrivals=summary["arrivals"],
        blocks=len(m["blocks"]),command_count=evidence["grasp_targets"]+evidence["carry_targets"],
        confirmation_opened=False,training=False,advance=summary["advance"]))
    verify(ROOT,read(closed)["files"])
    files.update(hashes([closed]))
    checked_save(sha,"".join(f"{files[k]}  {k}\n" for k in sorted(files)).encode())
    verify(ROOT,ledger(sha))
    print("Checked",len(files),"ledger entries plus nested receipts")


if __name__=="__main__":
    main()
