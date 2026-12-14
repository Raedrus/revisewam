"""Package the exact sealed code and report overlay and verify it outside the project."""
import io
import os
from pathlib import Path
import sys
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
from .contracts import ROOT,REPORT,OUT,digest,check,publish,load,serial
from .cohorts import receipt


def run():
    root=REPORT/"SHA256SUMS"
    files={}
    for line in root.read_text().splitlines():
        expected,key=line.split("  ",1)
        p=ROOT/key
        check(ROOT in p.resolve().parents and key not in files and digest(p)==expected,"Invalid release source")
        files[key]=p
    files[str(root.relative_to(ROOT))]=root
    data=io.BytesIO()
    with ZipFile(data,"w") as z:
        for name,p in sorted(files.items()):
            z.writestr(ZipInfo(name),p.read_bytes(),compress_type=ZIP_DEFLATED)
    target=OUT/"portable/revisewam-2.0.1-development.zip"
    if not target.exists():
        publish(target,data.getvalue())
    check(digest(target)==digest(data.getvalue()),"Release drift")
    with TemporaryDirectory(prefix="revise-check-") as temp:
        folder=Path(temp)
        with ZipFile(target) as release:
            check(set(release.namelist())==set(files),"Unexpected archive member")
            release.extractall(folder)
        env={**os.environ,"PYTHONPATH":"","PYTHONNOUSERSITE":"1"}
        p=subprocess.run([sys.executable,"-B","handoff/check_v2.py"],env=env,cwd=folder,
                 check=True,text=True,stdout=subprocess.PIPE)
        print(p.stdout,flush=True)
    record=dict(zip=str(target.relative_to(ROOT)),files=len(files),bytes=target.stat().st_size,
                sha256=digest(target),release_root=digest(root),verification=p.stdout.splitlines())
    receipt(target.with_suffix(".json"),record)
    print(record["zip"],record["sha256"],flush=True)


if __name__=="__main__":
    run()
