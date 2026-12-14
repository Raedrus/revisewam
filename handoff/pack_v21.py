"""Make and test a local source and evidence overlay for this ReviseWAM checkout."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

ROOT=Path(__file__).resolve().parents[1]
COHORT="revision-v21-20261214"
REPORT=ROOT/"reports"/COHORT
DEST=ROOT/"outputs"/COHORT/"ReviseWAM-2.1-development.zip"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT).decode()


def members():
    inventory=set(git("ls-files","--cached","--others","--exclude-standard","-z").split("\0"))
    prefixes=("training/revision_v21/","training/world_model/models_v21.py","sim/revisewam_v21/",
              "reports/"+COHORT+"/","plans/revision-v21-","REVISEWAM_2_1_","handoff/pack_v21.py",
              "handoff/V2_1.md","handoff/check_v21.py","handoff/check_feedback21.py","handoff/check_extension21.py")
    selected={k for k in inventory if k.startswith(prefixes)}
    sources={k for f in REPORT.glob("*-authority.json") for k in json.loads(f.read_bytes())["sources"]}
    selected.update(k for k in sources if not k.startswith("outputs/"))
    if selected-inventory or not all((ROOT/k).is_file() and ROOT in (ROOT/k).resolve().parents for k in selected):
        raise ValueError("Missing or external source")
    return sorted(selected)


def pack():
    rev=git("rev-parse","HEAD").strip()
    if DEST.exists():
        raise FileExistsError(DEST)
    files=members()
    with tempfile.TemporaryDirectory(prefix="revisewam-2-1-") as tmp:
        tree=Path(tmp)/"unpacked"
        archive=Path(tmp)/DEST.name
        manifest={}
        with ZipFile(archive,"x",compression=ZIP_DEFLATED,compresslevel=5) as out:
            for k in files:
                data=(ROOT/k).read_bytes()
                manifest[k]=sha(data)
                out.writestr(k,data)
            out.writestr("REVISION21.json",json.dumps(dict(base=rev,files=manifest,
                scope="Overlay on base checkout. Local training and sensor archives excluded.",
                start="handoff/V2_1.md"),indent=2)+"\n")
        with ZipFile(archive) as z:
            z.extractall(tree)
        for k,h in manifest.items():
            if sha((tree/k).read_bytes())!=h:
                raise ValueError(k)
        for script in ("check_v21","check_feedback21","check_extension21"):
            subprocess.run([sys.executable,"-B","handoff/"+script+".py"],cwd=tree,check=True)
        with DEST.open("xb") as f:
            f.write(archive.read_bytes())
        checksum=sha(DEST.read_bytes())
        with DEST.with_suffix(".zip.sha256").open("x") as f:
            f.write(checksum+"  "+DEST.name+"\n")
        print(len(files),"files",checksum,DEST)


if __name__=="__main__":
    pack()
