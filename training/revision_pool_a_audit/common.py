"""Read-only source paths and deterministic audit products."""
import csv,io,json
from pathlib import Path
from training.revision_redesign.common import ROOT,OUT as PRIOR,read,require,hashes,verify,digest,load,write
from training.revision_discovery.data import checked_save

HERE=Path(__file__).resolve().parent
POOL=ROOT/"outputs/pool-a-v1"
OUT=ROOT/"outputs/revision-pool-a-audit-20261213-v1"
REPORT=ROOT/"reports/revision-pool-a-audit-20261213"
PLAN=ROOT/"plans/revision-pool-a-audit.md"
N=144
STOPS=("close","far","free")


def table(name,rows):
    f=io.StringIO()
    w=csv.DictWriter(f,list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    checked_save(REPORT/name,f.getvalue().encode())


def store(path,data):
    checked_save(path,(json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+"\n").encode())


def ledger(path):
    return {k:v for v,k in (line.split("  ",1) for line in path.read_text().splitlines())}


def verify_sources():
    verify(ROOT,ledger(REPORT/"parent-v1.21.sha256"))
    verify(POOL,ledger(POOL/"manifest.sha256"))
    spec=read(POOL/"manifest.json")
    for key in ("skill_sha256","collection_sha256"):
        verify(ROOT,spec[key])
    parent=read(PRIOR/"closed.json")["files"]
    name="REVISEWAM_ARCHITECTURE_MASTER.md"
    parent["outputs/revision-study-baseline-v1.20-20261213/"+name]=parent.pop(name)
    verify(ROOT,parent)
    cache=read(PRIOR/"cache.json")
    verify(ROOT,cache["files"])
    for track in "AB":
        verify(PRIOR/track,read(PRIOR/track/"seal.json"))
    require(digest(POOL/"data.sha256")=="7813dc525ccc644763b7e9d1ee833a1db31af0a776c640214d0eef90d4ec9730","Pool A changed")
    receipts=ledger(POOL/"data.sha256")
    ids=cache["pickup_ids"]
    names=("record.json","start-workspace.png","start-wrist.png","lift-wrist.png","arrival-wrist.png","encoders.npz")
    verify(POOL,{k:receipts[k] for t in ids for name in names for k in (f"trials/{t}/{name}",)})
    require(len(ids)==len(set(ids))==180 and set(ids)=={p.name for p in (POOL/"trials").iterdir()},"Population mismatch")
    return cache
