"""Reproduce each sealed decision without a simulator, grade, or task controller."""
import gzip
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile
from .contracts import ROOT,HERE,OUT,REPORT,digest,load,check,publish,serial
from .cohorts import receipt,locked,path
from .bundle import code_files
from .choice import NAME,issued
from .planning_worker import packet
from .start_audit import start_only
from .compact import COMPACT,validate as compact_folder
from .study import STUDY

INSTRUCTIONS="""# ReviseWAM 2.0.1 · Offline pre-contact planner replay

Extract and run `python -B replay.py` with the recorded environment and the local
DINOv2 hub source and checkpoint listed in environment.json. The program verifies
digests, starts the read-isolated planning process, and reproduces all three-goal
scores, rollouts and support choices. Exact floating-point replay is checked on the
recording machine. Different CUDA and library versions may round differently.

Inputs include the original three seed checkpoints, sensor calibration and the
16 paired pre-contact packets. No demonstration routine, future image, label,
simulator state or evaluator is packaged. Expected output digests belong to the
auditor process only. Inside the isolated planner each input consists of two
RGB frames, five joint vectors and the preceding target. The cutoff controls
which earlier memory entries are available. It is fixed for the entire run.

This package reproduces planning, not the physics of task execution. The results
are a small development comparison only. The separate sensor-policies archive
shows how to replay a motor decision.
"""

REPLAY='''"""Offline reproduction in an isolated planning subprocess."""
import hashlib,json,os,subprocess,sys
from multiprocessing import Pipe
from pathlib import Path
root=Path(__file__).resolve().parent
def read(p):
    return json.loads(p.read_bytes())
def check(ok,name):
    if not ok:
        raise RuntimeError("Replay mismatch "+str(name))
def sha(d):
    return hashlib.sha256(d).hexdigest()
def ident(x):
    return sha(json.dumps(x,allow_nan=False,sort_keys=True,separators=(",",":")).encode())
for path,want in read(root/"manifest.json").items():
    check(sha((root/path).read_bytes())==want,path)
hub=Path.home()/".cache/torch/hub"
dep=read(root/"environment.json")
for path,want in {**dep["dino_source"],dep["checkpoint"]:dep["sha256"]}.items():
    check(sha((hub/path).read_bytes())==want,path)
setup=read(root/"setup.json")
p,c=Pipe()
proc=subprocess.Popen([sys.executable,"-u","-B","-m","training.revision_v2.planning_worker",
    str(c.fileno()),str(root/"weights"),str(setup["cutoff"]),*map(str,setup["seeds"])],
    pass_fds=(c.fileno(),),env=os.environ|{"PYTHONPATH":str(root),"PYTHONNOUSERSITE":"1"},cwd=root)
c.close()
try:
    check(p.poll(180) and json.loads(p.recv_bytes())==setup["models"],"ensemble")
    for i,row in enumerate(setup["packets"]):
        p.send_bytes((root/row["file"]).read_bytes())
        check(p.poll(90),"timeout")
        result=json.loads(p.recv_bytes())
        result.pop("inference_ns")
        check(ident(result)==row["output"],i)
        print(i+1,"of",len(setup["packets"]),"verified",row["output"][:12])
    p.send_bytes(b"")
    check(proc.wait(timeout=30)==0,"exit")
    print("All choices, model rollouts, utilities and donor receipts matched exactly.")
finally:
    p.close()
    if proc.poll() is None:
        proc.kill()
        proc.wait()
'''


def build():
    c=load(REPORT/"choice.json")
    schedule=locked(NAME)
    d=schedule["description"]
    check(c["cohort"]==digest(path(NAME)),"Decision registration")
    first={}
    for row in schedule["rows"]:
        first.setdefault(row["match"],row)
    packets={}
    records=[]
    raw={}
    for i,r in enumerate(first.values()):
        p=issued(r)
        issued_record=load(p)
        b=packet(start_only(OUT/"slots"/r["slot"]))
        check(digest(b)==issued_record["observation"],"Initial sensor mismatch")
        f=f"inputs/{i:02d}.bin"
        raw[f]=b
        same={k:v for k,v in issued_record.items() if k not in ("inference_ns","issued","request_ns")}
        packets[r["slot"]]=dict(file=f,output=digest(serial(same)))
        records.append(dict(decision=digest(p),first=r["slot"],**issued_record))
    check({p["decision"] for p in c["panels"]}=={r["decision"] for r in records} and
          len(packets)==len(records)==len(c["panels"]),"Decision coverage")
    sources=code_files()+[HERE/n for n in ("__init__.py","targets.py","fit.py","dynamics.py","planning_worker.py")]
    sources+= [ROOT/"sim"/n for n in ("workspace_mount.py","wrist_mount.py")]
    raw.update({str(p.relative_to(ROOT)):p.read_bytes() for p in sources})
    for name in ("training","training/world_model","sim"):
        raw[name+"/__init__.py"]=b""
    for seed in d["seeds"]:
        for k in ("core.pt","core.json"):
            raw[f"weights/{seed}/{k}"]=(compact_folder(seed)/k).read_bytes()
    with zipfile.ZipFile(REPORT/"sensor-policies.zip") as f:
        raw["environment.json"]=f.read("environment.json")
    raw["setup.json"]=serial(dict(cutoff=d["cutoff"],seeds=d["seeds"],models=records[0]["models"],
                                 packets=list(packets.values())))
    raw["replay.py"]=REPLAY.encode()
    raw["README.md"]=INSTRUCTIONS.encode()
    raw["manifest.json"]=serial({n:digest(b) for n,b in raw.items()})
    dest=OUT/"portable"/"k0-planner.zip"
    logs=[]
    with tempfile.TemporaryDirectory(prefix="replay-plan-") as scratch:
        root=Path(scratch)
        for n,b in raw.items():
            publish(root/n,b)
        env=os.environ|{"PYTHONPATH":str(root),"PYTHONNOUSERSITE":"1"}
        cmd=subprocess.run([sys.executable,"-B","replay.py"],cwd=root,env=env,stdout=subprocess.PIPE,
                           check=True,timeout=600,text=True)
        print(cmd.stdout,flush=True)
        logs=cmd.stdout.splitlines()
        z=io.BytesIO()
        with zipfile.ZipFile(z,"w") as archive:
            for n in sorted(raw):
                archive.writestr(zipfile.ZipInfo(n),raw[n],compress_type=zipfile.ZIP_DEFLATED)
        if not dest.exists():
            publish(dest,z.getvalue())
        check(digest(dest)==digest(z.getvalue()),"Changed replay package")
    data=REPORT/"pre-contact.json.gz"
    raw_decisions=gzip.compress(serial(records),compresslevel=6,mtime=0)
    if not data.exists():
        publish(data,raw_decisions)
    check(digest(data)==digest(raw_decisions),"Trace drift")
    receipt(REPORT/"planner-replay.json",dict(archive=str(dest.relative_to(ROOT)),bytes=dest.stat().st_size,
          sha256=digest(dest),decision_trace=digest(data),attempts=len(c["rows"]),decisions=len(records),
          manifests=digest(raw["manifest.json"]),packets=packets,stdout=logs,choice=digest(REPORT/"choice.json")))
    print("Exported",dest)


if __name__=="__main__":
    build()
