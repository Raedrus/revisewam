"""Run the exact policy in a temporary package containing no simulator or teaching code."""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import os
import subprocess
import sys
import shutil
import json
from .contracts import ROOT,HERE,OUT,REPORT,check,digest,verify,load,publish

# Training and review tools are intentionally absent. Workspace and wrist mounts are calibration.
ALLOW=("__init__.py","actors.py","actuator.py","contracts.py","features.py","policy.py","sensors.py")


def isolated_broker(sandbox):
    from .executor import Broker
    class Standalone(Broker):
        def __init__(self,bundle):
            from multiprocessing import Pipe
            self.identity=digest(bundle/"bundle.json")
            self.channel,child=Pipe()
            env={**os.environ,"PYTHONPATH":str(sandbox),"PYTHONNOUSERSITE":"1"}
            self.process=subprocess.Popen([sys.executable,"-B","-u","-m","training.revision_v2.policy",
                str(child.fileno()),str(bundle)],cwd=sandbox,env=env,pass_fds=(child.fileno(),))
            child.close()
            check(self.channel.poll(90) and self.channel.recv_bytes()==self.identity.encode(),"Isolated startup")
    return Standalone


def assemble(dst,source):
    verify(source,load(source/"bundle.json"))
    files=[HERE/k for k in ALLOW]+[ROOT/"sim"/name for name in ("workspace_mount.py","wrist_mount.py")]
    for src in files:
        f=dst/src.relative_to(ROOT)
        f.parent.mkdir(exist_ok=True,parents=True)
        shutil.copy(src,f)
    for d in (dst/"sim",dst/"training"):
        (d/"__init__.py").touch()
    bundle=dst/"bundle"
    bundle.mkdir()
    for f in [*load(source/"bundle.json"),"bundle.json"]:
        shutil.copy(source/f,bundle/f)
    guard="""import importlib.util as u
import sys
assert all('TheOneWAM' not in str(x) for x in sys.path)
for m in ('training.rack_skills','training.revision_v2.demonstrator','training.revision_v2.evaluate',
          'training.revision_v2.corrections','training.revision_v2.visual_judge','sim.scene'):
    assert u.find_spec(m) is None, m
try:
    from training.rack_skills import execute_place
    raise AssertionError('forbidden import succeeded')
except ModuleNotFoundError:
    pass
"""
    subprocess.run([sys.executable,"-B","-c",guard],cwd=dst,
                   env={**os.environ,"PYTHONPATH":str(dst),"PYTHONNOUSERSITE":"1"},check=True)
    return bundle


def replay(source,rows):
    from .shadow import shadow
    records=[]
    with TemporaryDirectory(prefix="revise-policy-") as tmp:
        d=Path(tmp)
        b=isolated_broker(d)(assemble(d,source))
        try:
            for row in rows:
                result=shadow(b,row,actual=True)
                records.append(dict(slot=row["slot"],seal=digest(OUT/"slots"/row["slot"]/"seal.json"),
                                    ticks=sum(x[0] for x in result),skills=result))
        finally:
            b.close()
    return dict(policy=digest(source/"bundle.json"),source={k:digest(HERE/k) for k in ALLOW},
                isolation=digest(HERE/"isolation.py"),forbidden_import="blocked",records=records)


if __name__=="__main__":
    from .registry import scheduled
    p=argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("slots",nargs="+")
    args=p.parse_args()
    available={r["slot"]:r for r in scheduled()}
    rows=[available[k] for k in args.slots]
    check(all(r["role"]=="actor_rollin_fit" or (r["role"]=="actor_qualify" and
          (REPORT/"actor-screen.json").exists()) for r in rows),"Unclosed role")
    result=replay(OUT/"actors"/args.model,rows)
    print(json.dumps(result),flush=True)
    publish(REPORT/("replay-"+args.model+"-"+args.slots[0]+".json"),result)
