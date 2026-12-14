"""Run the registered CARRY comparison with a second, mandatory sensor-only fit reproduction."""
from pathlib import Path
from datetime import datetime
from tempfile import TemporaryDirectory
import json
import os
import shutil
import subprocess
import sys
import time
import numpy as np
from training.revision_v2.contracts import ROOT,check,digest,load,publish
from training.revision_v2.replay import camera,unpack
from .contracts import HERE,OUT,REPORT,once
from .journal import consumed,verify_authority,bind
from .carry_fit import PLAN,LEDGER,FIT,BASE,TRAIN,TEST,AUTH,LOCK
from .carry_rgb_replay import BYTES

PROOF=REPORT/"carry-reproduction.json"
CONTROL="carry-sensor-reproduction"
PLEDGE=REPORT/(CONTROL+"-authority.json")
FILES={"training/revision_v2":("features","sensors","contracts"),
       "training/revision_v21":("carry_rgb_replay","stereo","geometry","handoff","foreground"),
       "sim":("workspace_mount","wrist_mount")}


def allowed():
    return [ROOT/k/(s+".py") for k,v in FILES.items() for s in v]


def prepare(d):
    for f in allowed():
        dest=d/f.relative_to(ROOT)
        dest.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(f,dest)
        check(digest(f)==digest(dest),"Replica code")
        (dest.parent/"__init__.py").touch()
    (d/"training/__init__.py").touch()
    check(not (d/"outputs").exists(),"Unexpected data")
    code="import sys;sys.path.insert(0,'.');from training.revision_v21.carry_rgb_replay import main;main()"
    return subprocess.Popen([sys.executable,"-I","-B","-c",code],cwd=d,stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,env={"PATH":os.environ["PATH"],"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1",
        "MKL_NUM_THREADS":"1"})


def export_record(f):
    seq=unpack(f/"motion.npz")
    check((seq["stage"]<2).all(),"No post-carry data")
    if not (f/"arrival-wrist.png").exists():
        return None
    h=np.ascontiguousarray(seq["q"][-5:],dtype="<f4")
    packet=camera(f/"lift-wrist.png").tobytes()+camera(f/"arrival-wrist.png").tobytes()+h.tobytes()
    check(len(packet)==BYTES,"Extra payload")
    return packet


def prove():
    verify_authority(CONTROL,digest(PLEDGE))
    ctx=verify_authority(TEST,digest(LOCK))
    samples=[]
    with TemporaryDirectory(prefix="rw21-motor-proof-") as tmp:
        p=prepare(Path(tmp))
        try:
            for row in load(LEDGER)["rows"]:
                if row["role"]!=TRAIN:
                    continue
                f=BASE/"practice"/row["slot"]
                check(consumed(f,row,digest(AUTH)) and not (OUT/"audit_only"/(row["slot"]+".json")).exists(),
                      "Wrong practice")
                payload=export_record(f)
                if payload is not None:
                    samples.append(dict(slot=row["slot"],payload=digest(payload)))
                    p.stdin.write(payload)
            p.stdin.close()
            check(p.wait(timeout=90)==0,"Unverified fit")
            y=json.loads(p.stdout.read())
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
    fitted=load(FIT)
    check(y["n"]==fitted["n"] and digest(FIT)==ctx["fit"],"Wrong count")
    delta=max(float(np.max(abs(np.asarray(y[k])-fitted["delta_mm"][k]))) for k in ("conditioned","constant"))
    check(delta<1e-7,"Sensor-only solution disagrees")
    once(PROOF,dict(authority=digest(PLEDGE),fit=digest(FIT),replica=y,max_abs_coefficient_delta=delta,
         packet_bytes=BYTES,inputs=samples,closed_ns=time.time_ns(),
         meaning="Two wrist RGB images and five joint readings per practice arrival. No setup field or task feedback."))
    print("Clean fit reproduced",len(samples),delta,flush=True)


def invoke(name,*args,log=None):
    return subprocess.run([sys.executable,"-B","-u","-m","training.revision_v21."+name,*args],
                   cwd=ROOT,stdout=log,stderr=subprocess.STDOUT).returncode


def run():
    verify_authority(CONTROL,digest(PLEDGE))
    verify_authority(TRAIN,digest(AUTH))
    cfg=load(PLAN)
    left=lambda:datetime.fromisoformat(cfg["deadline"]).timestamp()-time.time()
    check(left()>2050 and (REPORT/"height-predictions.json").exists() and
          (REPORT/"foreground-challenge.json").exists(),"Previous comparison open or insufficient reserve")
    check(not FIT.exists() and not (BASE/"practice").exists(),"No reissue")
    for role,layout in ((TRAIN,"IO"),(TEST,"IO"),(TEST,"OI")):
        if role==TEST:
            check(load(PROOF)["fit"]==digest(FIT) and load(PROOF)["authority"]==digest(PLEDGE),"Unverified fit")
        key=digest(AUTH if role==TRAIN else LOCK)
        verify_authority(role,key)
        log=OUT/"logs"/f"{role}-{layout}-{time.time_ns()}.log"
        with log.open("xb") as out:
            rc=invoke("carry_probe",role,layout,key,log=out)
        publish(log.with_suffix(".json"),dict(exit=rc,authority=key))
        check(rc==0,"Interrupted acquisition")
        if role==TRAIN:
            check(invoke("carry_fit")==0,"No fit")
            prove()
            check(left()>1510,"Insufficient time for comparison")
    for module,args in (("carry_score","lock"),("independent_rgb","carry"),("carry_score","sensor")):
        check(invoke(module,args)==0,"Sensor lock failed")
    print("Ready for external grading",flush=True)


if __name__=="__main__":
    if sys.argv[1]=="register":
        bind(CONTROL,[AUTH,LEDGER,PLAN,HERE/"carry_run.py",HERE/"independent_rgb.py",*allowed()],
            dict(no_physical_supervision=True,packet_bytes=BYTES,source="practice_only",confirmation=False))
    else:
        {"run":run,"prove":prove}[sys.argv[1]]()
