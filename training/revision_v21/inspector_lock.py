"""Isolate frozen review, pair anonymous predictions and refuse retrospective enrollment."""
from contextlib import contextmanager
from multiprocessing import Pipe
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import shutil
import sys
import subprocess
import time
import numpy as np
from training.revision_v2.contracts import ROOT,check,digest,load,verify
from .contracts import HERE,OUT,REPORT,once
from .journal import verify_authority
from .inspector_fit import AUTH,FIT,FROZEN,pixels
from .inspector_rgb import REPLY,SIZE,SHAPE

DIR=OUT/"contrast_blind"
SOURCE=DIR/"anonymous.json"
OLD=REPORT/"context-predictions.json"
LOCK=REPORT/"inspector-predictions.json"
SMOKE=REPORT/"inspector-isolation.json"


def query(a,rgb):
    check(type(rgb) is np.ndarray and rgb.shape==SHAPE and rgb.dtype==np.uint8,"Invalid packet")
    a.send_bytes(rgb.tobytes())
    check(a.poll(20),"No response")
    vals=REPLY.unpack(a.recv_bytes(REPLY.size))
    result={}
    for name,z in zip(("visual","inspector"),(vals[:5],vals[5:]),strict=True):
        check(z[0] in (b"s",b"m",b"u") and np.isfinite(z[1:]).all() and 0<=z[1]<=1,"Invalid prediction")
        result[name]=dict(call=z[0].decode(),p=z[1])
        if name=="inspector" and z[0]!=b"u":
            result[name]["predicted_mm"]=list(z[2:])
    return result


@contextmanager
def isolated(folder=FROZEN,weights=None,worker=None):
    # The inference directory contains no other project files or data.
    if weights is None:
        verify_authority("inspector-freeze",digest(AUTH))
        weights=load(FIT)["weights"]
    verify(folder,weights)
    with TemporaryDirectory(prefix="inspector-") as tmp:
        d=Path(tmp)
        script=HERE/"inspector_rgb.py" if worker is None else worker
        shutil.copyfile(script,d/"rgb.py")
        names=("visual.npz","inspector.npz")
        check(set(weights)==set(names),"Unexpected frozen payload")
        for name in names:
            shutil.copyfile(folder/name,d/name)
        verify(d,weights)
        identity=digest(b"".join((d/name).read_bytes() for name in names))
        a,b=Pipe()
        p=subprocess.Popen([sys.executable,"-I","-B","rgb.py",str(b.fileno())],cwd=d,pass_fds=[b.fileno()],
            env={"PATH":os.environ["PATH"],"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1"})
        b.close()
        try:
            check(a.poll(20) and a.recv_bytes(64)==identity.encode(),"Unverified inspector")
            yield lambda img:query(a,img)
        finally:
            if p.poll() is None:
                try:
                    a.send_bytes(b"")
                except BrokenPipeError:
                    pass
            a.close()
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
                raise
            check(p.returncode==0,"Reviewer failed closed")


def smoke():
    from .inspector_rgb import reply,decode
    from .inspector_fit import AUDIT
    models=[decode((FROZEN/(k+".npz")).read_bytes()) for k in ("visual","inspector")]
    items=load(AUDIT)["eligible"]
    n=0
    with isolated() as judge:
        for tok in items:
            rgb=pixels(OUT/"review/pairs"/tok["id"],tok)
            pred=judge(rgb)
            expected=REPLY.unpack(reply(rgb.tobytes(),models))
            for j,k in enumerate(("visual","inspector")):
                check((pred[k]["call"],pred[k]["p"])==(expected[5*j].decode(),expected[5*j+1]),"Drift")
            n+=1
    check(n==48,"Incomplete training replay")
    once(SMOKE,dict(n=n,code=digest(HERE/"inspector_lock.py"),freeze=digest(AUTH),bytes=SIZE))
    print("Verified isolated fit-set replay",n)


def unopened():
    check(not any(p.exists() for p in (DIR/"primary.json",DIR/"consensus.json",LOCK,
            REPORT/"contrast-sensor.json",REPORT/"contrast-external.json")),"Already exposed")


def lock():
    unopened()
    verify_authority("inspector-plan",digest(REPORT/"inspector-plan-authority.json"))
    check(load(SMOKE)==dict(n=48,code=digest(HERE/"inspector_lock.py"),freeze=digest(AUTH),bytes=SIZE),
          "Isolation not verified")
    src=load(SOURCE)
    ctx=verify_authority("contrast_probe",src["authority"])
    verify_authority("contrast_image_diagnostic",load(OLD)["authority"])
    check(load(OLD)["source"]==digest(SOURCE) and ctx["n"]==128,"Detached baseline")
    baseline=load(OLD)["rows"]
    check(len(src["items"])==len({r["id"] for r in baseline})==len(baseline),"Invalid denominator")
    rows=[]
    with isolated() as judge:
        for tok,orig in zip(src["items"],baseline,strict=True):
            check(tok==dict(id=orig["id"],seal=orig["seal"]),"Unpaired reviewer images")
            f=OUT/"slots"/tok["id"]
            check(load(f/"started.json")["started_ns"]>load(FIT)["frozen_ns"],"Prediction model postdates trial")
            rows.append(dict(**tok,baseline=orig["calls"]["baseline"],**judge(pixels(f,tok))))
    unopened()
    once(LOCK,dict(freeze=digest(AUTH),smoke=digest(SMOKE),original=digest(OLD),
                   source=digest(SOURCE),locked_ns=time.time_ns(),rows=rows))
    print("All optical arms locked",len(rows),digest(LOCK))


if __name__=="__main__":
    {"smoke":smoke,"lock":lock}[sys.argv[1]]()
