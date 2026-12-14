"""A single-use packet interface to the previously qualified support-family instrument."""
from contextlib import contextmanager
from tempfile import TemporaryDirectory
from pathlib import Path
from multiprocessing import Pipe
import hashlib
import sys
import subprocess
import os
import cv2
import numpy as np
from training.revision_v2.contracts import ROOT,check,load,digest,verify,serial
from training.revision_v2.replay import camera,unpack
from .contracts import HERE,OUT,REPORT,once
from .gate_worker import WIRE,REPLY
from . import foreground_study as fg
from .opening import BASE as OLD_BASE

SOURCES={"training/revision_v21":("gate_worker","handoff","foreground","stereo","visibility","geometry"),
         "training/revision_v2":("contracts","sensors","features"),"sim":("workspace_mount","wrist_mount")}
REPLICA=REPORT/"gate-isolation.json"


def files():
    return [ROOT/a/(n+".py") for a,names in SOURCES.items() for n in names]


def payload(w,s,h):
    check(all(type(x) is np.ndarray and x.shape==(960,1280,3) and x.dtype==np.uint8 for x in (w,s))
          and type(h) is np.ndarray and h.shape==(5,9) and np.isfinite(h).all(),"Sensor inputs only")
    raw=w.tobytes()+s.tobytes()+np.ascontiguousarray(h,dtype="<f4").tobytes()
    check(len(raw)==WIRE,"Unexpected channel")
    return raw


def bundle(d):
    for f in files():
        dst=d/f.relative_to(ROOT)
        dst.parent.mkdir(exist_ok=True,parents=True)
        dst.write_bytes(f.read_bytes())
        (dst.parent/"__init__.py").touch()
    (d/"training/__init__.py").touch()
    fit,cal=load(fg.FIT),load(fg.CAL)
    check(cal["fit"]==digest(fg.FIT),"Unbound calibration")
    verify(fg.BUNDLE,fit["models"])
    raw=serial(dict(mean=fit["mean"],scale=fit["scale"],calibration=cal["arms"]["multi"]))
    (d/"cal.json").write_bytes(raw)
    h=hashlib.sha256(raw)
    for i,seed in enumerate(load(fg.parent.PLAN)["learner"]["seeds"]):
        b=(fg.BUNDLE/("multi-"+str(seed)+".pt")).read_bytes()
        (d/(str(i)+".pt")).write_bytes(b)
        h.update(b)
    return h.hexdigest()


@contextmanager
def isolated():
    with TemporaryDirectory(prefix="rw21-handoff-") as tmp:
        d=Path(tmp)
        key=bundle(d)
        a,b=Pipe()
        code="import sys;sys.path.insert(0,'.');from training.revision_v21.gate_worker import main;main(int(sys.argv[1]))"
        p=subprocess.Popen([sys.executable,"-I","-B","-c",code,str(b.fileno())],cwd=d,pass_fds=(b.fileno(),),
            env={k:os.environ[k] for k in ("HOME","PATH","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS")
                     if k in os.environ})
        b.close()
        def query(w,s,h):
            raw=payload(w,s,h)
            a.send_bytes(raw)
            check(a.poll(15),"No gate decision")
            code,valid,distance,radius=REPLY.unpack(a.recv_bytes(REPLY.size))
            check(code in (-1,0,1) and np.isfinite([distance,radius]).all() and radius>=0,"Invalid response")
            return dict(checked=None if code==-1 else bool(code),verified=valid,distance=distance,radius=radius,
                        packet=digest(raw),calibration=key)
        try:
            check(a.poll(100) and a.recv_bytes()==key.encode(),"Unverified worker")
            yield query
            a.send_bytes(b"")
            check(p.wait(timeout=30)==0,"Worker exit")
        finally:
            a.close()
            if p.poll() is None:
                p.kill()
                p.wait()


def read(f,query):
    q=unpack(f/"motion.npz")
    idx=np.flatnonzero(q["stage"]==1)
    t=int(idx[-1])+1
    check(t in q["frames"],"Missing exposure")
    return query(camera(f/"arrival-wrist.png"),camera(f/"arrival-workspace.png"),q["q"][t-4:t+1])


def prove():
    s=REPORT/"opening-handoff-shadow.json"
    x=load(s)
    check(x["fit"]==digest(fg.FIT) and x["calibration"]==digest(fg.CAL),"Fit drift")
    proof=[]
    with isolated() as query:
        for r in x["rows"]:
            f=OLD_BASE/"slots"/r["slot"]
            check(digest(f/"seal.json")==r["seal"],"Changed record")
            audit=read(f,query)
            check(all(r[k]==audit[k] for k in ("checked","verified","distance","radius")),"Different prediction")
            proof.append(dict(slot=r["slot"],**audit))
    check(len(proof)==24,"Incomplete reproduction")
    once(REPLICA,dict(source=digest(s),rows=proof,wire_bytes=WIRE,adapter=digest(HERE/"gate_adapter.py"),
         dependencies={str(f.relative_to(ROOT)):digest(f) for f in files()}))
    print("Reproduced all 24 gates")


if __name__=="__main__":
    cv2.setNumThreads(1)
    prove()
