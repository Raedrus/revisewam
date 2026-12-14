"""Offline comparison. The operational adapter returns one category and nothing else."""
from contextlib import contextmanager
from multiprocessing import Pipe
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import shutil
import subprocess
import sys
import time
import numpy as np
from training.revision_v2.contracts import check,digest,load
from .contracts import HERE,REPORT,OUT,once
from .journal import verify_authority
from .matched_fit import FIT,FREEZE,ROOT,WEIGHTS,FROZEN
from .matched_rgb import WIRE,NAMES,SHAPE
from .inspector_lock import isolated as a1
from .inspector_fit import pixels
from .review import Review21
from .review_isolation import isolated as original

ROLES=("inspector_challenge","inspector_execution")
ARMS=("original","visual","inspector",*NAMES)
PROOF=REPORT/"inspector-matched-isolation.json"


def packet(rgb):
    return Review21(*(np.ascontiguousarray(x) for x in rgb))


def query(a,rgb):
    check(type(rgb) is np.ndarray and rgb.shape==SHAPE and rgb.dtype==np.uint8,"Images only")
    a.send_bytes(rgb.tobytes())
    check(a.poll(20),"No response")
    result={}
    reply=WIRE.unpack(a.recv_bytes(WIRE.size))
    for i,k in enumerate(NAMES):
        c,p,lo,hi,sup=reply[5*i:5*i+5]
        check(c in (b"s",b"m",b"u") and np.isfinite([p,lo,hi]).all() and 0<=p<=1 and sup in (0.,1.),"Bad vote")
        result[k]=dict(call=c.decode(),p=p,supported=bool(sup))
        if sup and k!="binary":
            result[k]["range_mm"]=[lo,hi]
    return result


@contextmanager
def isolated():
    verify_authority("inspector-matched-freeze",digest(FREEZE))
    verify_authority("inspector-freeze",load(FIT)["fallback"])
    with TemporaryDirectory(prefix="rw21-height-") as tmp:
        d=Path(tmp)
        needed=[HERE/"matched_rgb.py",HERE/"inspector_rgb.py",WEIGHTS,FROZEN/"inspector.npz"]
        for p in needed:
            shutil.copyfile(p,d/p.name)
            check(digest(p)==digest(d/p.name),"Bad copy")
        identity=digest(b"".join(t.read_bytes() for t in needed[-2:]))
        a,b=Pipe()
        proc=subprocess.Popen([sys.executable,"-I","-B","matched_rgb.py",str(b.fileno())],cwd=d,pass_fds=[b.fileno()],
            env={"PATH":os.environ["PATH"],"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1"})
        b.close()
        try:
            check(a.poll(20) and a.recv_bytes(64)==identity.encode(),"Wrong weights")
            yield lambda rgb:query(a,rgb)
        finally:
            if proc.poll() is None:
                try:
                    a.send_bytes(b"")
                except BrokenPipeError:
                    pass
            a.close()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise
            check(proc.returncode==0,"Review process failed")


def category(read,images):
    """The only output eligible for a future qualified feedback reducer."""
    check(type(images) is Review21,"Only RGB review packets are admissible")
    images.__post_init__()
    rgb=np.stack([images.empty_near,images.empty_top,images.settled_near,images.settled_top])
    return read(rgb)["dense"]["call"]


def smoke():
    from .matched_rgb import assess,unpack,decode
    w=unpack(WEIGHTS.read_bytes())
    f=decode((FROZEN/"inspector.npz").read_bytes())
    items=load(ROOT/"inspector_fit.json")["items"]
    check(len(items)==192,"No full training panel")
    with isolated() as read:
        for tok in items:
            rgb=pixels(ROOT/"pairs"/tok["id"],tok)
            z=read(rgb)
            reference=WIRE.unpack(assess(rgb.tobytes(),w,f))
            for i,k in enumerate(NAMES):
                check((z[k]["call"],z[k]["p"])==(reference[5*i].decode(),reference[5*i+1]),"Inconsistent replay")
        check(category(read,packet(rgb))==z["dense"]["call"],"Interface drift")
    once(PROOF,dict(n=len(items),freeze=digest(FREEZE),code=digest(HERE/"matched_lock.py")))
    print("Isolated replay verified for",len(items))


def lock(role):
    check(role in ROLES and not (REPORT/(role+"-external.json")).exists(),"Wrong or graded panel")
    check(load(PROOF)==dict(n=192,freeze=digest(FREEZE),code=digest(HERE/"matched_lock.py")),"No isolation proof")
    register=ROOT/(role+".json")
    src=load(register)
    ctx=verify_authority(role,src["authority"])
    check(ctx["n"]==128 and ctx["role"]==role,"Wrong role")
    tokens=src["items"]
    check(len(tokens)==len({r["id"] for r in tokens}),"Repeated review")
    base=ROOT/"pairs" if role==ROLES[0] else OUT/"slots"
    rows=[]
    with original() as old,a1() as first,isolated() as read:
        for tok in tokens:
            d=base/tok["id"]
            started=load(d/"started.json")
            check(started["role"]==role and started["authority"]==src["authority"] and
                  started["started_ns"]>load(FIT)["frozen_ns"],"Late or wrong model")
            rgb=pixels(d,tok)
            c,p=old(packet(rgb))
            rows.append(dict(**tok,original=dict(call=c,prob=p),**first(rgb),**read(rgb)))
    check(not (REPORT/(role+"-external.json")).exists(),"Concurrent scoring")
    path=REPORT/(role+"-predictions.json")
    once(path,dict(proof=digest(PROOF),freeze=digest(FREEZE),source=digest(register),rows=rows,
                   role=role,n=ctx["n"],locked_ns=time.time_ns()))
    print("Prediction lock",role,len(rows),digest(path))


if __name__=="__main__":
    if sys.argv[1]=="smoke":
        smoke()
    else:
        lock(sys.argv[1])
