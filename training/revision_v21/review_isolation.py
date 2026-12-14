"""Compile a frozen pixel-only reviewer and reproduce closed staged decisions."""
from contextlib import contextmanager
from multiprocessing import Pipe
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import os
import sys
import shutil
import numpy as np
from training.revision_v2.contracts import ROOT,check,load,digest,verify,publish
from .contracts import HERE,REPORT,once
from .review_fit import BUNDLE,FIT,CAL,PRED,RESULT,PLAN
from .review_worker import REPLY,pack

PROOF=REPORT/"review-isolation.json"
FILES=("training/revision_v21/review_worker.py","training/revision_v21/review.py",
       "training/revision_v2/contracts.py")


def assemble(folder):
    fitted=load(FIT)
    cal=load(CAL)
    check(fitted["seal"]==digest(BUNDLE/"seal.json") and cal["fit"]==digest(FIT)
          and cal["threshold"] is not None and load(PRED)["calibration"]==digest(CAL)
          and load(RESULT)["predictions"]==digest(PRED),"Detached staged scores")
    verify(BUNDLE,load(BUNDLE/"seal.json"))
    for k in FILES:
        p=folder/k
        p.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(ROOT/k,p)
        (p.parent/"__init__.py").touch()
    (folder/"training/__init__.py").touch()
    target=folder/"frozen"
    target.mkdir()
    weights={}
    for i,seed in enumerate(load(PLAN)["fit"]["seeds"]):
        src=BUNDLE/(str(seed)+".pt")
        dst=target/(str(i)+".pt")
        shutil.copyfile(src,dst)
        weights[dst.name]=digest(dst)
        check(weights[dst.name]==load(BUNDLE/"seal.json")[src.name],"Weight mismatch")
    publish(target/"seal.json",dict(weights=weights,cutoff=cal["threshold"]))
    return digest(target/"seal.json")


class ReadOnlyReview:
    def __init__(self,channel,identity):
        self.channel=channel
        self.identity=identity

    def __call__(self,packet):
        self.channel.send_bytes(pack(packet))
        check(self.channel.poll(40),"Reviewer did not reply")
        c,*p=REPLY.unpack(self.channel.recv_bytes(REPLY.size))
        check(c in (b"s",b"m",b"u") and np.isfinite(p).all() and abs(sum(p)-1)<1e-4,"Bad reply")
        return c.decode(),p


@contextmanager
def isolated(proof=True):
    with TemporaryDirectory(prefix="rw21-review-") as tmp:
        d=Path(tmp)
        identity=assemble(d)
        if proof:
            cert=load(PROOF)
            check(load(RESULT)["passed"] and cert["identity"]==identity and cert["all_calls"]
                  and cert["predictions"]==digest(PRED) and cert["code"]==digest(HERE/"review_isolation.py"),
                  "Unverified reviewer")
            verify(ROOT,cert["sources"])
        a,b=Pipe()
        process=subprocess.Popen([sys.executable,"-B","-u","-m","training.revision_v21.review_worker",
                                  str(b.fileno())],pass_fds=(b.fileno(),),cwd=d,
                  env={**os.environ,"PYTHONPATH":tmp,"PYTHONNOUSERSITE":"1"})
        b.close()
        try:
            check(a.poll(80) and a.recv_bytes()==identity.encode(),"Unverified worker")
            yield ReadOnlyReview(a,identity)
        finally:
            if process.poll() is None:
                try:
                    a.send_bytes(b"")
                except BrokenPipeError:
                    pass
            a.close()
            try:
                status=process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                raise
            check(status==0,"Worker failed")


def replay():
    from .review_labels import inputs
    calls=[]
    diff=[]
    with isolated(proof=False) as worker:
        for r in load(PRED)["rows"]:
            label,p=worker(inputs(r))
            calls.append(r["call"]==label)
            diff.append(float(np.max(np.abs(np.subtract(p,r["p"])))))
        check(len(calls)==48 and all(calls) and max(diff)<1e-4,"Reviewer replay drift")
        info=dict(n=len(calls),identity=worker.identity,all_calls=all(calls),max_prob_diff=max(diff),
                  predictions=digest(PRED),code=digest(HERE/"review_isolation.py"),
                  sources={k:digest(ROOT/k) for k in FILES},
                  scope="Replayed frozen staged calls, batch one. No new labels or policy trials.")
    once(PROOF,info)
    print(info)


if __name__=="__main__":
    replay()
