"""Offline regression against learner-state labels before any comparison moves.

This exercise cannot establish closed-loop performance. No physical or
validation fields are read and all prespecified ensemble members are retained.
"""
import numpy as np
from pathlib import Path
from tempfile import TemporaryDirectory
from training.revision_v2.contracts import check,digest,load
from training.revision_v2.replay import unpack
from .contracts import OUT, REPORT, HERE, once
from .executor import isolated, guarded
from .motor_worker import ARMS
from .instrument import read,packets,LOG
from .fit_actor import verified
from .roles import ROLES,schedule
from .events import OpeningMemory
from .corrections import read as queries


def check_actor():
    key=verified()
    authority=digest(REPORT/"actor_rollin_fit-authority.json")
    rows=schedule(ROLES[0])
    # First eligible post-release roll-in in each layout, selected by training mask only.
    chosen={}
    for r in rows:
        if r["layout"] not in chosen:
            target=queries(r,True)
            if target and (target["phase"]>=2).any():
                chosen[r["layout"]]=r
    check(len(chosen)==2,"No supported test")
    reports=[]
    with TemporaryDirectory(prefix="rw21-verify-") as tmp:
        broker=isolated(Path(tmp),key)
        try:
            for row in chosen.values():
                f=OUT/"slots"/row["slot"]
                m,meta,cmd,crops=read(row,authority)
                original=np.fromfile(f/"policy.bin",dtype=LOG)
                target=queries(row,True)
                records=list(packets(f,m,meta,cmd,crops))
                p3=None
                for arm in ARMS:
                    outputs=[]
                    count=0
                    consecutive=0
                    mem=OpeningMemory()
                    for p,px,accepted in records:
                        raw,_=broker.predict(p,px,arm)
                        if p.stage!=2 or arm=="P0":
                            check(np.array_equal(raw[:152],original[p.tick]["values"]),"Frozen actor drift")
                        if p.stage==2 and count:
                            mem.step(p.q[-2,7:].sum(dtype=np.float64),p.previous[7:].sum(dtype=np.float64),
                                     p.q[-1,7:].sum(dtype=np.float64))
                        check(raw[-1]==mem.opened_once,"Leaky opening bit")
                        if p.stage==2 and accepted:
                            count+=1
                            outputs.append(raw)
                    raw=np.stack(outputs)
                    if arm=="P3":
                        p3=raw
                    if arm=="P5":
                        check(np.array_equal(p3,raw),"Control model changed")
                    at=target["mask"][:,0]
                    after=at & (target["phase"]>=2)
                    check(np.array_equal(raw[:,-1],target["opened"]),"Training/inference chronology")
                    pred=raw[:,7]>=.0225
                    if arm=="P5":
                        pred |= raw[:,-1]==1
                    y=target["chunk"][:,0,7]>=.0225
                    reports.append(dict(slot=row["slot"],arm=arm,packets=len(records),post=int(after.sum()),
                        post_disagreements=int(((pred!=y)&after).sum()),prefix=int((at&~after).sum()),
                        prefix_disagreements=int(((pred!=y)&at&~after).sum()),replay=digest(raw.tobytes())))
                    print(reports[-1],flush=True)
        finally:
            broker.close()
    once(REPORT/"actor-offline.json",dict(bundle=key,source=digest(HERE/"check_actor.py"),
         scope="Frozen-input replay on training states. No claim of executed success.",rows=reports))


if __name__=="__main__":
    check_actor()
