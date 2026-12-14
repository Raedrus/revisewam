"""Descriptive comparison only. Bootstrap siblings together using the assignment parent."""
import numpy as np
from .contracts import REPORT,HERE,once,load,digest,check


def pairs(rows,arm):
    ids=sorted({r["group"] for r in rows})
    check(len(ids)==8 and len(rows)==32,"Changed comparison")
    def decision(r):
        return r["incumbent"] if arm=="incumbent" else r[arm]["accepted"]
    measures=(lambda r:r["checked"]["accepted"],decision,lambda r:True)
    group=np.array([[sum(r["group"]==g and r["valid"] is True and f(r) is True for r in rows)
                    for f in measures] for g in ids])
    a=group[np.random.default_rng(2182).integers(0,len(ids),(10000,len(ids)))].sum(1)
    good=a[:,2]>0
    delta=(a[good,0]-a[good,1])/a[good,2]
    return dict(counts=group.sum(0).tolist(),limits=np.quantile(delta,[.025,.975]).tolist(),
                positive=int((group[:,0]>group[:,1]).sum()),negative=int((group[:,0]<group[:,1]).sum()),
                different=sum(decision(r)!=r["checked"]["accepted"] for r in rows),parents=len(ids))


if __name__=="__main__":
    path=REPORT/"foreground-challenge.json"
    rows=load(path)["rows"]
    info={}
    for k in ("free","flat2"):
        sub=[r for r in rows if r["mode"]==k and r["sample"]=="arrival"]
        info[k]={arm:pairs(sub,arm) for arm in ("previous","multi","wrist","incumbent")}
        print(k,info[k])
    once(REPORT/"foreground-pairs.json",dict(source=digest(HERE/"foreground_pairs.py"),
          result=digest(path),summary=info,scope="Post hoc comparison on measurable valid arrivals only."))
