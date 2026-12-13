"""Independent numerical and inference checks before opening evaluation."""
import time,sys
import numpy as np
import torch
from training.rack_skills import tip_pose
from training.revision_study.contracts import Start
from .protocol import (ROOT,RUN,FIT,OUT,PRACTICE,COMMANDS,GOAL,ARMS,RIDGE,registered,
                       require,verify,hashes,write,read,digest)
from .adapters import fingerprint,design,dino,neighbors
from .guard import no_files
from .fit import packet,training_features
from .rank import infer,load_locked


def mock_start(pack,i):
    q=pack["q"][i]
    # Disposable synthetic nest for scorer compatibility only. No fitting or physical outcome.
    return Start(pack["ws"][i],pack["wr"][i],q,torch.tensor(tip_pose(q.numpy())[0],dtype=torch.float32),
                 torch.tensor(GOAL),torch.zeros(3,128,128))


@torch.no_grad()
def verify_fit():
    panel,net,banks=load_locked()
    before=fingerprint(panel,net)
    checks=[]
    high=0.
    for cmd in COMMANDS:
        data=packet(cmd)
        indices=[*range(24),*range(24,42,3)]
        with no_files():
            keys=np.stack([dino(net,data["ws"][i],data["wr"][i]) for i in indices])
            for s,e in panel.items():
                bank=banks[s,cmd]
                values=[]
                for i in indices:
                    sl=slice(i,i+(3 if i>=24 else 1))
                    values.append(training_features(e,data["ws"][i],data["wr"][i],data["q"][i],
                                                   data["hand"][sl],data["fingers"][sl],cmd))
                c,y,g=map(np.stack,zip(*values))
                require(np.array_equal(bank["keys"],keys) and np.array_equal(y,bank["values"]),"Feature drift")
                require(np.array_equal(g[:24],bank["reuse"][:24]),"Historical reuse mismatch")
                for i in range(24,30):
                    dist=((y[i]-y[:24])**2).sum(1)
                    mapped=g[:24][dist==dist.min()].mean(0)
                    require(np.allclose(mapped,bank["reuse"][i],rtol=1e-12,atol=1e-12),"Reuse drift")
                for name in RIDGE:
                    rows=slice(24,None) if name=="no_replay" else slice(0,24 if name=="archive_only" else 30)
                    f=np.stack([design(name,k,j) for k,j in zip(keys,c)])
                    weights=np.r_[np.full(24,.25),np.ones(6)][rows]
                    x=f[rows]*np.sqrt(weights[:,None])
                    target=(y-g)[rows]*np.sqrt(weights[:,None])
                    expected=(f@x.T)@np.linalg.solve(x@x.T+.1*np.eye(len(x)),target)
                    actual=f@bank[name]
                    high=max(high,float(abs(actual-expected).max()))
                    require(np.allclose(expected,actual,atol=1e-8,rtol=1e-8),"Independent coefficient check")
        for i in (0,24,39):
            start=mock_start(data,i)
            r=infer(start,panel,net,banks)
            require(r==infer(start,panel,net,banks,alt=True),"Endpoint mismatch")
            checks.append([cmd,i])
    require(fingerprint(panel,net)==before,"Frozen drift")
    return dict(probes=checks,dual_max=high,arms=list(ARMS),models=45,exact=True)


def main():
    registered()
    verify(FIT,read(FIT/"input.json"))
    verify(ROOT,read(PRACTICE/"verification.json")["files"])
    verify(PRACTICE,read(PRACTICE/"issued.sha256.json"))
    audit=verify_fit()
    if "--check" in sys.argv:
        require(read(FIT/"readback.json")["audit"]==audit,"Changed lock replay")
        verify(RUN,read(FIT/"lock.json"))
    else:
        require(not OUT.exists(),"Early evaluation")
        write(FIT/"readback.json",dict(audit=audit,verified_ns=time.time_ns()))
        write(FIT/"lock.json",hashes([RUN/"precommit.json",PRACTICE/"verification.json",
            FIT/"input.json",FIT/"artifacts.json",FIT/"readback.json"],RUN))
    print("Independent endpoint check",audit,flush=True)


if __name__=="__main__":
    main()
