"""Image-conditioned, phase-aligned demonstration prior for constrained MPC."""
import json
from pathlib import Path
import cv2
import numpy as np


def image_features(rgb):
    # Fixed scene colours, measured at reset. No object masks from Isaac or scene coordinates.
    r,g,b=rgb.astype(np.int16).transpose(2,0,1)
    values=[]
    for mask in ((r>g+25)&(g>b+18),(g>r+32)&(g>b-9)):
        n,lab,stats,centers=cv2.connectedComponentsWithStats(mask.astype("uint8"),connectivity=8)
        if n<2: raise ValueError("Missing coloured component in workspace RGB")
        idx=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]))
        values.extend(centers[idx])
    return np.array(values)


def basis(x):
    return np.r_[1,x,[x[i]*x[j] for i in range(len(x)) for j in range(i,len(x))]]


def fit(data,out):
    index=json.loads((data/"index.json").read_text())
    samples=[]
    phases=["Start","Approach","Descend","Grasp","Lift","Set carry height","Cross divider","Lower","Release","Retreat","Settle"]
    durations={p:[] for p in phases}
    for ep in index:
        if ep["split"]!="train" or ep["cohort"]!="demonstration" or not ep["result"]["success"]:continue
        d=data/ep["path"]
        vid=cv2.VideoCapture(str(d/"rgb.mkv"));ok,frame=vid.read();vid.release()
        if not ok: raise IOError(str(d))
        f=image_features(frame[:,:640,::-1])
        m=json.loads((d/"episode.json").read_text())
        ranges={p["name"]:(p["first_frame"],p["last_frame"]) for p in m["phases"]}
        for p,(a,b) in ranges.items():durations[p].append(b-a+1)
        rows=[json.loads(l) for l in (d/"trajectory.jsonl").read_text().splitlines()]
        samples.append((f,ranges,np.array([r["joint_target_applied"] for r in rows]),ep["episode_id"]))
    lengths=[int(np.median(durations[p])) for p in phases]
    features=[];paths=[]
    for f,ranges,cmd,_ in samples:
        chunks=[]
        for phase,n in zip(phases,lengths):
            if phase not in ranges: a=b=ranges["Lift"][1]
            else:a,b=ranges[phase]
            steps=np.linspace(a,b,n)
            chunks.append(np.stack([np.interp(steps,np.arange(a,b+1),c) for c in cmd[a:b+1].T],axis=-1))
        features.append(f);paths.append(np.concatenate(chunks))
    mu=np.mean(features,axis=0);sd=np.maximum(np.std(features,axis=0),1.)
    x=np.stack([basis((f-mu)/sd) for f in features]); y=np.stack(paths)
    coeff=np.linalg.solve(x.T@x+.003*np.eye(x.shape[1]),x.T@y.reshape(len(y),-1))
    np.savez(out,coef=coeff,mu=mu,sd=sd,phases=phases,lengths=lengths,episode_ids=[s[-1] for s in samples])


class Prior:
    def __init__(self,path,rgb):
        with np.load(path) as f:
            x=(image_features(rgb)-f["mu"])/f["sd"]
            self.commands=(basis(x)@f["coef"]).reshape(-1,9).astype("float32")
    def target(self,t):
        return self.commands[min(t,len(self.commands)-1)]
