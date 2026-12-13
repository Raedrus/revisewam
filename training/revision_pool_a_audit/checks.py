"""Independent scalar readback, projected silhouette controls and RGB sensitivity."""
import csv
import cv2
import numpy as np
from training.rack_skills import tip_pose,workspace_camera,wrist_camera
from .geometry import CORNERS,POSE,project,points,invert
from .common import ROOT,REPORT,OUT,PRIOR,N,verify,read,load,store,table,require
from .neighbors import operators,errors,gain,passes


def examples():
    from scipy.spatial.transform import Rotation
    # Independently project vertices from the world into a kinematically mounted camera.
    q=np.array([.25,.1,.5,-1.8,-.5,1.7,.6,.011,.012])
    origin,R,_=tip_pose(q)
    cam=wrist_camera(workspace_camera(1280,960),q)
    rng=np.random.default_rng(478301)
    for i in range(90):
        target=np.array([(-12,0,12)[i%3],rng.uniform(-.6,.6),rng.uniform(-11,-7),
                         rng.uniform(-2,2),rng.uniform(-3,3),rng.uniform(-2,2)])
        rot=Rotation.from_euler("xyz",target[3:][::-1],degrees=True).as_matrix()
        world=origin+((R@np.diag([1,-1,-1])@(rot@CORNERS.T+target[:3,None])).T)/1000
        xy=np.stack([cam.project(v) for v in world])
        require(np.allclose(xy,project(target),atol=1e-8,rtol=0),"Camera frame mismatch")
        img=np.zeros((960,1280,3),np.uint8)
        poly=cv2.convexHull(np.rint(xy-.5).astype(np.int32))
        cv2.fillConvexPoly(img,poly,(238,171,81))
        img[:328]=0
        img[424:516,:574]=0
        img[424:516,706:]=0
        pred,info=invert(points(img)[0])
        yield dict(case=i,**info,**{k+"_error":v for k,v in zip(POSE,pred-target,strict=True)})


def scalar_readback(rows,err):
    # Direct nested retrieval without using the production distance or weight matrices.
    bank=load(PRIOR/"cache.pt")
    x=np.hstack([bank["archive"][k].numpy() for k in ("ws","wr")]).astype(float)
    y=np.array([float(r["gap_mm"]) for r in rows])
    session=np.array([r["session"] for r in rows])
    cell=np.array([r["cell"] for r in rows])
    stop=np.array([r["stop"] for r in rows])
    values={}
    for ctrl in ("cell","same_stop"):
        for i in range(len(y)):
            sub=(cell==cell[i])&(session!=session[i])&(np.arange(len(y))<N)
            if ctrl=="same_stop":
                sub&=stop==stop[i]
            ix=np.flatnonzero(sub)
            j=ix[np.argmin(np.linalg.norm(x[ix]-x[i],axis=1))]
            key=(ctrl,rows[i]["trial"])
            values[key,"mean"]=abs(y[i]-y[ix].mean())
            values[key,"start_1"]=abs(y[i]-y[j])
            for s in range(3):
                code=bank["hybrid"][s]["archive"].numpy().astype(float)
                def residual(index):
                    pool=ix[session[ix]!=session[index]]
                    k=pool[np.argmin(np.linalg.norm(code[pool]-code[index],axis=1))]
                    return y[index]-y[k]
                values[key,f"resid{s}_1_start"]=abs(residual(i)-residual(j))
    diffs=[abs(v-float(err[key][method])) for (key,method),v in values.items()]
    require(max(diffs)<1e-5,"Independent v3 residual check failed")
    return dict(n=len(diffs),maximum=max(diffs))


def rgb_sensitivity(rows):
    # Exploratory control after seeing the first comparison. No change to the DINO screen.
    from .analysis import extract
    dist,targets=extract(rows)
    dist["start"]=dist["rgb"]
    session=np.array([r["session"] for r in rows])
    dev=sorted(set(session[N:]))
    cell=np.array([r["cell"] for r in rows])
    stop=np.array([r["stop"] for r in rows])
    ref=np.arange(len(rows))<N
    out=[]
    for ctrl,stratum in (("cell",cell),("same_stop",np.char.add(cell,stop))):
        for physical in (False,True):
            valid=np.array([r["valid"]=="True" or not physical for r in rows])
            ops,support=operators(dist,valid,session,stratum,ref)
            for name,y in targets.items():
                if physical!=(name in POSE):
                    continue
                e=errors(ops,support,y)
                for seed in (-1,0,1,2):
                    scores={}
                    for split,sub in dict(train=ref,development=~ref,dev0=session==dev[0],dev1=session==dev[1]).items():
                        scores[split]={}
                        for k in (1,3):
                            base,key=("mean",f"start_{k}") if seed==-1 else (
                                      f"resid{seed}_{k}_mean",f"resid{seed}_{k}_start")
                            scores[split][k]=gain(e[base][sub&support].mean(),e[key][sub&support].mean())
                    out.append(dict(metric=name,control=ctrl,scope="raw" if seed<0 else f"seed{seed}",
                           passes=passes(scores),**{f"{s}_gain{k}":v for s,kv in scores.items() for k,v in kv.items()}))
    table("rgb-sensitivity.csv",out)


def main():
    verify(ROOT,read(OUT/"retrieval.json"))
    with (REPORT/"measurements.csv").open() as f:
        rows=list(csv.DictReader(f))
    with (REPORT/"errors.csv").open() as f:
        err={(r["control"],r["trial"]):r for r in csv.DictReader(f) if r["metric"]=="gap_mm"}
    gap=scalar_readback(rows,err)
    tests=list(examples())
    valid=[r for r in tests if r["valid"]]
    require(len(valid)>70,"Poor synthetic support")
    table("synthetic.csv",tests)
    synth={k:np.percentile([abs(r[k+"_error"]) for r in valid],[50,90,100]).tolist() for k in POSE}
    rgb_sensitivity(rows)
    report=dict(synthetic=dict(total=len(tests),valid=len(valid),absolute_error_p50_p90_max=synth),
                scalar_readback=gap,valid=sum(r["valid"]=="True" for r in rows),
                clipped=sum(r["clipped"]=="True" for r in rows))
    store(REPORT/"checks.json",report)
    print(report)


if __name__=="__main__":
    main()
