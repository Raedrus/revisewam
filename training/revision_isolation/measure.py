"""Audit the entire motion from legal packets and measure frozen arrival evidence."""
import io,csv
import cv2
import numpy as np
import torch
from training.revision_pool_a_audit.geometry import invert,points,crop,POSE,CROP
from training.revision_sliding.audit import camera,no_files
from training.revision_stage2.predict import load_panel,_arrival
from training.revision_discovery.data import checked_save
from .protocol import (OUT,ROOT,HERE,REPORT,checked,verify,read,digest,hashes,require)
from .integrity import check_setup,start_packet,store
from .motor import original,execute


def table(name,rows):
    buf=io.StringIO()
    w=csv.DictWriter(buf,list(dict.fromkeys(k for r in rows for k in r)))
    w.writeheader()
    w.writerows(rows)
    checked_save(REPORT/name,buf.getvalue().encode())


def replay(motor,folder,item,cfg,record):
    views,q=start_packet(item)
    with np.load(folder/"encoders.npz",allow_pickle=False) as z:
        history,targets=z["history"],z["targets"]
        require(len(history)==len(targets)+1==record["commands"]+1 and np.array_equal(q,history[0])
                and np.array_equal(q,z["q_start"]) and np.array_equal(history[-4:],z["q_arrival_hist"]),
                "Misaligned motion")
    new=[]
    boundary=[]
    def sense():
        return None,None,history[len(new)]
    def step(x):
        require(len(new)<len(targets) and np.array_equal(x,targets[len(new)]),"Changed command")
        new.append(x.copy())
    def lift():
        boundary.append(len(new))
        return lift_image,sense()[2]
    lift_image=camera(folder/"lift-wrist.png") if record["lift"] else None
    live=[camera(folder/f"live-{name}.png") for name in ("workspace","wrist")]
    with no_files():
        try:
            result=execute(motor,views,q,step,sense,lift,cfg)
        except ValueError as exc:
            result=dict(lifted=False,arrived=False,error=str(exc))
        try:
            xyz,_=motor.table_tab_pose(*live,q)
        except ValueError:
            xyz=None
    require(len(new)==len(targets) and boundary==record["lift"] and result==record["motor"],"Motion replay")
    shift=None if xyz is None or "xyz" not in result else float(1000*np.linalg.norm(xyz-np.array(result["xyz"])))
    return dict(grasp_steps=boundary[0] if boundary else len(new),carry_steps=len(new)-boundary[0] if boundary else 0,
                lifted=int(result["lifted"]),arrived=int(result["arrived"]),correction_mm=result.get("correction"),
                measured_stroke_mm=result.get("stroke"),live_delta_mm=shift,
                live_equal=all(np.array_equal(a,b) for a,b in zip(views,live)),error=result.get("error",""))


def pose(folder,row):
    for prefix,source,strict in (("lift_","lift",False),("","arrival",False),("strict_","arrival",True)):
        vals={k:None for k in POSE}
        info=dict(valid=False,clipped=None,bound=None,rms_px=None,min_singular=None)
        if row["arrived"]:
            im=camera(folder/f"{source}-wrist.png")
            try:
                p,info=invert(points(im,strict)[0])
                vals=dict(zip(POSE,p.tolist(),strict=True))
            except ValueError:
                pass
        row.update({prefix+k:v for k,v in (vals|info).items()})


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    m=checked()
    verify(ROOT,read(OUT/"setup-check.json")["files"])
    verify(OUT,read(OUT/"issued.sha256.json"))
    seal=digest(OUT/"issued.sha256.json")
    issued=(OUT/"issued.sha256.json").stat().st_mtime_ns
    ids={x["trial"] for b in m["blocks"] for x in b["trials"]}
    require({p.name for p in (OUT/"trials").iterdir()}==ids and len(ids)==192,"Missing attempts")
    require({p.stem for p in (OUT/"audit/setup").glob("*.json")}==ids|set(read(OUT/"issued.json")["ids"]),"Setup coverage")
    logs=[read(p) for p in (OUT/"logs").glob("*.json")]
    require(sum(r["code"]==0 for r in logs)==8,"Incomplete sessions")
    motor=original()
    panel=load_panel()
    files=[OUT/"issued.sha256.json",OUT/"setup-check.json",HERE/"measure.py",*(OUT/"logs").glob("*.json")]
    rows=[]
    deltas=[]
    for b in m["blocks"]:
        proc=next(x for x in logs if x["phase"]=="execute" and x["index"]==b["index"] and x["code"]==0)
        require(issued<=proc["start"],"Late seal")
        last=proc["start"]
        for pos,item in enumerate(b["trials"]):
            folder=OUT/"trials"/item["trial"]
            path,delta=check_setup(b,item)
            files.extend([path,folder/"receipt.json"])
            deltas.append(delta)
            verify(folder,read(folder/"receipt.json"))
            att=read(folder/"attempt.json")
            rec=read(folder/"record.json")
            require(att["seal"]==seal and att["scene"]==item["scene"] and att["trial"]==item["trial"] and att["source"]==item["source"]
                    and last<=att["started"]<=rec["end"]<=proc["end"],"Wrong attempt order")
            last=rec["end"]
            row=dict(block=b["index"]+1,order=pos+1,**item)
            row.update(replay(motor,folder,item,m["breakaway"],rec))
            pose(folder,row)
            row.update({n:None for n in ("gap_mm","asymmetry_mm",*CROP)})
            if row["arrived"]:
                h=_arrival(folder)
                f=h.fingers.numpy().astype(float)*1000
                row.update(gap_mm=f[:,2].mean(),asymmetry_mm=(f[:,0]-f[:,1]).mean())
                try:
                    row.update(dict(zip(CROP,crop((h.wrist.permute(1,2,0).numpy()*255).round().astype(np.uint8)),strict=True)))
                except ValueError:
                    pass
                with no_files():
                    for k,e in panel.items():
                        z=e.teacher.reader(h.wrist[None],h.fingers[None]).flatten()
                        require(z.shape==(4,) and torch.isfinite(z).all(),"Reader")
                        row.update({f"code{k}_{i}":float(v) for i,v in enumerate(z)})
            rows.append(row)
        print("Replayed",len(rows),flush=True)
    for e in panel.values():
        e.assert_frozen()
    table("attempts.csv",rows)
    store(OUT/"measured.json",dict(files=hashes(files+[REPORT/"attempts.csv"]),max_setup_delta_m=max(deltas),
             **{k:sum(x[k] for x in rows) for k in ("lifted","arrived","grasp_steps","carry_steps","valid","lift_valid","strict_valid")}))
    print({k:v for k,v in read(OUT/"measured.json").items() if k!="files"})


if __name__=="__main__":
    main()
