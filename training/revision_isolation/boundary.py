"""Rebuild forward inputs from decoded pixels and joint ticks alone, outside Isaac."""
import csv
import cv2
import numpy as np
import torch
from training.revision_stage2.predict import load_panel
from training.revision_sliding.audit import no_files
from training.revision_study.contracts import PICKUP_WS_CROP_FRAC,WRIST_START_CROP_FRAC,WRIST_HAND_CROP_FRAC
from training.rack_skills import tip_pose
from .protocol import OUT,REPORT,ROOT,checked,verify,read,require
from .integrity import store


def crop(path,frac):
    im=cv2.imread(str(path),cv2.IMREAD_COLOR)
    require(im.shape==(960,1280,3),"Unexpected raw sensor size")
    x0,y0,x1,y1=np.rint(np.array(frac)*[1280,960,1280,960]).astype(int)
    small=cv2.resize(im[y0:y1,x0:x1],(128,128),interpolation=cv2.INTER_AREA)
    return torch.from_numpy(small[:,:,::-1].copy()).permute(2,0,1).float()/255


def starts():
    ids=read(OUT/"issued.json")["ids"]
    ws,wr,qs=[],[],[]
    for sid in reversed(ids):
        path=OUT/"starts"/sid
        verify(path,read(path/"receipt.json"))
        with np.load(path/"encoders.npz",allow_pickle=False) as z:
            require(z.files==["q_start"] and z["q_start"].shape==(9,),"Extra initial data")
            qs.append(z["q_start"].copy())
        ws.append(crop(path/"start-workspace.png",PICKUP_WS_CROP_FRAC))
        wr.append(crop(path/"start-wrist.png",WRIST_START_CROP_FRAC))
    return torch.stack(ws),torch.stack(wr),torch.from_numpy(np.stack(qs))


def forecast(panel,ws,wr,q):
    with no_files():
        tip=torch.tensor(np.stack([tip_pose(v.numpy())[0] for v in q]),dtype=torch.float32)
        cmd=torch.full((len(q),1),12/32)
        goal=torch.tensor([[.34,.115,0.]]).expand(len(q),3)
        out=[]
        for s in range(3):
            e=panel[s]
            z=e.teacher.base.encode_start(ws,wr,q,tip)
            lift=e.teacher.base.rollout(z,cmd,goal)["z_lift"]
            out.append(e.models["incumbent"].rollout(ws,wr,q,z,lift,cmd,goal)["c_arr_hat"])
        return torch.stack(out).numpy()


def hand(panel,pixels,last_fingers):
    require(last_fingers.shape==(4,2) and pixels.shape==(3,128,128),"Bad hand packet")
    with no_files():
        f=torch.from_numpy(last_fingers)
        f=torch.cat([f,f.sum(1,keepdim=True)],1)[None]
        return torch.stack([panel[s].teacher.reader(pixels[None],f)[0] for s in range(3)]).numpy()


def reject(*args):
    raise ValueError("Unexpected placement head in a rack-free diagnostic")


@torch.no_grad()
def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    checked()
    verify(ROOT,read(OUT/"measured.json")["files"])
    verify(OUT,read(OUT/"issued.sha256.json"))
    panel=load_panel()
    for e in panel.values():
        for module in e.teacher.head.modules():
            module.register_forward_pre_hook(reject)
    pred=forecast(panel,*starts())
    with np.load(OUT/"start-features.npz") as bank:
        ref=np.stack([bank[f"pred{s}"] for s in range(3)])
    require(np.array_equal(pred[:,::-1],ref),"Sensor-only forecast replay")
    with (REPORT/"attempts.csv").open() as f:
        rows=list(csv.DictReader(f))
    seen=0
    for r in reversed(rows):
        if int(r["arrived"])==0:
            continue
        path=OUT/"trials"/r["trial"]
        verify(path,read(path/"receipt.json"))
        with np.load(path/"encoders.npz",allow_pickle=False) as z:
            fingers=z["history"][-4:,7:9].copy()
        out=hand(panel,crop(path/"arrival-wrist.png",WRIST_HAND_CROP_FRAC),fingers)
        expected=np.array([[float(r[f"code{s}_{i}"]) for i in range(4)] for s in range(3)])
        require(np.array_equal(out,expected),"Reader replay mismatch")
        seen+=len(panel)
    for e in panel.values():
        e.assert_frozen()
    counts=read(OUT/"measured.json")
    require(seen==3*counts["arrived"],"Reader coverage")
    audit=dict(forecasts=len(panel)*pred.shape[1],observations=seen,exact=True,
               placement_calls=0,order="reversed",grasp_targets=counts["grasp_steps"],
               carry_targets=counts["carry_steps"],reverse_delta=read(OUT/"issued.json")["reverse_max"],
               weight_lineage=[panel[s].teacher.provenance for s in range(3)])
    store(REPORT/"boundary.json",audit)
    print({k:v for k,v in audit.items() if k!="weight_lineage"})


if __name__=="__main__":
    main()
