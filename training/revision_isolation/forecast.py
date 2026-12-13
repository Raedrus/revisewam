"""Sealed sensors only. Neither rack metadata nor a synthetic nest image is supplied."""
import io,time
import cv2
import torch
from torch.nn import functional as F
import numpy as np
from training.revision_encoders import features as enc
from training.revision_stage2.predict import load_panel
from training.revision_sliding.audit import no_files
from training.revision_study.contracts import command,image,PICKUP_WS_CROP_FRAC,WRIST_START_CROP_FRAC
from training.revision_study.fit import named_hashes
from training.rack_skills import tip_pose
from .protocol import OUT,checked,GOAL,CMD,verify,read,write,digest,hashes,publish,require


def inputs(path):
    verify(path,read(path/"receipt.json"))
    with np.load(path/"encoders.npz",allow_pickle=False) as z:
        require(z.files==["q_start"] and z["q_start"].shape==(9,),"Unexpected input")
        q=z["q_start"]
    return (image(path/"start-workspace.png",PICKUP_WS_CROP_FRAC),
            image(path/"start-wrist.png",WRIST_START_CROP_FRAC),
            torch.from_numpy(q),torch.tensor(tip_pose(q)[0],dtype=torch.float32))


@torch.no_grad()
def score(packet,panel,net):
    ws,wr,q,tip=[torch.stack(x) for x in zip(*packet)]
    cmd=command(CMD).expand(len(ws),-1)
    goal=torch.tensor(GOAL).expand(len(ws),-1)
    with no_files():
        rgb=torch.cat([F.avg_pool2d(x,8).flatten(1) for x in (ws,wr)],1)
        start=torch.cat([F.avg_pool2d(enc.extract(net,x)[0],4).flatten(1) for x in (ws,wr)],1)
        result=dict(rgb=rgb.numpy(),start=start.numpy())
        for k,e in panel.items():
            z=e.teacher.base.encode_start(ws,wr,q,tip)
            base=e.teacher.base.rollout(z,cmd,goal)
            code=e.models["incumbent"].rollout(ws,wr,q,z,base["z_lift"],cmd,goal)["c_arr_hat"]
            require(code.shape==(len(ws),4),"Bad code shape")
            result[f"pred{k}"]=code.numpy()
            e.assert_frozen()
    return result


def run(issue=False):
    cv2.setNumThreads(1)
    enc.configure("cuda")
    panel=load_panel()
    net=enc.vit()
    before=named_hashes(net)
    with torch.no_grad():
        enc.extract(net,torch.zeros(2,3,128,128))
    m=checked()
    ids=[x["scene"] for b in m["blocks"] for x in b["starts"]]
    files=[OUT/"starts"/i/"receipt.json" for i in ids]
    # Independent reread in reverse order, restored to the original batching.
    first=score([inputs(p.parent) for p in files],panel,net)
    second=score([inputs(p.parent) for p in files[::-1]][::-1],panel,net)
    require(len(set(ids))==48 and before==named_hashes(net),"Encoder change")
    for key,x in first.items():
        require(np.array_equal(x,second[key]) and np.isfinite(x).all(),"Invalid replay "+key)
    # Reverse the actual forward pass as a separate order-dependence test.
    rev=score([inputs(p.parent) for p in reversed(files)],panel,net)
    delta={k:float(np.max(np.abs(v-rev[k][::-1]))) for k,v in first.items()}
    for k,v in first.items():
        require(np.allclose(v,rev[k][::-1],rtol=1e-5,atol=2e-5),"Batch dependence "+k)
    require(before==named_hashes(net),"Encoder drift")
    if issue:
        require(not (OUT/"trials").exists(),"Motion already started")
        data=io.BytesIO()
        np.savez(data,**first)
        publish(OUT/"start-features.npz",data.getvalue())
        write(OUT/"issued.json",dict(ids=ids,issued_ns=time.time_ns(),dino=enc.SHA,exact=True,reverse_max=delta))
        write(OUT/"issued.sha256.json",hashes(files+[OUT/"start-features.npz",OUT/"issued.json",OUT/"precommit.sha256.json"],OUT))
    verify(OUT,read(OUT/"issued.sha256.json"))
    require(read(OUT/"issued.json")["ids"]==ids,"Changed start order")
    with np.load(OUT/"start-features.npz") as bank:
        for k,v in first.items():
            require(np.array_equal(v,bank[k]),"Forecast mismatch")
    print("Replayed",len(ids),"starts for",len(panel),"seeds")


if __name__=="__main__":
    import sys
    run("--issue" in sys.argv)
