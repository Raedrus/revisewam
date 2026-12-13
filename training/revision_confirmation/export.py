"""Rebuild the deployed memory, without opening any calibration movement or reward record."""
import io,sys
import numpy as np
import torch
from training.revision_adaptation.rank import infer,load_locked
from training.revision_adaptation.adapters import dino,fingerprint
from training.revision_adaptation.guard import no_files,camera
from training.revision_sliding.sensors import rgb,PICKUP_WS_CROP_FRAC,WRIST_START_CROP_FRAC
from training.revision_encoders import features as enc
from .protocol import (BUNDLE,CAL,FIT,COMMANDS,RADIUS,require,read,verify,digest,write,hashes,publish)
from .policy import Policy
from .boundary import sensor_packet


def images(path):
    return [camera(path/f"start-{k}.png") for k in ("workspace","wrist")]


def passive(net,practice):
    dirs=sorted((CAL/"starts").iterdir())
    require(len(dirs)==12,"Passive start count")
    ds=[]
    for folder in dirs:
        rgb_pair=images(folder)
        with no_files():
            key=dino(net,rgb(rgb_pair[0],PICKUP_WS_CROP_FRAC),rgb(rgb_pair[1],WRIST_START_CROP_FRAC))
            ds.append(float(((key-practice)**2).sum(1).min()))
    require(max(ds)==RADIUS,"Radius reconstruction")
    return max(ds),hashes([p for d in dirs for p in d.glob("start-*.png")],CAL)


@torch.no_grad()
def export(check=False):
    if not check:
        require(not BUNDLE.exists(),"Refuse to replace a bundle")
    panel,net,banks=load_locked()
    keys=np.stack([banks[0,c]["keys"] for c in COMMANDS])
    for (s,c),bank in banks.items():
        require(np.array_equal(keys[COMMANDS.index(c)],bank["keys"]) and
                np.array_equal(keys[0,24:],bank["keys"][24:]),"Gallery identity")
    values=np.stack([[banks[s,c]["values"] for c in COMMANDS] for s in range(3)])
    radius,frames=passive(net,keys[0,24:])
    require(len(frames)==24,"Incomplete views")
    if not check:
        buf=io.BytesIO()
        np.savez(buf,keys=keys,values=values,radius=np.array(radius))
        publish(BUNDLE/"memory.npz",buf.getvalue())
        for seed,e in panel.items():
            buf=io.BytesIO()
            torch.save(dict(seed=seed,base=e.teacher.base.state_dict(),g=e.models["incumbent"].state_dict(),
                            head=e.teacher.head.state_dict()),buf)
            publish(BUNDLE/f"seed{seed}.pt",buf.getvalue())
        write(BUNDLE/"encoder.json",dict(checkpoint=enc.SHA,repo=read(enc.OUT/"protocol.json")["repo"]))
        write(BUNDLE/"runtime.json",hashes(BUNDLE.iterdir(),BUNDLE))
    policies=[Policy(s,net=net) for s in range(3)]
    for s,p in enumerate(policies):
        require(np.array_equal(p.mem["keys"],keys) and np.array_equal(p.mem["values"],values[s]),"Changed memory")
    for folder in sorted((CAL/"starts").iterdir()):
        packet=sensor_packet(folder)
        expected=infer(packet,panel,net,banks,alt=True)
        with np.load(folder/"encoders.npz") as z:
            q=z["q_start"]
        for s,p in enumerate(policies):
            for rollback in (True,False):
                record=p.predict(*images(folder),q,rollback=rollback)
                name="v3" if rollback else "matched_knn"
                require(record["route"]==name and record["scores"]==expected["arms"][str(s)][name],
                        "Exported scores differ from parent")
    require(fingerprint(panel,net)==read(FIT/"frozen.json"),"Model drift")
    proof=dict(radius=radius,frames=frames,practice_bank=digest(FIT/"artifacts.json"),exact=True,
               calibration_starts=12,calibration_motions_required=0,score_vectors=72,
               identity=digest(BUNDLE/"runtime.json"))
    if not check:
        write(BUNDLE/"proof.json",proof)
        write(BUNDLE/"seal.json",hashes(BUNDLE.iterdir(),BUNDLE))
    verify(BUNDLE,read(BUNDLE/"seal.json"))
    require(read(BUNDLE/"proof.json")==proof,"Passive calibration drift")
    print("Exact passive-RGB reconstruction and 72 deployed/rollback vectors",radius)


if __name__=="__main__":
    export("--check" in sys.argv)
