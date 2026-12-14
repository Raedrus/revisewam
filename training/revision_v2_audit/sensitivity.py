"""Registration sensitivity only. Perturbations have no assigned truth or task credit."""
import numpy as np
import torch
from training.revision_v2.contracts import check,serial
from training.revision_v2.features import dino,patches
from training.revision_v2.cohorts import locked
from training.revision_v2.dataset import read
from training.revision_v2.targets import downstream
from training.revision_v2.fit import observed_code
from .fixture import SEEDS,validate,load_core,delta
from .provenance import DEST


def shift(rgb,i,j):
    # Nearest boundary replication at the 128 px network input.
    return rgb[:,np.clip(np.arange(128)-i,0,127)][:,:,np.clip(np.arange(128)-j,0,127)]


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    net=dino()
    items=[read("archive",r) for r in locked('archive')['rows'] if r['role']=='B_old_valid']
    measured=downstream(items,'cpu')
    def hand_patch(x):
        return torch.stack([patches(net,np.ascontiguousarray(i[None]))[0].permute(1,2,0).reshape(16,384).cpu() for i in x])
    hand=np.stack([i["arrival_hand"] for i in items])
    nest=np.stack([i["nest"] for i in items])
    check(torch.equal(hand_patch(hand),measured['patch']),"Reader feature mismatch")
    models={s:load_core(validate(s),"cpu")[0] for s in SEEDS}
    result=[]
    for i,j,dn in [(0,1,0),(0,-1,0),(1,0,0),(-1,0,0),(0,0,-1),(0,0,1)]:
        def transform(x):
            return np.clip(shift(x,i,j).astype(np.int16)+dn,0,255).astype(np.uint8)
        h=transform(hand)
        a=transform(nest)
        picture=lambda z:torch.tensor(z).permute(0,3,1,2).float()/255
        mods=dict(hand=picture(h),patch=hand_patch(h))
        for s,m in models.items():
            c=observed_code(m["reader"],measured)
            v=m["fixture"](measured["nest"])
            def predict(x,z):
                return m["score"](x,z,measured["g"])["logits"]
            base=predict(c,v)
            what=observed_code(m["reader"],measured|mods)
            result.append(dict(seed=s,dy=i,dx=j,brightness=dn,wrist=delta(base,predict(what,v)),
                nest=delta(base,predict(c,m["fixture"](picture(a))))))
    (DEST/"sensitivity.json").write_bytes(serial(result))
    for s in SEEDS:
        for f,light in ((k,b) for k in ("nest","wrist") for b in (False,True)):
            rows=[r[f] for r in result if r["seed"]==s and bool(r["brightness"])==light]
            print(s,f,light,float(np.mean([x["joint"] for x in rows])),sum(x["flips"] for x in rows))


if __name__=="__main__":
    main()

