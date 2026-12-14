"""H2 over every conditioned start. Read without final images, scores or labels."""
from collections import Counter
import cv2
import numpy as np
import torch
from training.revision_v2.features import dino
from training.revision_v2.contracts import check,digest,load,verify
from training.revision_v2.replay import camera,unpack
from training.revision_v2.handoff import arrival
from . import foreground_study as fg,handoff_fit as ref,handoff
from .visibility import observed_hold
from .hold_reference import reference,Unseen
from .opening import LEDGER,BASE,TEST,HERE,REPORT,once
from .journal import verify_authority


def review():
    verify_authority(fg.LOCK,digest(REPORT/(fg.LOCK+"-authority.json")))
    cfg=load(fg.CAL)
    check(cfg["fit"]==digest(fg.FIT),"Different calibration")
    ids=[r["slot"] for r in load(LEDGER)["rows"] if r["role"]==TEST and r["variant"]=="conditioned"]
    model=dino()
    output=[]
    for i in ids:
        f=BASE/"slots"/i
        seal=load(f/"seal.json")
        verify(f,{k:seal[k] for k in ("motion.npz","arrival-wrist.png","arrival-workspace.png")})
        m=unpack(f/"motion.npz")
        t=int(np.flatnonzero(m["stage"]==1)[-1])+1
        h=m["q"][t-4:t+1]
        wr,ws=camera(f/"arrival-wrist.png"),camera(f/"arrival-workspace.png")
        with fg.learner():
            pack=fg.tensorize([(wr,ws,h)],model)
            p=ref.predict("multi",pack)[0]
        q=h[-1]
        cal=cfg["arms"]["multi"]
        resp=handoff.decision(q,p,pack[2].cpu().numpy()[0],cal)
        verified=observed_hold(wr,ws,h) is not None
        if resp is True and not verified:
            resp=None
        output.append(dict(slot=i,seal=digest(f/"seal.json"),legacy=arrival(wr,q),checked=resp,verified=verified,
              distance=handoff.location(q,p["centre_mm"]),radius=float(np.linalg.norm(p["sd_mm"])*cal["factor"])))
    check(len(output)==24,"Missing exposure")
    once(REPORT/"opening-handoff-shadow.json",dict(source=digest(HERE/"entry_readback.py"),rows=output,
          fit=digest(fg.FIT),calibration=digest(fg.CAL),meaning="Post hoc only. No action or outcome in the estimate."))
    print(Counter((r["legacy"],r["checked"]) for r in output))
    print([r for r in output if not r["legacy"]])


if __name__=="__main__":
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    review()
