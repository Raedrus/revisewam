"""Decode every saved native tick. Check original bytes and the actual motor crops."""
import cv2
import numpy as np
from training.revision_v2.contracts import digest, load, check
from training.revision_v2.replay import unpack
from training.revision_v2.rgb import read_native
from training.revision_v2.sensors import images
from .contracts import OUT, REPORT, HERE, once
from .roles import schedule, ROLES
from .recovery import SLOT, check_incident


def audit(role):
    cv2.setNumThreads(1)
    result=[]
    for r in schedule(role):
        if r["slot"]==SLOT:
            check_incident()
            continue
        if not r["native"]:
            continue
        f=OUT/"slots"/r["slot"]
        seal=load(f/"seal.json")
        for k in ("sensors.mkv","exposures.json","images.npz","motion.npz","outcome.json"):
            check(digest(f/k)==seal[k],"Unsealed image source")
        m=unpack(f/"motion.npz")
        frames=m["frames"]
        b=load(f/"outcome.json")["boundaries"]
        required=set(range(0,b.get("withdrawal",len(m["targets"]))+1,3))|set(b.values())
        check(required==set(frames.tolist()), "Missing or extra scheduled frame")
        crops=unpack(f/"images.npz")["crops"]
        keys=[k for t,k in load(f/"exposures.json")["index"]]
        check(len(keys)==len(set(keys))==len(frames)==len(crops),"Duplicate or missing exposure")
        for i,(t,ws,wr) in enumerate(read_native(f,frames)):
            check(np.array_equal(images(ws,wr),crops[i]),"Motor crop diverged")
        result.append(dict(slot=r["slot"],seal=digest(f/"seal.json"),frames=len(keys)))
        print(r["slot"],len(keys),flush=True)
    once(REPORT/(role+"-native.json"),dict(source=digest(HERE/"exposures.py"),rows=result,
        exposures=sum(x["frames"] for x in result)))


if __name__=="__main__":
    import sys
    audit(sys.argv[1])
