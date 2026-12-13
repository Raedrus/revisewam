"""Show a blank tile for a missing photograph, and require an unknown vote."""
import random,sys
import cv2
import numpy as np
from .common import OUT,ROOT,read,verify,write,hashes,publish,require
from .review import commit
root=OUT/"dev"


def main(args):
    spec=read(root/"continuation.json")
    verify(ROOT,spec["files"])
    ids=sorted(p.name for p in (root/"scoring").iterdir())
    random.Random(478122).shuffle(ids)
    missed={i for i,t in enumerate(ids) if not (root/"audit/attempts"/t/"receipt.json").exists()}
    require(len(ids)==72 and len(missed)==2 and all(ids[i] in spec["interrupted"] for i in missed),"Missing IDs")
    if args!=["stage"]:
        require(all("".join(args)[i]=="u" for i in missed),"Absent photos must be unknown")
        commit("dev",args)
        return
    folder=root/"blind"
    folder.mkdir(exist_ok=False)
    for j in range(0,72,24):
        canvas=np.full((1080,1400,3),242,np.uint8)
        for k,tid in enumerate(ids[j:j+24]):
            if j+k in missed:
                crop=np.full((180,350,3),165,np.uint8)
            else:
                receipt=read(root/"audit/attempts"/tid/"receipt.json")
                file=f"scoring/{tid}/settled-outcome.png"
                verify(root,{file:receipt["files_sha256"][file]})
                im=cv2.imread(str(root/file))
                require(im.shape==(960,1280,3),"Camera mismatch")
                crop=im[410:590,462:812].copy()
            cv2.rectangle(crop,(0,0),(48,24),(255,255,255),-1)
            cv2.putText(crop,str(j+k+1),(2,19),cv2.FONT_HERSHEY_SIMPLEX,.60,(10,10,10),2)
            crop[[0,-1],:]=0
            crop[:,[0,-1]]=0
            r,c=divmod(k,4)
            canvas[180*r:180*(r+1),350*c:350*(c+1)]=crop
        publish(folder/f"panel-{j//24+1}.png",cv2.imencode(".png",canvas)[1].tobytes())
    write(folder/"key.json",ids)
    write(root/"blind.json",hashes(folder.glob("*"),root))


if __name__=="__main__":
    main(sys.argv[1:])
