"""Blinded visual review of shuffled settled RGB. No outcomes or state access."""
import sys,random
import numpy as np
import cv2
from .common import OUT,HERE,read,write,verify,hashes,digest,publish,require,COMMANDS


def stage(name):
    root=OUT/name
    folder=root/"blind"
    require(not (root/"evaluated.json").exists(),"Already graded")
    ids=sorted(p.name for p in (root/"scoring").iterdir())
    require(len(ids)==(144 if name=="train" else 72),"Incomplete set")
    random.Random(478121 if name=="train" else 478122).shuffle(ids)
    folder.mkdir(exist_ok=False)
    for j in range(0,len(ids),24):
        canvas=np.full((6*180,4*350,3),242,np.uint8)
        for k,tid in enumerate(ids[j:j+24]):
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


def commit(name,lines):
    root=OUT/name
    verify(root,read(root/"blind.json"))
    ids=read(root/"blind/key.json")
    tokens="".join(lines).replace(" ","")
    require(len(tokens)==len(ids) and set(tokens)<=set("smu"),"Review coverage")
    labels={i:{"s":1,"m":0,"u":-1}[k] for i,k in zip(ids,tokens,strict=True)}
    require(not (root/"evaluated.json").exists(),"Outcomes opened")
    write(root/"review.json",dict(labels=labels,review="blinded assistant RGB review",tokens=tokens,
          panels=digest(root/"blind.json"),source=digest(HERE/"review.py")))
    print(name, {t:tokens.count(t) for t in "smu"})


if __name__=="__main__":
    if sys.argv[2]=="stage":
        stage(sys.argv[1])
    else:
        commit(sys.argv[1],sys.argv[2:])
