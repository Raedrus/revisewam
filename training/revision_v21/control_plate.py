"""Camera data figure for closed controls. Only original native pixels in the panels."""
import numpy as np
import cv2
from PIL import Image,ImageDraw,ImageFont
from training.revision_v2.contracts import digest,check,load
from .contracts import HERE,OUT,REPORT,once
from .review_labels import inputs,STORE
from .reference import crops


def main():
    records=load(REPORT/"controls-diagnosis.json")
    info=load(REPORT/"controls.json")["rows"]
    choices=load(REPORT/"review-intervention.json")["rows"]
    original=load(REPORT/"control-review.json")["rows"]
    labels={i["slot"]:i for i in load(REPORT/"controls-external.json")["rows"]}
    error=records["by_arm"]["time_replay"]["unearned"][0]
    miss=error["slot"]
    m=next(i for i in info if i["slot"]==miss)
    who=next(i for i in info if i["arm"]=="selected" and i["layout"]==m["layout"] and
             i["draw"]==m["draw"] and i["goal"]==[0,13] and labels[i["slot"]]["success"])
    trial=who["slot"]
    staged=next(x["donor"] for x in choices if x["id"]==trial)
    def read(i):
        if i==staged:
            return inputs(next(t for t in load(STORE/"judge_fit/consensus.json")["rows"] if t["id"]==i))
        return inputs(next(t for t in original if t["id"]==i),OUT/"slots"/i)
    def text(x,y,s,sz=23,bold=False,color="#102339"):
        font="/usr/share/fonts/truetype/dejavu/DejaVuSans"+("-Bold" if bold else "")+".ttf"
        f=ImageFont.truetype(font,sz)
        check(x+f.getlength(s)<width-10,"Text clipping")
        d.text((x,y),s,font=f,fill=color)
    width=1410
    canvas=Image.new("RGB",(width,1260),"#f7f8fa")
    d=ImageDraw.Draw(canvas)
    text(36,24,"Why the visual reviewer failed",38,True)
    text(36,82,"Same IO rack and camera mounts. Each pair shows the original settled RGB at native crop resolution.",22)
    for x,t in ((36,"Oblique camera"),(580,"Workspace camera"),(1026,"Recorded evidence")):
        text(x,134,t,22,True,"#415878")
    for j,i in enumerate((staged,trial,miss)):
        sample=read(i)
        y=177+j*354
        near,top=crops(sample.settled_near,sample.settled_top)
        canvas.paste(Image.fromarray(near),(36,y))
        canvas.paste(Image.fromarray(top),(580,y))
        title=("Staged reference","Learned PLACE","Timed playback")[j]
        detail=[["No motor attempt","Arm at rest","Optical reference","Seat"],
                ["P1, centered pickup","Gripper above rack","Physical result","Seated"],
                ["Playback, −12 mm","Gripper above rack","Physical result","Partial seat"]][j]
        text(1026,y+17,title,27,True)
        for k,string in enumerate(detail):
            text(1026,y+(74,108,178,212)[k],string,24 if k==3 else 22,k==3,
                 ("#087768" if j<2 else "#ab3519") if k==3 else "#304258")
        if i==miss:
            text(1026,y+269,"High corner  %.2f mm"%error["max_bottom_clearance_mm"],21,True,"#ab3519")
        if i==trial:
            text(1026,y+269,"New judge  "+dict(m="miss",u="unknown",s="seat")[
                next(x["call"] for x in original if x["id"]==trial)],21,True,"#ab3519")
    path=REPORT/"feedback-evidence.png"
    once(path,cv2.imencode(".png",np.asarray(canvas)[:,:,::-1])[1].tobytes())
    once(REPORT/"feedback-evidence.json",dict(program=digest(HERE/"control_plate.py"),image=digest(path),
            cases=[staged,trial,miss],audit=digest(REPORT/"controls-diagnosis.json")))


if __name__=="__main__":
    main()
