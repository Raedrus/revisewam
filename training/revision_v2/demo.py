"""Render an actual closed attempt and terminal checks from its recorded RGB and encoders."""
import argparse
from functools import lru_cache
import os
import subprocess
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from .contracts import OUT,REPORT,load,digest,publish,check,HERE
from .registry import scheduled
from .sensors import tip_pose
from .replay import audit,camera,unpack
from .rgb import read_native

INK="#f6f7f9"
MUTED="#b2c2d2"
TEAL="#65e4cd"
ORANGE="#ffb46c"
DARK="#08121d"
PANEL="#142638"


@lru_cache(32)
def font(size,weight):
    name="UbuntuMono-R" if weight=="mono" else "Ubuntu-"+weight
    return ImageFont.truetype("/usr/share/fonts/truetype/ubuntu/"+name+".ttf",size)


def text(d,xy,s,size=19,weight="R",color=INK):
    d.text(xy,s,font=font(size,weight),fill=color,anchor="lt")


def paste(canvas,img,rect):
    x,y,w,h=rect
    canvas.paste(Image.fromarray(cv2.resize(img,(w,h),interpolation=cv2.INTER_CUBIC)),(x,y))


def render(slot,origin,stem):
    cv2.setNumThreads(1)
    graded=REPORT/"audit_only"/origin
    summary=load(graded)
    check(summary["closed"]==digest(REPORT/origin),"Unsealed results")
    result=next(x for x in summary["rows"] if x["slot"]==slot)
    row=next(x for x in scheduled() if x["slot"]==slot)
    recorded=next(x for x in load(REPORT/origin)["rows"] if x["slot"]==slot)
    folder=OUT/"slots"/slot
    m,cmd,info=audit(row)
    check(digest(folder/"seal.json")==recorded["trial_seal"] and info["source"]=="actor"
          and not info["assistance"] and info["status"]=="withdrawn","Unaided complete trace required")
    b=info["boundaries"]
    native=(folder/"exposures.json").exists()
    frames=m["frames"]
    crops=unpack(folder/"images.npz")["crops"]
    if native:
        stream=read_native(folder,frames)
    else:
        stream=((int(t),None,None) for t in frames)
    destination=REPORT/(stem+".mp4")
    temp=OUT/(stem+f".{os.getpid()}.mp4")
    check(not destination.exists(),"Video already published")
    encoder=subprocess.Popen(["/usr/bin/ffmpeg","-v","error","-nostdin","-f","rawvideo",
            "-pix_fmt","rgb24","-s","1280x720","-r","30","-i","-","-an","-threads","2",
            "-c:v","libx264","-preset","veryfast","-crf","17","-pix_fmt","yuv420p","-movflags","+faststart",
            "-n",str(temp)],stdin=subprocess.PIPE)
    try:
        for i,(t,ws,wr) in enumerate(stream):
            t=int(t)
            final=t==b["settled"]
            stage=sum(t>=b[k] for k in ("lift","arrival","withdrawal"))
            c=Image.new("RGB",(1280,720),DARK)
            d=ImageDraw.Draw(c)
            text(d,(34,23),"ReviseWAM 2.0.1",29,"B")
            text(d,(304,28),"UNAIDED    /    LEARNED CONTROL    /    SIMULATION",17,"B",TEAL)
            text(d,(998,24),f"ID  {slot}",19,"mono",MUTED)
            text(d,(35,74),row["role"]+"    •    "+row["layout"]+"    •    "+
                 f"Goal ({row['goal'][0]:+g}, {row['goal'][1]:g}) mm    •    Actor {info['actor'][:12]}",19,"R",MUTED)
            text(d,(1019,72),f"{t/30:5.2f} s     {t:03d} ticks",20,"mono")
            d.line((32,108,1248,108),fill=PANEL,width=3)
            d.line((32,108,32+1216*t/b["settled"],108),fill=TEAL,width=3)
            current="SETTLED" if final else ("GRASP","CARRY","PLACE","SETTLE")[stage]
            color=TEAL if not final or result["unaided"] else ORANGE
            text(d,(36,135),current,30,"B",color)
            if final:
                text(d,(308,138),"PHYSICAL PASS" if result["unaided"] else "PHYSICAL FAIL",25,"B",color)
                text(d,(914,140),"Independent terminal audit",20,"R",MUTED)
                side=camera(folder/"settled-comparison.png")[359:669,385:891]
                top=camera(folder/"settled-workspace.png")[195:505,634:1140]
                paste(c,side,(34,190,590,362))
                paste(c,top,(656,190,590,362))
                checks=result["checks"]
                for j,(key,label) in enumerate((("footprint_fits","Footprint"),("bottom_flush","Flush"),
                    ("stationary","Stationary"),("keyed_end_correct","Orientation"),("gripper_clear","Gripper clear"))):
                    ok=checks[key]
                    text(d,(36+244*j,579),label,19,"M",MUTED)
                    text(d,(36+244*j,608),"Pass" if ok else "Fail",23,"B",TEAL if ok else ORANGE)
                q=m["q"][t]
                text(d,(36,665),f"Final jaw gap {sum(q[7:])*1000:.1f} mm    /    Required ≥45 mm    •    "+
                     f"Tip height {tip_pose(q)[0][2]*1000:.1f} mm    /    Required ≥90 mm    •    45 settling ticks",19)
            else:
                if native:
                    paste(c,ws,(32,178,624,468))
                    paste(c,wr,(678,178,368,276))
                    start=680
                    text(d,(36,667),"Workspace    /    Original RGB",18,"R",MUTED)
                    text(d,(679,475),"Wrist    /    Original RGB",18,"R",MUTED)
                    tx=1066
                else:
                    first=0 if stage==0 else 3
                    paste(c,crops[i,first],(34,184,440,440))
                    paste(c,crops[i,1],(498,184,440,440))
                    text(d,(36,650),("Pickup" if first==0 else "Nest")+"    /    Recorded crop",18,"R",MUTED)
                    text(d,(498,650),"Wrist    /    Recorded crop",18,"R",MUTED)
                    tx=967
                q=m["q"][t]
                u=m["targets"][min(t,len(m["targets"])-1)]
                for j,(key,val) in enumerate([("Tip height",tip_pose(q)[0][2]*1000),
                              ("Jaw gap",sum(q[7:])*1000),("Target gap",sum(u[7:])*1000)]):
                    text(d,(tx,208+87*j),key,18,"M",MUTED)
                    text(d,(tx,237+87*j),f"{val:.1f} mm",26,"mono",INK)
                if native:
                    text(d,(680,539),"Control at 30 Hz    /    Camera at 10 Hz + handoffs",18,"M")
                    text(d,(680,580),"The actor issues a new command at every control tick.",18,"R",MUTED)
                else:
                    text(d,(tx,525),"Recorded at 10 Hz",18,"M")
                    text(d,(tx,559),"128 × 128 model crops",18,"R",MUTED)
                if stage==3:
                    text(d,(353,138),"Holding last target for 45 ticks",18,"M",ORANGE)
            count=120 if final else int(frames[i+1])-t
            rgb=c.tobytes()
            for _ in range(count):
                encoder.stdin.write(rgb)
        encoder.stdin.close()
        check(encoder.wait(timeout=60)==0,"Video encoder")
    finally:
        if encoder.poll() is None:
            encoder.kill()
    publish(destination,temp.read_bytes())
    temp.unlink()
    publish(REPORT/(stem+".json"),dict(slot=slot,role=row["role"],model=info["actor"],
        seal=digest(folder/"seal.json"),requested=cmd["goal"],recorded=recorded["goal"],
        executed=digest(folder/"issued.bin"),sensor_model_trace=digest(folder/"policy.bin"),
        source="native" if native else "lossless 128-pixel crops",boundaries=b,
        frames=len(frames),terminal=result,physical_report=digest(graded),program=digest(HERE/"demo.py"),
        visual=recorded["visual"],sha256=digest(destination)))
    print(destination)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("slot")
    p.add_argument("report")
    p.add_argument("name")
    args=p.parse_args()
    render(args.slot,args.report,args.name)
