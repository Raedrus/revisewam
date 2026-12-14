"""Side-by-side playback of every primary contrast in the first recorded draw.

The original commands run at 30 Hz. Display an actual exposure every three
control ticks at 20 fps. Never interpolate RGB. Hold the last image during
the camera gap at settlement and show the recorded final inspection separately.
"""
from functools import lru_cache
from pathlib import Path
import subprocess
import cv2
import numpy as np
from PIL import Image,ImageFont,ImageDraw
from training.revision_v2.contracts import digest,load,check,verify
from training.revision_v2.replay import camera,unpack
from training.revision_v2.rgb import read_native
from .contracts import HERE,REPORT,OUT,once

CANVAS=(1440,864)
FPS=20
BG=(12,22,38)
TEXT=(241,247,255)
MUTED=(176,195,217)
CYAN=(91,218,213)
AMBER=(255,199,104)
FAIL=(255,149,128)
GOOD=(116,229,159)
FONTS=Path("/usr/share/fonts/truetype/dejavu")
NAMES=dict(P0="Original PLACE",P1="Bounded continuous jaw",P2="Discrete jaw",
           P3="Discrete jaw + withdrawal training",P4="Withdrawal training + opening memory")


@lru_cache(None)
def font(size,bold):
    return ImageFont.truetype(str(FONTS/("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")),size)


def label(im,x,y,value,size=20,fill=TEXT,bold=False):
    ImageDraw.Draw(im).text((x,y),str(value),font=font(size,bold),fill=fill,anchor="lt")


def place(im,rgb,x,y,w,h):
    tile=cv2.resize(rgb,(w,h),interpolation=cv2.INTER_AREA)
    im.paste(Image.fromarray(tile),(x,y))


class Clip:
    def __init__(self,r,external):
        self.r=r
        self.audit=external
        f=OUT/"slots"/r["slot"]
        check(digest(f/"seal.json")==r["seal"],"Video identity")
        verify(f,load(f/"seal.json"))
        self.m=unpack(f/"motion.npz")
        self.info=load(f/"outcome.json")
        self.seq=read_native(f,self.m["frames"])
        self.current=next(self.seq)
        self.next=next(self.seq,None)
        self.final=camera(f/"settled-comparison.png") if r["status"]=="withdrawn" else None

    @property
    def length(self):
        return len(self.m["targets"])

    def render(self,im,x,t,inspect=False):
        r=self.r
        k=min(t,self.length)
        while self.next is not None and self.next[0]<=k:
            self.current=self.next
            self.next=next(self.seq,None)
        time,ws,wr=self.current
        status=r["status"]
        i=min(max(0,k),self.length-1)
        stage=("GRASP","CARRY","PLACE","SETTLE")[int(self.m["stage"][i])]
        if inspect or t>=self.length:
            stage="FINAL" if self.final is not None else "STOPPED"
        elif k-time>=3:
            stage="SETTLE   ·   last exposure held"
        label(im,x,111,r["arm"]+"   "+NAMES[r["arm"]],23,CYAN if x>600 else MUTED,True)
        if inspect and self.final is not None:
            place(im,self.final[282:762,310:950],x,156,680,510)
        else:
            place(im,ws,x,156,680,510)
            place(im,wr[245:905,310:970],x+474,460,206,206)
            ImageDraw.Draw(im).rectangle((x+474,460,x+552,485),fill=BG)
            label(im,x+480,465,"WRIST",16,CYAN,True)
        ImageDraw.Draw(im).rectangle((x,156,x+679,191),fill=(23,38,59))
        label(im,x+10,164,"SETTLED   /   independent view" if inspect and self.final is not None else stage,18,TEXT,True)
        label(im,x+536,164,f"{k/30:05.2f} s",18,MUTED,True)
        gap=float(self.m["q"][k,7:].sum()*1000)
        tick=r["reasons"]["O"]["tick"]
        opened=r["O"] is True and tick is not None and k>=tick
        target=1000*float(self.m["targets"][k-1,7:].sum()) if k else None
        value=f"{target:.1f}" if target is not None else "–"
        label(im,x,683,f"Gap   {value} → {gap:4.1f} mm",19,TEXT,True)
        state="No confirmed opening"
        color=MUTED
        if opened:
            state,color=("Open now   ≥ 45 mm",GOOD) if gap>=45 else ("Opened, now below 45 mm",FAIL)
        label(im,x+306,683,state,19,color)
        if inspect:
            won=self.audit["success"]
            reason="SEATED   /   gripper clear" if won else "NO CREDIT   /   "+self.audit["status"].replace("_"," ")
            label(im,x,724,reason,19,GOOD if won else FAIL,True)
            sense="complete" if r["Y"] is True else "failed" if r["Y"] is False else "unknown"
            label(im,x,760,"Sensor chain   "+sense+"     ·     "+status.replace("_"," "),17,MUTED)
        else:
            label(im,x,724,f"Camera tick   {time}     /     Control tick   {k}",18,MUTED)
            ImageDraw.Draw(im).rectangle((x,765,x+679,770),fill=(46,62,82))
            ImageDraw.Draw(im).rectangle((x,765,x+int(679*k/max(1,self.length)),770),fill=CYAN)


def run():
    cv2.setNumThreads(1)
    screen=REPORT/"place-screen.json"
    audit=REPORT/"place-external.json"
    d=load(screen)
    check(load(audit)["sensor_decision"]==digest(screen),"Missing independent closure")
    other=d["decision"]["candidate"] or "P3"
    rows=[r for r in d["rows"] if r["draw"]==0 and r["arm"] in ("P0",other)]
    grades={r["slot"]:r for r in load(audit)["rows"]}
    check(len(rows)==12 and len({r["match"] for r in rows})==6,"Incomplete presentation")
    dest=REPORT/"place-comparison.mp4"
    scratch=OUT/"rendering-place.mp4"
    check(not dest.exists() and not scratch.exists(),"Do not replace")
    proc=subprocess.Popen(["ffmpeg","-v","error","-n","-f","rawvideo","-pix_fmt","rgb24","-s","1440x864",
        "-r",str(FPS),"-i","pipe:0","-an","-c:v","libx264","-threads","2","-preset","veryfast",
        "-crf","20","-pix_fmt","yuv420p","-movflags","+faststart",str(scratch)],stdin=subprocess.PIPE)
    chapters=[]
    total=0
    try:
        for j,left in enumerate(sorted((r for r in rows if r["arm"]=="P0"),key=lambda r:(r["layout"],r["goal"][0]))):
            right=next(r for r in rows if r["arm"]==other and r["match"]==left["match"])
            matched=left["matched"] and right["matched"]
            clips=[Clip(r,grades[r["slot"]]) for r in (left,right)]
            last=max(z.length for z in clips)
            chapters.append(dict(start_seconds=total/FPS,layout=left["layout"],intent=left["goal"],matched=matched,
                                 slots=[z.r["slot"] for z in clips],success=[z.audit["success"] for z in clips]))
            base=Image.new("RGB",CANVAS,BG)
            label(base,32,27,"ReviseWAM 2.1",31,TEXT,True)
            label(base,335,33,"PLACE    /    Development screen",23,CYAN)
            label(base,1190,32,f"Draw 1     {j+1} / 6",22,TEXT,True)
            label(base,32,74,f"Rack {left['layout']}     •     Assigned grasp {left['goal'][0]:+d} mm     •     Height 13 mm",19,MUTED)
            label(base,936,74,"Matched reset" if matched else "Unmatched reset",19,MUTED if matched else AMBER)
            label(base,32,814,"Isaac Sim    /    2× playback    /    Learned motors    /    Fixed order    /    Gap = target → measured    /    Grade after settlement",19,MUTED)
            for t in [*range(0,last+1,3),None]:
                im=base.copy()
                for z,x in zip(clips,(32,728)):
                    z.render(im,x,last if t is None else t,t is None)
                repeat=FPS*3 if t is None else 1
                raw=im.tobytes()
                for _ in range(repeat):
                    proc.stdin.write(raw)
                total+=repeat
            print(j+1,total,flush=True)
        proc.stdin.close()
        check(proc.wait(timeout=180)==0,"Encoding error")
    finally:
        if proc.poll() is None:
            proc.kill()
    frames=int(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-show_entries",
           "stream=nb_frames","-of","default=nokey=1:noprint_wrappers=1",str(scratch)]))
    check(frames==total,"Wrong movie length")
    scratch.rename(dest)
    once(REPORT/"video.json",dict(panel=digest(screen),external=digest(audit),source=digest(HERE/"video.py"),
      sha256=digest(dest),frames=total,fps=FPS,seconds=total/FPS,chapters=chapters,candidate=d["decision"]["candidate"],
      rule="All six draw-zero pairs, P0 versus selected learned actor or prespecified P3 if none qualifies. Fixed order, no learned skill routing. Display recorded RGB only."))


if __name__=="__main__":
    run()
