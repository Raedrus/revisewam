"""First reset as assigned. Playback uses every saved native camera exposure."""
from itertools import product
from unittest.mock import patch
import subprocess
import sys
import cv2
from PIL import Image,ImageDraw
from training.revision_v2.contracts import check,digest,load
from . import video
from .video import label,place,BG,TEXT,CYAN,MUTED,GOOD,FAIL,AMBER
from .journal import bind,verify_authority
from .opening import BASE,REPORT,LEDGER,PLAN,HERE,ARMS,AUTH,LOCK,once
from .opening_score import SENSOR,RESULT

FPS=20
SIZE=(1656,946)
TITLES=("Aligned at arrival","Common extra shift","Lift-dependent extra shift")
NAME="opening-film"
PLEDGE=REPORT/(NAME+"-authority.json")
FILE=REPORT/"opening-comparison.mp4"
REPLAY=REPORT/"opening-replay.json"


def register():
    check(not RESULT.exists() and not FILE.exists(),"Late selection")
    bind(NAME,[PLAN,LEDGER,AUTH,HERE/"video.py",HERE/"opening_video.py"],
         dict(draw=0,n=12,order=list(ARMS),scope="Show all three arms, both racks and both preparations."))


def metric(x):
    return "—" if x is None else f"{x:+.2f} mm"


def panel(im,c,x,t,idx,final):
    r=c.r
    k=min(t,c.length)
    while c.next is not None and c.next[0]<=k:
        c.current=c.next
        c.next=next(c.seq,None)
    tick,ws,wr=c.current
    label(im,x,147,TITLES[idx],25,CYAN if idx==2 else TEXT,True)
    if final and c.final is not None:
        place(im,c.final[285:753,304:928],x,197,516,387)
        tag="Settled  /  oblique view"
    else:
        place(im,ws,x,197,516,387)
        place(im,wr[176:880,288:992],x+332,400,184,184)
        stage=int(c.m["stage"][min(k,c.length-1)])
        tag=("GRASP","CARRY","PLACE","SETTLE")[stage] if k-tick<=3 else "Settlement  /  frame held"
        if k==c.length:
            tag="Stopped" if c.final is None else "End"
    label(im,x,604,tag,20,TEXT,True)
    label(im,x+410,604,f"{k/30:05.2f} s",20,MUTED)
    for j,(name,bound,value) in enumerate([
            ("X change from original",c.info["boundaries"].get("lift"),c.info.get("correction_mm")),
            ("Arrival error",c.info["boundaries"].get("arrival"),r["arrival_mm"]),
            ("Pre-opening error",c.info.get("request"),r["request_mm"])]):
        label(im,x,652+40*j,name,20,MUTED)
        label(im,x+341,652+40*j,metric(value if bound is not None and k>=bound else None),20,TEXT,True)
    if final:
        verdict="SEATED" if r["physical"] else ("STOPPED AT HANDOFF" if r["A"] is not True else
                "OPENING WITHHELD" if not r["D"] else "PLACEMENT FAILED")
        label(im,x,797,verdict,23,GOOD if r["physical"] else FAIL,True)
        note="Open and clear" if r["W"] else "No clear withdrawal"
        label(im,x,839,note,18,MUTED)
    else:
        label(im,x,795,f"Finger gap    {1000*c.m['q'][k,7:].sum():.1f} mm",19,TEXT)
        track=ImageDraw.Draw(im)
        track.rectangle((x,842,x+515,848),fill=(52,78,98))
        track.rectangle((x,842,x+int(515*k/max(1,c.length)),848),fill=CYAN)


def render():
    verify_authority(NAME,digest(PLEDGE))
    cv2.setNumThreads(1)
    check(load(RESULT)["sensor"]==digest(SENSOR) and load(REPLAY)["authority"]==digest(LOCK),"Run not audited")
    first={(r["mode"],r["layout"],r["variant"]):r for r in load(RESULT)["rows"] if r["draw"]==0}
    check(len(first)==12 and {(r["slot"],r["seal"]) for r in first.values()}==
          {(r["slot"],r["seal"]) for r in load(REPLAY)["rows"]},"Changed selection")
    tmp=BASE/"opening-preview.mp4"
    check(not FILE.exists() and not tmp.exists(),"Already rendered")
    e=subprocess.Popen(["ffmpeg","-n","-v","error","-f","rawvideo","-pix_fmt","rgb24","-s","1656x946",
        "-r",str(FPS),"-i","pipe:0","-an","-c:v","libx264","-threads","2","-preset","veryfast",
        "-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)],stdin=subprocess.PIPE)
    chapters=[]
    count=0
    try:
        for j,(mode,layout) in enumerate(product(("flat2","free"),("IO","OI")),1):
            rows=[first[mode,layout,v] for v in ARMS]
            with patch.object(video,"OUT",BASE):
                clips=[video.Clip(r,r["audit"]) for r in rows]
            end=max(z.length for z in clips)
            chapter=dict(slots=[r["slot"] for r in rows],mode=mode,layout=layout,begin=count/FPS)
            for t in [*range(0,end,3),end]:
                final=t==end
                im=Image.new("RGB",SIZE,BG)
                label(im,30,23,"ReviseWAM  2.1",26,CYAN,True)
                label(im,318,23,"Can CARRY anticipate the drift during PLACE?",25,TEXT,True)
                label(im,1321,27,"FIRST RESET    /    %02d OF 04"%j,17,MUTED,True)
                name="Level support" if mode=="flat2" else "Free pickup"
                label(im,30,78,name+f"    •    Rack {layout}    •    Same learned GRASP and PLACE    •    Same centered intent and fixed order",22,TEXT)
                label(im,1450,80,"2× playback",20,MUTED)
                ImageDraw.Draw(im).line((30,120,SIZE[0]-30,120),fill=(53,73,94),width=2)
                for idx,c in enumerate(clips):
                    panel(im,c,30+540*idx,t,idx,final)
                text=("Independent physical scores appear after the sensor decisions are locked. Every stop stays in the denominator."
                      if final else "Recorded cameras at 30 control ticks per second. Errors are optical estimates. A dash means no measurement yet or an unavailable reading.")
                label(im,30,899,text,18,MUTED)
                if final:
                    chapter["final"]=count/FPS
                    im.save(REPORT/("opening-"+mode+"-"+layout+".png"))
                frame=im.tobytes()
                for _ in range(5*FPS if final else 1):
                    e.stdin.write(frame)
                    count+=1
            chapters.append(chapter)
        e.stdin.close()
        check(e.wait(timeout=120)==0,"Encoding error")
    finally:
        if e.poll() is None:
            e.kill()
            e.wait()
    n=int(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-show_entries","stream=nb_frames",
        "-of","default=nokey=1:noprint_wrappers=1",str(tmp)]))
    check(n==count,"Lost frames")
    tmp.rename(FILE)
    once(REPORT/"opening-video.json",dict(authority=digest(PLEDGE),replay=digest(REPLAY),audit=digest(RESULT),
         film=digest(FILE),fps=FPS,frames=count,chapters=chapters))


if __name__=="__main__":
    {"register":register,"render":render}[sys.argv[1]]()
