"""All four preallocated first-group executions of the entry comparison."""
from unittest.mock import patch
import subprocess
import sys
import cv2
from PIL import Image,ImageDraw
from training.revision_v2.contracts import check,digest,load
from . import video
from .video import label,place,BG,TEXT,CYAN,MUTED,GOOD,FAIL,AMBER
from .journal import bind,verify_authority
from .gate_live import BASE,REPORT,LEDGER,HERE,ARMS,AUTH,once
from .gate_score import RESULT,SENSOR

FPS=20
KEY="gate-film"
PLEDGE=REPORT/(KEY+"-authority.json")
FILE=REPORT/"gate-comparison.mp4"
PROOF=REPORT/"gate-replay.json"
NAMES=("Original wrist estimate","Learned two-view estimate")


def register():
    check(not (BASE/"slots").exists() and not RESULT.exists(),"Late registration")
    bind(KEY,[LEDGER,AUTH,HERE/"video.py",HERE/"gate_video.py"],
         dict(draw=0,n=4,order=list(ARMS),scope="One parent, both IO and OI, including stops."))


def panel(c,im,x,t,end,idx,freeze):
    k=min(t,c.length)
    while c.next is not None and c.next[0]<=k:
        c.current=c.next
        c.next=next(c.seq,None)
    tick,ws,wr=c.current
    r=c.r
    a=r["decision"]
    shown=bool(a and k>=a["tick"])
    label(im,x,126,NAMES[idx],24,CYAN if idx==1 else TEXT,True)
    if end and c.final is not None:
        place(im,c.final[282:762,310:950],x,170,680,510)
        stage="SETTLED   /   oblique view"
    else:
        place(im,ws,x,170,680,510)
        place(im,wr[176:880,288:992],x+470,470,210,210)
        stage=("GRASP","CARRY","PLACE","SETTLE")[c.m["stage"][min(k,c.length-1)]]
        if k==c.length:
            stage="STOPPED" if c.final is None else "END"
        elif freeze:
            stage="HANDOFF COMPARISON   /   paused"
        elif k-tick>3:
            stage="SETTLE   /   last recorded image"
    ImageDraw.Draw(im).rectangle((x,170,x+679,206),fill=(23,38,59))
    label(im,x+10,179,stage,18,TEXT,True)
    label(im,x+583,179,f"{k/30:05.2f} s",17,TEXT)
    def show(v):
        return "ALLOW" if v is True else "BLOCK" if v is False else "UNKNOWN"
    for j,arm in enumerate(ARMS):
        px=x+340*j
        label(im,px,711,("Original" if j==0 else "Two-view")+("   /   binding" if idx==j else "   /   shadow"),
              18,CYAN if idx==j else MUTED)
        value=show(a[arm]) if shown else "—"
        label(im,px,749,value,23,TEXT if idx!=j else GOOD if value=="ALLOW" else AMBER,True)
    if end:
        reason=("SEATED" if r["physical"] else "STOPPED BEFORE PLACE" if not r["A"] else
                "OPENING WITHHELD" if not r["O"] else "PLACEMENT FAILED")
        label(im,x,812,reason,24,GOOD if r["physical"] else FAIL,True)
    else:
        label(im,x,809,f"Measured jaw gap     {1000*c.m['q'][k,7:].sum():.1f} mm",19,MUTED)


def render():
    cv2.setNumThreads(1)
    verify_authority(KEY,digest(PLEDGE))
    check(load(RESULT)["sensor"]==digest(SENSOR) and load(PROOF)["authority"]==digest(AUTH),"Unsealed results")
    first={(r["layout"],r["gate"]):r for r in load(RESULT)["rows"] if r["draw"]==0}
    check(len(first)==4 and {(r["slot"],r["seal"]) for r in first.values()}==
          {(r["slot"],r["seal"]) for r in load(PROOF)["rows"]},"Incomplete comparison")
    tmp=BASE/"preview.mp4"
    check(not FILE.exists() and not tmp.exists(),"No replacement")
    e=subprocess.Popen(["ffmpeg","-n","-v","error","-f","rawvideo","-pix_fmt","rgb24","-s","1440x934",
        "-r",str(FPS),"-i","pipe:0","-an","-c:v","libx264","-threads","2","-preset","veryfast",
        "-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)],stdin=subprocess.PIPE)
    chapters=[]
    count=0
    try:
        for j,l in enumerate(("IO","OI"),1):
            r=[first[l,k] for k in ARMS]
            with patch.object(video,"OUT",BASE):
                clips=[video.Clip(row,row["audit"]) for row in r]
            end=max(c.length for c in clips)
            ticks=[*range(0,end,3),end]
            pause=next((t for t in ticks if t>=max((x["decision"]["tick"] if x["decision"] else 0 for x in r))),0)
            chapter=dict(slots=[row["slot"] for row in r],layout=l,begin=count/FPS)
            for t in ticks:
                final=t==end
                freeze=t==pause and 0<t<end
                im=Image.new("RGB",(1440,934),BG)
                label(im,27,23,"ReviseWAM  2.1",25,CYAN,True)
                label(im,311,23,"When should the handoff allow PLACE?",25,TEXT,True)
                label(im,1170,25,f"FIRST RESET    /    {j} OF 2",17,MUTED,True)
                label(im,27,72,"Rack "+l+"    •    Same supported pickup and motor policies    •    Only the assigned sensor can allow PLACE",21,TEXT)
                label(im,1270,72,"2× playback",18,MUTED)
                for idx,c in enumerate(clips):
                    panel(c,im,26+708*idx,t,final,idx,freeze)
                note=("Post-run physical verdicts. A stop counts as a failed task. No retry." if final else
                      "Two separate executions from matched starts. Both sensors see the same arrival within each attempt.")
                label(im,27,882,note,18,MUTED)
                if final:
                    chapter["final"]=count/FPS
                    im.save(REPORT/("gate-"+l+".png"))
                frame=im.tobytes()
                for _ in range(5*FPS if final else 2*FPS if freeze else 1):
                    e.stdin.write(frame)
                    count+=1
            chapters.append(chapter)
        e.stdin.close()
        check(e.wait(timeout=120)==0,"Encoding failed")
    finally:
        if e.poll() is None:
            e.kill()
            e.wait()
    n=int(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-show_entries","stream=nb_frames",
        "-of","default=nokey=1:noprint_wrappers=1",str(tmp)]))
    check(n==count,"Lost frames")
    tmp.rename(FILE)
    once(REPORT/"gate-video.json",dict(authority=digest(PLEDGE),audit=digest(RESULT),replay=digest(PROOF),
         film=digest(FILE),fps=FPS,frames=count,chapters=chapters))


if __name__=="__main__":
    {"register":register,"render":render}[sys.argv[1]]()
