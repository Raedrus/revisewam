"""Render every treatment on the first fresh parent, always including unsuccessful starts."""
from itertools import product
import subprocess
import sys
import cv2
from PIL import Image,ImageDraw
from training.revision_v2.contracts import check,digest,load
from .contracts import OUT,REPORT,HERE,once
from .video import Clip,label,place,BG,TEXT,CYAN,MUTED,GOOD,FAIL,AMBER
from .journal import bind,verify_authority

FPS=20
SIZE=(1656,946)
ARMS={"parent":"Original CARRY","constant":"Mean adjustment","conditioned":"Lift-image adjustment"}
LEDGER=REPORT/"carry-assignments.json"
EXTERNAL=REPORT/"carry-external.json"
OPTICS=REPORT/"carry-sensor.json"
PROOF=REPORT/"carry-reproduction.json"
NAME="carry-film"
AUTH=REPORT/(NAME+"-authority.json")
OUTFILE=REPORT/"carry-comparison.mp4"


def register():
    check(not EXTERNAL.exists() and not OUTFILE.exists(),"Late film selection")
    bind(NAME,[LEDGER,HERE/"video.py",HERE/"carry_video.py",REPORT/"carry_practice-authority.json"],
         dict(parent=0,n=12,arms=list(ARMS),scope="Both racks, both conditions. All three variants, no filtering."))


def canvas(layout,mode,k):
    im=Image.new("RGB",SIZE,BG)
    label(im,30,23,"ReviseWAM  2.1",26,CYAN,True)
    label(im,325,23,"Can the lift image improve CARRY?",26,TEXT,True)
    label(im,1335,25,"FIRST RESET    /    %02d OF 04"%k,17,MUTED,True)
    condition="Level support" if mode=="flat2" else "Free pickup"
    label(im,30,79,condition+"    •    Rack "+layout+"    •    Centered grasp    •    Same learned GRASP and PLACE    •    Fixed skill order",22,TEXT)
    label(im,1454,80,"2× playback",20,MUTED)
    ImageDraw.Draw(im).line((30,124,SIZE[0]-30,124),fill=(53,73,94),width=2)
    return im


def draw(im,clip,x,t,done):
    r=clip.r
    k=min(clip.length,t)
    while clip.next is not None and clip.next[0]<=k:
        clip.current=clip.next
        clip.next=next(clip.seq,None)
    tick,ws,wr=clip.current
    label(im,x,151,ARMS[r["variant"]],24,CYAN if r["variant"]=="conditioned" else TEXT,True)
    if done and clip.final is not None:
        place(im,clip.final[285:753,304:928],x,200,516,387)
        tag="Settled  /  oblique view"
    else:
        place(im,ws,x,200,516,387)
        place(im,wr[251:911,310:970],x+332,403,184,184)
        tag=("GRASP","CARRY","PLACE","SETTLE")[clip.m["stage"][min(k,clip.length-1)]]
        if k==clip.length:
            tag="Stopped" if clip.final is None else "End"
        elif k-tick>3:
            tag="Settlement  /  frame held"
    label(im,x,608,tag,20,TEXT,True)
    label(im,x+411,609,f"{k/30:05.2f} s",20,MUTED)
    arrival=clip.info["boundaries"].get("arrival",10**6)
    lift=clip.info["boundaries"].get("lift",10**6)
    val=lambda z:"—" if z is None else f"{z:+.2f} mm"
    correction=clip.info.get("correction_mm") if k>=lift else None
    observed=r.get("error_mm") if k>=arrival else None
    label(im,x,669,"Learned change to X",19,MUTED)
    label(im,x+341,669,val(correction),20,TEXT,True)
    label(im,x,714,"Optical error at arrival",19,MUTED)
    label(im,x+341,714,val(observed),20,TEXT,True)
    if done:
        if r["physical"]:
            verdict="SEATED"
        elif r["status"]!="withdrawn":
            verdict="STOPPED BEFORE RELEASE"
        elif not r["O"]:
            verdict="OPENING WITHHELD"
        else:
            verdict="PLACEMENT FAILED"
        label(im,x,781,verdict,23,GOOD if r["physical"] else FAIL,True)
        votes={"u":"unknown","s":"seat","m":"miss",None:"unavailable"}
        label(im,x,826,"Frozen A1 call    "+votes[r["calls"].get("inspector")],18,MUTED)
    else:
        gap=float(clip.m["q"][k,7:].sum()*1000)
        label(im,x,776,f"Jaw gap     {gap:.1f} mm",19,TEXT)
        track=ImageDraw.Draw(im)
        track.rectangle((x,827,x+515,833),fill=(52,78,98))
        track.rectangle((x,827,x+int(515*k/clip.length),833),fill=CYAN)


def main():
    cv2.setNumThreads(1)
    verify_authority(NAME,digest(AUTH))
    check(load(EXTERNAL)["sensor"]==digest(OPTICS) and load(OPTICS)["fit"]==load(PROOF)["fit"],"No verified fit")
    cases=load(EXTERNAL)["rows"]
    cases={(r["mode"],r["layout"],r["variant"]):r for r in cases if r["draw"]==0}
    check(len(cases)==12 and len({r["group"] for r in cases.values()})==1,"First parent incomplete")
    interim=OUT/"render-carry.mp4"
    check(not OUTFILE.exists() and not interim.exists(),"No replacement")
    encoder=subprocess.Popen(["ffmpeg","-n","-v","error","-f","rawvideo","-pix_fmt","rgb24","-s","1656x946",
        "-r",str(FPS),"-i","pipe:0","-an","-c:v","libx264","-threads","2","-preset","veryfast",
        "-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(interim)],stdin=subprocess.PIPE)
    chapters=[]
    count=0
    try:
        for j,(mode,layout) in enumerate(product(("flat2","free"),("IO","OI")),1):
            rows=[cases[mode,layout,v] for v in ARMS]
            clips=[Clip(r,r["audit"]) for r in rows]
            end=max(z.length for z in clips)
            chapter=dict(slots=[r["slot"] for r in rows],mode=mode,layout=layout,begin=count/FPS)
            for t in [*range(0,end,3),end]:
                im=canvas(layout,mode,j)
                final=t==end
                for pos,c in enumerate(clips):
                    draw(im,c,30+540*pos,t,final)
                text=("Independent physics verdict shown after the image decisions were locked. A stopped attempt counts as a failure."
                      if final else "Recorded simulator cameras at 30 control ticks per second. Wrist inset. Optical error is estimated from RGB and encoders.")
                label(im,30,899,text,19,MUTED)
                if final:
                    chapter["final"]=count/FPS
                    im.save(REPORT/("carry-"+mode+"-"+layout+".png"))
                frame=im.tobytes()
                for _ in range(5*FPS if final else 1):
                    encoder.stdin.write(frame)
                    count+=1
            chapters.append(chapter)
        encoder.stdin.close()
        check(encoder.wait(timeout=120)==0,"Encode failed")
    finally:
        if encoder.poll() is None:
            encoder.kill()
            encoder.wait()
    n=int(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-show_entries","stream=nb_frames",
        "-of","default=nokey=1:noprint_wrappers=1",str(interim)]))
    check(n==count,"Video lost frames")
    interim.rename(OUTFILE)
    once(REPORT/"carry-video.json",dict(authority=digest(AUTH),audit=digest(EXTERNAL),film=digest(OUTFILE),
                            fps=FPS,frames=count,chapters=chapters))


if __name__=="__main__":
    {"register":register,"render":main}[sys.argv[1]]()
