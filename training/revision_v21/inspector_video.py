"""Every attempt in the first matched group on each layout. Only captured pixels."""
from pathlib import Path
import subprocess
import cv2
import numpy as np
from PIL import Image,ImageDraw
from training.revision_v2.contracts import check,digest,load,verify
from training.revision_v2.rgb import read_native
from training.revision_v2.replay import camera,unpack
from .contracts import HERE,OUT,REPORT,once
from .video import label,place,BG,TEXT,CYAN,GOOD,FAIL,MUTED,AMBER

SIZE=(1536,944)
FPS=20
NOTES={"u":"Unknown","s":"Seat","m":"Miss"}
PANELS=("IO","OI")
EXEC="inspector_execution"
STAGE="inspector_challenge"


def deck(kind):
    plan=load(REPORT/"inspector-matched-assignments.json")
    score=REPORT/(kind+"-external.json")
    sensor=REPORT/(kind+"-sensor.json")
    lock=REPORT/(kind+"-predictions.json")
    check(load(score)["sensor"]==digest(sensor) and load(sensor)["predictions"]==digest(lock),"Unsealed reports")
    table={x["slot"]:x for x in load(score)["rows"]}
    rows=[dict(t,**{k:r[k] for k in ("draw","shim_mm")}) for r in plan["rows"] if r["role"]==kind
          and r["draw"]==0 for t in (table[r["slot"]],)]
    for layout in PANELS:
        a=sorted([r for r in rows if r["layout"]==layout],key=lambda r:r["shim_mm"])
        check(len(a)==4 and len({r["group"] for r in a})==1,"First pose missing")
        for i in range(2):
            yield layout,[a[i],a[i+2]]


def canvas(layout,kind,tag):
    im=Image.new("RGB",SIZE,BG)
    label(im,32,23,"ReviseWAM   /   2.1",24,CYAN,True)
    label(im,330,23,"RGB inspection",24,TEXT,True)
    label(im,1082,26,"RACK "+layout+"    •    FIRST GROUP    /    "+tag,17,MUTED,True)
    line=("Same learned policies    /    centered grasp    /    fixed skill order    /    recorded at 30 Hz, replayed at 2×"
          if kind==EXEC else "Staged study    /    same commanded gripper pose    /    camera test only    /    no placement credit")
    label(im,32,67,line,21,MUTED)
    return im


def title(im,x,r):
    label(im,x,111,"Support setting  "+format(r["shim_mm"],".2f")+" mm",23,TEXT,True)


def inspect(im,r,x,stage):
    title(im,x,r)
    f=(OUT/"inspector/matched/pairs" if stage else OUT/"slots")/r["slot"]
    check(digest(f/"seal.json")==r["seal"],"Detached frames")
    if not r["graded"]:
        label(im,x,352,"No settled camera packet",25,AMBER,True)
        label(im,x,430,r["status"].replace("_"," "),21,MUTED)
        label(im,x,714,"Task failed",25,FAIL,True)
        return
    near=camera(f/"settled-comparison.png")[320:710,340:920]
    top=camera(f/"settled-workspace.png")[156:556,715:985]
    place(im,near,x,151,464,312)
    place(im,top,x+478,151,210,312)
    label(im,x,480,"Oblique camera",17,MUTED)
    label(im,x+478,480,"Overhead camera",17,MUTED)
    label(im,x,532,"FROZEN RGB DECISIONS",16,CYAN,True)
    for i,(k,name) in enumerate((("original","Original reviewer"),("binary","Matched binary control"),
                                ("dense","Clearance-supervised reviewer"))):
        c=r["calls"][k]
        label(im,x,568+35*i,name,20,TEXT)
        label(im,x+532,568+35*i,NOTES[c],20,AMBER if c=="u" else TEXT,True)
    ImageDraw.Draw(im).line((x,686,x+688,686),fill=(60,79,97),width=2)
    label(im,x,708,"AFTER PREDICTION LOCK",16,CYAN,True)
    outcome="Flush seat" if r["seat"] else "Slight perch" if r["slight"] else "Object outside acceptance"
    label(im,x,745,outcome,24,GOOD if r["seat"] else FAIL,True)
    label(im,x,788,"Highest bottom corner   "+format(r["mm"][1],".2f")+" mm     /     limit  1.50 mm",19,MUTED)
    if stage:
        label(im,x,832,"Staged object   •   no motor attempt",20,AMBER)
    else:
        label(im,x,832,"Opening + clearance   "+("yes" if r["eligible"] else "no"),20,TEXT)
        label(im,x+403,832,"TASK "+("PASS" if r["physical"] else "FAIL"),20,GOOD if r["physical"] else FAIL,True)
    label(im,x,895,"Camera call and physical score are independent reads of this attempt.",16,MUTED)


class Movie:
    def __init__(self,r):
        self.r=r
        d=OUT/"slots"/r["slot"]
        check(digest(d/"seal.json")==r["seal"],"Wrong recording")
        verify(d,load(d/"seal.json"))
        self.m=unpack(d/"motion.npz")
        self.n=len(self.m["stage"])
        self.seq=read_native(d,self.m["frames"])
        self.now=next(self.seq)
        self.future=next(self.seq,None)

    def draw(self,im,x,t):
        k=min(self.n,t)
        while self.future is not None and self.future[0]<=k:
            self.now=self.future
            self.future=next(self.seq,None)
        tick,ws,wr=self.now
        title(im,x,self.r)
        place(im,ws,x,151,704,528)
        place(im,wr[240:912,302:974],x+488,463,216,216)
        stage=("GRASP","CARRY","PLACE","SETTLE")[self.m["stage"][min(k,self.n-1)]]
        if k==self.n:
            stage="END"
        elif k-tick>3:
            stage="SETTLE   /   exposure held"
        label(im,x,709,stage,24,CYAN,True)
        label(im,x+512,709,format(k/30,".2f")+" s",22,TEXT)
        label(im,x,766,f"Finger gap   {1000*self.m['q'][k,7:].sum():.1f} mm",21,TEXT)
        label(im,x+342,770,"Recorded camera tick   "+str(tick),17,MUTED)
        g=ImageDraw.Draw(im)
        g.rectangle((x,819,x+704,824),fill=(58,75,93))
        g.rectangle((x,819,x+int(704*k/self.n),824),fill=CYAN)
        label(im,x,872,"Inset shows the wrist camera. No frame interpolation.",17,MUTED)


def main():
    cv2.setNumThreads(1)
    scratch=OUT/"render-inspection.mp4"
    dest=REPORT/"inspector-comparison.mp4"
    check(not dest.exists() and not scratch.exists(),"Already rendered")
    proc=subprocess.Popen(["ffmpeg","-v","error","-n","-f","rawvideo","-pix_fmt","rgb24","-s","1536x944",
        "-r",str(FPS),"-i","pipe:0","-an","-c:v","libx264","-threads","2","-preset","veryfast",
        "-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(scratch)],stdin=subprocess.PIPE)
    count=0
    refs=[]
    try:
        for kind in (EXEC,STAGE):
            for layout,pair in deck(kind):
                tag=str(len(refs)+1).zfill(2)+" OF 08"
                ref=dict(kind=kind,layout=layout,slots=[p["slot"] for p in pair],begin=count/FPS)
                if kind==EXEC:
                    clips=[Movie(r) for r in pair]
                    for k in range(0,max(z.n for z in clips)+1,3):
                        im=canvas(layout,kind,tag)
                        for j,clip in enumerate(clips):
                            clip.draw(im,32+768*j,k)
                        proc.stdin.write(im.tobytes())
                        count+=1
                ref["decision"]=count/FPS
                im=canvas(layout,kind,tag)
                for j,r in enumerate(pair):
                    inspect(im,r,32+768*j,kind==STAGE)
                if layout=="IO" and tag[:2] in ("01","05"):
                    im.save(REPORT/("inspector-"+("executed" if kind==EXEC else "staged")+".png"))
                for _ in range(5*FPS):
                    proc.stdin.write(im.tobytes())
                    count+=1
                refs.append(ref)
        proc.stdin.close()
        check(proc.wait(timeout=120)==0,"Encoder error")
    finally:
        if proc.poll() is None:
            proc.kill()
    n=int(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-show_entries","stream=nb_frames",
        "-of","default=nokey=1:noprint_wrappers=1",str(scratch)]))
    check(n==count,"Frame loss")
    scratch.rename(dest)
    once(REPORT/"inspector-video.json",dict(source=digest(HERE/"inspector_video.py"),video=digest(dest),
       frames=n,fps=FPS,chapters=refs,selection="Every sibling of first group per layout, executed then staged.",
       records={k:digest(REPORT/(k+"-external.json")) for k in (EXEC,STAGE)}))


if __name__=="__main__":
    main()
