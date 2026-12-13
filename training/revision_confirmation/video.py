"""Render the unscored live demonstration at real-time speed from synchronized Isaac captures."""
import argparse,subprocess,tempfile
from functools import lru_cache
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import numpy as np
from training.rack_skills import tip_pose,finger_gap_m
from .protocol import DEMO,REPORT,RADIUS,read,verify,require,publish

@lru_cache(None)
def font(size,style):
    return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans"+style+".ttf",size)

BG="#0B1723"
WHITE="#EFF6FA"
MUTED="#A2B9CA"
TEAL="#6DE2C1"
BLUE="#83C5FF"
DEEP="#15293A"


def render(root,dec,meta,q,target,phase,idx):
    screen=Image.new("RGB",(1920,1080),BG)
    g=ImageDraw.Draw(screen)
    def text(x,y,txt,size=22,color=WHITE,style="",anchor="lt"):
        g.text((x,y),txt,font=font(size,style),fill=color,anchor=anchor)
    def block(x,y,w,h,col=DEEP,r=8):
        g.rounded_rectangle((x,y,x+w,y+h),radius=r,fill=col)
    text(40,32,"ReviseWAM",43,WHITE,"-Bold")
    text(365,46,"One pre-pickup decision",27,MUTED)
    text(1858,44,"ISAAC SIM   /   UNSCORED DEMO",21,MUTED,"Mono","rt")
    stage="DECISION" if not idx else phase
    block(1252,27,187,50,"#173D42")
    text(1345,52,stage,22,TEAL,"-Bold","mm")
    g.line((40,99,1880,99),fill="#2F4454",width=2)
    for name,x,y,w,label in (("comparison",40,126,992,"Observer   /   display only"),
                     ("workspace",1050,126,484,"Workspace RGB"),("wrist",1050,507,484,"Wrist RGB")):
        with Image.open(root/"video"/f"{idx:04d}-{name}.png") as im:
            screen.paste(im.resize((w,w*3//4),Image.Resampling.LANCZOS),(x,y))
        length=g.textlength(label,font=font(19,"-Bold"))+26
        block(x+14,y+13,length,36,BG,5)
        text(x+27,y+22,label,19,WHITE,"-Bold")
    block(1552,126,328,744)
    text(1575,151,"SEALED CHOICE",18,MUTED,"Mono")
    text(1572,192,f"{dec['command']:+d} mm",46,TEAL,"-Bold")
    text(1575,258,"Retrieve grips" if dec["route"]=="matched_knn" else "Use frozen v3",25,WHITE,"-Bold")
    text(1575,320,"Weighted scores",21,MUTED)
    for k,(c,v) in enumerate(zip(dec["scores"]["commands_mm"],dec["scores"]["weighted"])):
        y=366+77*k
        color=TEAL if c==dec["command"] else BLUE
        text(1575,y,f"{c:+d} mm",23,color,"Mono")
        text(1856,y,f"{v:.3f}",23,color,"Mono","rt")
        block(1575,y+34,278,8,"#324659",4)
        block(1575,y+34,max(4,278*v),8,color,4)
    g.line((1575,598,1856,598),fill="#395064",width=1)
    text(1575,626,"Squared distance",21,MUTED)
    for i,(label,val) in enumerate((("Practice",dec["support"]["practice"]),("Limit",RADIUS),
                                   ("Archive",dec["support"]["archive"]))):
        text(1575,675+48*i,label,20,WHITE)
        text(1856,675+48*i,f"{val:.5f}",21,WHITE,"Mono","rt")
    text(1575,822,"Pre-contact only",18,MUTED)
    tip=tip_pose(q)[0]
    text(40,900,f"{idx/30:05.2f} s    TICK {idx:03d}",27,WHITE,"Mono")
    text(488,903,f"Measured jaw gap   {finger_gap_m(q)*1000:5.1f} mm",23,WHITE,"Mono")
    text(1075,903,f"Tool height   {tip[2]*1000:5.1f} mm",23,WHITE,"Mono")
    text(1878,903,f"Jaw target   {1000*(target[7]+target[8]):4.1f} mm",23,BLUE,"Mono","rt")
    block(40,966,1840,9,"#314759",4)
    block(40,966,max(5,1840*idx/meta["ticks"]),9,TEAL,4)
    text(40,1009,"Joint targets",20,MUTED)
    text(267,1007,"   ".join(f"{x:+.3f}" for x in target[:7])+"  rad",22,BLUE,"Mono")
    text(1878,1009,"30 Hz control    /    15 fps capture",19,MUTED,"","rt")
    return screen


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=DEMO)
    ap.add_argument("--out",type=Path,default=REPORT/"live-demo.mp4")
    args=ap.parse_args()
    root=args.root
    verify(root,read(root/"seal.json"))
    meta=read(root/"demo.json")
    decision=read(root/"decision.json")
    require(decision["issued"]<meta["started"] and not meta["graded"],"Demo chronology")
    with np.load(root/"motion.npz",allow_pickle=False) as z:
        q,targets,phases,frames=[z[k] for k in ("q","targets","phases","frames")]
    require(len(q)==len(targets)+1 and frames[0]==0 and frames[-1]==len(targets),"Video timing")
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"demo.mp4"
        cmd=["ffmpeg","-v","error","-f","rawvideo","-pixel_format","rgb24","-video_size","1920x1080",
             "-framerate","15","-i","-","-an","-c:v","libx264","-crf","17","-preset","fast","-threads","3",
             "-pix_fmt","yuv420p","-movflags","+faststart",str(path)]
        writer=subprocess.Popen(cmd,stdin=subprocess.PIPE)
        for tick in frames:
            idx=int(tick)
            frame=render(root,decision["record"],meta,q[idx],targets[max(0,idx-1)],phases[max(0,idx-1)],idx)
            for _ in range(24 if idx in (0,len(targets)) else 1):
                writer.stdin.write(frame.tobytes())
        writer.stdin.close()
        require(writer.wait()==0,"Video encoding failed")
        publish(args.out,path.read_bytes())
    print(args.out)


if __name__=="__main__":
    main()
