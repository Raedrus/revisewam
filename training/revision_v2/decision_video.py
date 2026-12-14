"""All three recorded executions on the earliest complete development draw."""
import os
import subprocess
from pathlib import Path
import numpy as np
import cv2
from PIL import Image,ImageDraw
from .contracts import OUT,REPORT,HERE,GOALS,digest,check,load,publish
from .demo import text,paste,DARK,PANEL,TEAL,ORANGE,INK,MUTED
from .replay import unpack,camera
from .choice import issued


def evidence(r,t):
    folder=OUT/"slots"/r["slot"]
    receipt=load(folder/"seal.json")
    check(digest(folder/"seal.json")==r["trial_seal"] and t["slot"]==r["slot"],"Wrong trial")
    for n in ("policy.bin","issued.bin","motion.npz","images.npz","outcome.json","command.json"):
        check(digest(folder/n)==receipt[n],"Changed trace")
    record=load(folder/"outcome.json")
    check(record["source"]=="actor" and not record["assistance"] and
          record["decision"]==r["decision"],"Mixed controller")
    m=unpack(folder/"motion.npz")
    crops=unpack(folder/"images.npz")["crops"]
    end=record["ticks"]
    check(len(m["targets"])==end and m["frames"][0]==0 and
          len(crops)==len(m["frames"]),"Camera alignment")
    side=top=None
    if record["status"]=="withdrawn":
        for name in ("settled-workspace.png","settled-comparison.png"):
            check(digest(folder/name)==receipt[name],"Changed settled camera")
        side=camera(folder/"settled-comparison.png")[359:669,385:891]
        top=camera(folder/"settled-workspace.png")[195:505,634:1140]
    proof=dict(slot=r["slot"],role=r["role"],model=record["actor"],seal=r["trial_seal"],
         requested=load(folder/"command.json")["goal"],recorded=r["goal"],executed=receipt["issued.bin"],
         sensor_model_trace=receipt["policy.bin"],source="lossless 128-pixel crops plus terminal review",
         boundaries=record["boundaries"],frames=len(crops),terminal=t,visual=r["visual"])
    return dict(m=m,crops=crops,record=record,side=side,top=top,end=end,proof=proof)


def column(c,d,x,t,chosen,a,score):
    proof=a["proof"]
    g=proof["requested"][0]
    border=TEAL if chosen else PANEL
    d.rounded_rectangle((x,125,x+395,647),radius=12,fill=PANEL,outline=border,width=3)
    text(d,(x+18,144),f"{g:+d} mm",25,"B")
    if chosen:
        text(d,(x+243,147),"K=0 CHOICE",18,"B",TEAL)
    text(d,(x+18,182),f"Pre-contact score    {score:.3g}",19,"mono",MUTED)
    m=a["m"]
    ended=t>=a["end"]
    i=min(max(t,0),a["end"])
    gap=float(m["q"][i,7:].sum())*1000
    k=max(0,np.searchsorted(m["frames"],i,side="right")-1)
    stage=int(m["stage"][min(i,a["end"]-1)])
    img=a["crops"][k]
    if ended and a["top"] is not None:
        paste(c,a["top"],(x+67,220,261,160))
        paste(c,a["side"],(x+67,388,261,160))
    else:
        first=0 if stage==0 else 3
        paste(c,img[first],(x+18,220,212,212))
        paste(c,img[1],(x+238,220,140,140))
        paste(c,img[2],(x+238,368,140,140))
        text(d,(x+18,450),"Pickup" if first==0 else "Nest",17,"M",MUTED)
        text(d,(x+18,482),"Wrist views",17,"M",MUTED)
    if ended:
        status=proof["terminal"]
        reason=a["record"]["status"]
        if status["unaided"]:
            label="PHYSICAL PASS"
        elif reason=="withdrawn":
            label="PHYSICAL MISS"
        else:
            label="STOP  /  "+reason.replace("abort_limit_","limit ").replace("_"," ")
        text(d,(x+18,560),label,21,"B",TEAL if status["unaided"] else ORANGE)
        failed=[label for key,label in (("gripper_clear","gripper"),("bottom_flush","flush"),
                ("footprint_fits","footprint"),("stationary","motion"),("keyed_end_correct","key"))
                if not (status.get("checks") or {}).get(key,True)]
        explanation="Failed  /  "+", ".join(failed) if failed else (
            "All final checks passed" if status["unaided"] else "No settled seat")
        text(d,(x+18,594),explanation,16,"M",MUTED)
    else:
        label="BEFORE MOTION" if t<0 else ("GRASP","CARRY","PLACE","SETTLE")[stage]
        text(d,(x+18,560),label,21,"B")
        text(d,(x+18,594),proof["slot"],16,"mono",MUTED)
    text(d,(x+18,618),f"Jaw gap   {gap:5.1f} mm",16,"mono",MUTED)


def render(panel,rows,grade,judge):
    d=load(issued(rows[0]))
    chosen=panel["indices"]["core"]
    check(chosen==d["decisions"]["core"]["index"] and
          panel["decision"]==digest(issued(rows[0])),"Unsealed choice")
    trials=[evidence(r,grade[r["slot"]]) for r in rows]
    end=max(a["end"] for a in trials)
    stem="choice-"+panel["layout"].lower()
    output=REPORT/(stem+".mp4")
    temp=OUT/(stem+f".{os.getpid()}.mp4")
    check(not output.exists(),"Video already sealed")
    encoder=subprocess.Popen(["/usr/bin/ffmpeg","-nostdin","-v","error","-f","rawvideo",
         "-pix_fmt","rgb24","-s","1280x720","-r","30","-i","-","-an","-threads","2",
         "-c:v","libx264","-preset","veryfast","-crf","17","-pix_fmt","yuv420p",
         "-movflags","+faststart","-n",str(temp)],stdin=subprocess.PIPE)
    try:
        for t,count in [(-1,75),*((t,1) for t in range(end)),(end,135)]:
            canvas=Image.new("RGB",(1280,720),DARK)
            draw=ImageDraw.Draw(canvas)
            text(draw,(32,23),"ReviseWAM 2.0.1",29,"B")
            text(draw,(302,28),"LEARNED POLICIES    /    SIMULATION    /    DEVELOPMENT",17,"B",TEAL)
            text(draw,(1053,27),f"{panel['layout']}   •   DRAW {panel['draw']}",19,"B")
            text(draw,(32,75),"One shared start. Three separate executions. Each column shows a first attempt.",21,"R",MUTED)
            text(draw,(1076,76),f"{max(0,t)/30:5.2f} s",20,"mono")
            for i,trial in enumerate(trials):
                column(canvas,draw,32+410*i,t,i==chosen,trial,panel["scores"]["core"][i])
            text(draw,(35,675),"Score sealed before contact    •    128 px camera crops during motion    •    Physical verdict after withdrawal and settling",18,"M",MUTED)
            raw=canvas.tobytes()
            for k in range(count):
                encoder.stdin.write(raw)
        encoder.stdin.close()
        check(encoder.wait(timeout=90)==0,"Encoding failed")
    finally:
        if encoder.poll() is None:
            encoder.kill()
    publish(output,temp.read_bytes())
    temp.unlink()
    publish(output.with_suffix(".json"),dict(**trials[chosen]["proof"],
        alternatives=[r["proof"] for r in trials],physical_report=judge,program=digest(HERE/"decision_video.py"),
        decision=panel["decision"],method="core",scores=panel["scores"]["core"],index=chosen,
        draw=panel["draw"],layout=panel["layout"],sha256=digest(output)))
    print(output,flush=True)


def run():
    cv2.setNumThreads(1)
    final=load(REPORT/"audit_only/choice-analysis.json")
    check(final["decisions"]==digest(REPORT/"choice.json") and
          final["physical"]==digest(REPORT/"audit_only/choice.json"),"Not closed")
    if not final["matched_draws"]:
        print("No fully paired comparison available")
        return
    first=min(final["matched_draws"])
    data=load(REPORT/"choice.json")
    rows={r["slot"]:r for r in data["rows"]}
    grade={r["slot"]:r for r in load(REPORT/"audit_only/choice.json")["rows"]}
    for p in data["panels"]:
        if p["draw"]==first:
            check(p["matched"],"Unmatched start")
            render(p,[rows[k] for k in p["slots"]],grade,final["physical"])


if __name__=="__main__":
    run()
