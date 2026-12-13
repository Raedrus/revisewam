"""Pixel-only diagnostics. Annotate with alignment only after extracting views."""
import base64
from collections import defaultdict
import cv2
import numpy as np

from training.revision_arrival.metrics import distance, assess
from training.world_model.dataset import PICKUP_WS_CROP_FRAC, WRIST_START_CROP_FRAC, _load_rgb
from .data import (ROOT, REPORT, EXTENDED, ZOOM, WRIST_HAND_CROP_FRAC, csv, json, read,
                   require, verify, inventory, checked_save, table)

ALIGN=ROOT/"outputs/revision-alignment-dev-20261212-v1"
RESULT=ROOT/"reports/revision-alignment-20261212"
CROPS={"reader":WRIST_HAND_CROP_FRAC,"zoom":ZOOM,"extended":EXTENDED,
       "workspace":PICKUP_WS_CROP_FRAC,"start_wrist":WRIST_START_CROP_FRAC,
       "workspace_zoom":(314/1280,316/960,542/1280,586/960),
       "start_wrist_zoom":(.28,.34,.72,.60),"nest":(0,0,1,1)}


def bounds(rgb,frac):
    h,w=rgb.shape[:2]
    x0,y0,x1,y1=[round(k*d) for k,d in zip(frac,[w,h,w,h],strict=True)]
    return np.s_[y0:y1,x0:x1]


def tab(hsv):
    color=cv2.inRange(hsv,(12,60,85),(20,255,255))
    n,labels,stats,_=cv2.connectedComponentsWithStats(color)
    if n==1 or stats[1:,4].max()<100:
        return np.zeros_like(color)
    return (labels==1+stats[1:,4].argmax()).astype(np.uint8)


def tab_only(rgb):
    mask=tab(cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV))
    return rgb*mask[:,:,None]


def crop(rgb,frac,size=128):
    return cv2.resize(rgb[bounds(rgb,frac)],(size,size),interpolation=cv2.INTER_AREA)


def encode(rgb):
    ok,b=cv2.imencode(".png",rgb[:,:,::-1])
    require(ok,"Encoding failure")
    return base64.b64encode(b).decode()


def run():
    cv2.setNumThreads(1)
    data=inventory()
    verify(ALIGN,{"closed.json":"96f3d381ef66180fd61184af6c22be7654a431bcd6a6aaa180f2d33479e46057"})
    verify(ALIGN,read(ALIGN/"evaluated.sha256.json"))
    verify(RESULT,{"trials.csv":"ec0ba4ab429ea5950384d7afe07f32f93f04c5caff00f0c1a8672bcaea120dba"})
    plan=read(ALIGN/"manifest.json")
    metrics,examples=[],{}
    features={}
    seen=set()
    def inspect(folder,file,names,cohort,ident,example=None,record=False):
        p=folder/file
        rgb=cv2.cvtColor(cv2.imread(str(p)),cv2.COLOR_BGR2RGB)
        hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
        mask=tab(hsv)
        blue=cv2.inRange(hsv,(85,25,30),(125,180,220))
        for name in names:
            fraction=CROPS[name]
            sl=bounds(rgb,fraction)
            part=mask[sl]
            visible=part.sum()/mask.sum() if mask.any() else None
            view=crop(rgb,fraction)
            if name not in seen:
                actual=_load_rgb(p,fraction if name!="nest" else None)
                require(np.array_equal(view.transpose(2,0,1).astype(np.float32)/255.,actual),"Transform drift")
                seen.add(name)
            model_mask=tab(cv2.cvtColor(view,cv2.COLOR_RGB2HSV))
            _,_,w,h=cv2.boundingRect(model_mask)
            metrics.append(dict(cohort=cohort,trial=ident,view=name,raw_width=rgb.shape[1],raw_height=rgb.shape[0],
                      width=part.shape[1],height=part.shape[0],tab_pixels=int(mask.sum()),fraction=visible,
                      top_cut=bool(part[0].any()),bottom_cut=bool(part[-1].any()),model_tab_w=w,model_tab_h=h,
                      blue_fraction=float((blue[sl]>0).mean()),std=float(view.std())))
            if record:
                features[ident][name]=view
                features[ident][name+"_256"]=crop(rgb,fraction,256)
                features[ident][name+"_tab"]=crop(rgb*mask[:,:,None],fraction)
                features[ident][name+"_background"]=crop(rgb*(1-mask[:,:,None]),fraction)
            if example:
                examples.setdefault(example,{})[name]=encode(view)
                examples[example][name+"_raw"]=encode(cv2.resize(rgb,(512,384),interpolation=cv2.INTER_AREA)) if name!="nest" else encode(rgb)
                if name=="extended":
                    examples[example]["tab"]=encode(crop(rgb*mask[:,:,None],fraction))
    def starts(folder,tag,ident,example):
        inspect(folder,"start-workspace.png",["workspace","workspace_zoom"],tag,ident,example)
        inspect(folder,"start-wrist.png",["start_wrist","start_wrist_zoom"],tag,ident,example)
    for typ,rows in (("poolA",data.pickups),("placement",data.nests)):
        for i,r in enumerate(rows.values()):
            tag=typ+"_"+r.split
            if typ=="poolA":
                starts(r.folder,tag,r.trial_id,None)
            else:
                inspect(r.folder,"prepickup-nest-crop.png",["nest"],tag,r.trial_id)
            inspect(r.folder,"arrival-wrist.png",["reader","zoom","extended"],tag,r.trial_id)
    for j in sorted(plan["scenes"],key=lambda j:(-j["body_mm"],j["reset"])):
        sid=j["scene_id"]
        start=ALIGN/"starts"/sid
        verify(ALIGN,read(ALIGN/"decisions.sha256.json"))
        verify(start,read(start/"receipt.json"))
        example=f'{j["body_mm"]} mm rack · reset {j["reset"]}'
        starts(start,"alignment",sid,example)
        inspect(start,"prepickup-nest-crop.png",["nest"],"alignment",sid,example)
        for command,tid in j["branches"].items():
            folder=ALIGN/"trials"/tid
            verify(ALIGN,read(ALIGN/"audit/attempts"/tid/"receipt.json")["files_sha256"])
            features[tid]={}
            selected=command==("32" if j["body_mm"]==142 else "12")
            inspect(folder,"arrival-wrist.png",["reader","zoom","extended"],"alignment",tid,
                    example if selected else None,True)
            if selected:
                examples[example].update(command=command,trial=tid)
    table("view-measurements.csv",metrics)
    summaries=[]
    for cohort,name in sorted(set((v["cohort"],v["view"]) for v in metrics)):
        values=[r for r in metrics if r["cohort"]==cohort and r["view"]==name]
        retained=[v["fraction"] for v in values if v["fraction"] is not None]
        summaries.append(dict(cohort=cohort,view=name,n=len(values),detected=len(retained),
                median_visible=float(np.median(retained)) if retained else None,
                under_95pct=sum(v<.95 for v in retained),top=sum(v["top_cut"] for v in values),
                bottom=sum(v["bottom_cut"] for v in values),
                blue_over_1pct=sum(v["blue_fraction"]>.01 for v in values),
                median_w=float(np.median([v["model_tab_w"] for v in values])),
                median_h=float(np.median([v["model_tab_h"] for v in values]))))
    table("view-summary.csv",summaries)
    with (RESULT/"trials.csv").open() as f:
        trials=list(csv.DictReader(f))
    require(len(trials)==len(features)==72 and {r["trial"] for r in trials}==set(features),"Coverage drift")
    errors=[]
    for b,c in [(142,32),(104,12)]:
        for both in (True,False):
            sel=[r for r in trials if int(r["body"])==b and int(r["command"])==c
                 and (both or r["released"]=="True")]
            for key in features[sel[0]["trial"]]:
                dist=distance([features[r["trial"]][key] for r in sel])
                for target in ("dx_mm","pitch_deg"):
                    stats,_=assess(dist,[r["reset"] for r in sel],[float(r[target]) for r in sel],"leave_reset")
                    errors.append(dict(body=b,scope="all" if both else "released",view=key,target=target,**stats))
    table("view-comparison.csv",errors)
    template=(ROOT/"training/revision_discovery/views.html").read_text()
    checked_save(REPORT/"views.html",template.replace("__DATA__",json.dumps(examples)).encode())


if __name__=="__main__":
    run()
