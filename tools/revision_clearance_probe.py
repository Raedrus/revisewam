"""Post hoc visibility and error localization on three *development* pairs only.

Keep the support geometry, masks and diagnostic poses out of the learned forward paths.
The workspace mask uses the published camera calibration with approximate top planes.
"""
import csv
import io
import numpy as np
import cv2
import torch

from training.rack_skills import workspace_camera
from training.world_model.dataset import _load_rgb,PICKUP_WS_CROP_FRAC
from training.revision_qualification.protocol import ROOT,Study,read,require,verify,digest
from training.revision_stage2.predict import load_panel
from training.revision_study.receipts import publish

REPORT=ROOT/"reports/revision-qualification-20261212"
CAM=workspace_camera(1280,960)


def plane_points(hsv,lo,hi,z):
    y,x=np.nonzero(cv2.inRange(hsv,lo,hi))
    x0,y0,x1,y1=np.array(PICKUP_WS_CROP_FRAC)*[1280,960,1280,960]
    uv=(np.column_stack([x,y])+.5)*[(x1-x0)/128,(y1-y0)/128]+[x0-.5,y0-.5]
    ray=(np.column_stack((uv,np.ones(len(uv))))@np.linalg.inv(CAM.K).T)@CAM.R.T
    return 1000*(CAM.eye+ray*((z-CAM.eye[2])/ray[:,2])[:,None])


def visible_gap(path):
    rgb=np.rint(_load_rgb(path,PICKUP_WS_CROP_FRAC).transpose(1,2,0)*255).astype(np.uint8)
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    body=plane_points(hsv,(85,25,30),(125,180,220),.007)
    tab=plane_points(hsv,(12,60,85),(20,255,255),.012)
    # Descriptive, left-lane-only ROIs. No labels, metadata or after-contact inputs.
    tab=tab[(tab[:,0]>415)&(tab[:,0]<540)&(tab[:,1]>-140)&(tab[:,1]<-70)]
    require(len(tab)>5,"Tab unreadable")
    body=body[(body[:,0]<420)&(body[:,0]>350)&(abs(body[:,1]-np.median(tab[:,1]))<=10)]
    require(len(body)>5,"Rack unreadable")
    return float(np.quantile(tab[:,0],.01)-np.quantile(body[:,0],.99))


def cell(out,job):
    start=out/"starts"/job["scene_id"]
    return (visible_gap(start/"start-workspace.png"),
            torch.from_numpy(_load_rgb(start/"prepickup-nest-crop.png"))[None])


@torch.no_grad()
def probe():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    st=Study("guide")
    out=st.out
    require(read(out/"closed.json")["evaluation"]==digest(out/"evaluated.sha256.json"),"No closure")
    verify(out,read(out/"evaluated.sha256.json"))
    st.choices(st.plan())
    rows=read(out/"results/rows.json")
    motions=read(out/"results/summary.json")["gate"]["execution"]
    panel=load_panel()
    result=[]
    for b in range(3):
        jobs=[next(j for j in rows if j["reset"]==b and j["layout"]==k) for k in ("long","short")]
        gaps,nests=zip(*(cell(out,j) for j in jobs))
        # Identical command (+12 mm) and seed, two measured grips by two actual crops.
        for s,model in panel.items():
            f=[j["seeds"][str(s)]["incumbent"] for j in jobs]
            o=[j["observed"][str(s)] for j in jobs]
            forecast=torch.tensor([x["code"][1] for x in f])
            observed=torch.tensor([x["code"][1] for x in o])
            score=torch.stack([model.teacher.head(observed,n.expand(2,-1,-1,-1)).sigmoid()
                               for n in nests],dim=1)
            require(max(abs(score[i,i].item()-o[i]["seat"][1]) for i in (0,1))<1e-5,"Scorer mismatch")
            item=dict(reset=b,seed=s,forecast_l2=torch.dist(*forecast).item(),
                      observed_l2=torch.dist(*observed).item())
            for i,j in enumerate(jobs):
                layout=j["layout"]
                motion=motions[j["scene_id"]]["grasp"][1]
                require(motion["command_mm"]==12,"Wrong alignment")
                item.update({f"{layout}_{k}":v for k,v in dict(
                    scene=j["scene_id"],gap_rgb_mm=gaps[i],tip_slide_mm=motion["tip_slide_mm"],
                    tab_slide_mm=motion["tab_slide_mm"],arrival_offset_mm=j["outcomes"][1]["held_offset"],
                    actual_seated=j["status"][1]=="seated",forecast_seat=f[i]["seat"][1],
                    measured_seat=o[i]["seat"][1],measured_score_at_other_crop=float(score[i,1-i])).items()})
            result.append(item)
    stream=io.StringIO()
    writer=csv.DictWriter(stream,fieldnames=list(result[0]))
    writer.writeheader()
    writer.writerows(result)
    path=REPORT/"clearance-probe.csv"
    buf=stream.getvalue().encode()
    if path.exists():
        require(path.read_bytes()==buf,"Probe changed")
    else:
        publish(path,buf)
    for k in ("forecast_l2","observed_l2","long_gap_rgb_mm","short_gap_rgb_mm"):
        vals=[r[k] for r in result]
        print(k,min(vals),max(vals))
    print("max absolute crop-only effect",max(abs(r[k+"_measured_seat"]-r[k+"_measured_score_at_other_crop"])
        for r in result for k in ("long","short")))
    print("measured hand effect at long crop", [round(r["short_measured_score_at_other_crop"]-r["long_measured_seat"],4) for r in result])


if __name__=="__main__":
    probe()
