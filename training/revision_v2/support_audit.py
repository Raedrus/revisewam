"""Post-closure sensor diagnosis and independent grades. Outputs never feed selection."""
import numpy as np
import cv2
from .contracts import OUT,REPORT,load,digest,check
from .cohorts import locked,path,receipt
from .replay import camera,unpack
from .sensors import tip_pose,wrist_camera,workspace_camera
from .evaluate import physical


def estimate(rgb,q):
    mask=cv2.inRange(cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV),(12,60,85),(20,255,255))
    curves,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not curves:
        return dict(rejection="no_visible_region")
    blob=max(curves,key=cv2.contourArea)
    x,y,w,h=cv2.boundingRect(blob)
    if cv2.contourArea(blob)<300 or min(x,y)<=0 or x+w>=1280 or y+h>=960:
        return dict(rejection="size_or_frame")
    tip,rot,_=tip_pose(q)
    cam=wrist_camera(workspace_camera(1280,960),q)
    def distance(d):
        ends=np.stack([cam.on_plane([x+w/2,py],tip[2]+d+z)
                       for py,z in ((y,.006),(y+h-1,-.006))])
        return (ends[1]-ends[0])@rot[:,0]
    a,b=distance(0),distance(.01)
    if abs(b-a)<1e-8:
        return dict(rejection="singular")
    depth=(.09-a)*.01/(b-a)
    reason="depth_out_of_domain" if not -.020<=depth<=.010 else None
    return dict(rejection=reason,inferred_mm=float(1000*depth),extent_pixels=h)


def close():
    check(load(REPORT/"probe-exit.json")["closed"]==digest(REPORT/"judge-transfer.json"),"Unclosed screen")
    data=locked("judge_transfer")
    rows=[]
    for r in data["rows"]:
        f=OUT/"slots"/r["slot"]
        m=unpack(f/"motion.npz")
        o=load(f/"outcome.json")
        info={}
        if "arrival" in o["boundaries"]:
            info=estimate(camera(f/"arrival-wrist.png"),m["q"][o["boundaries"]["arrival"]])
        out=physical(r["slot"])
        rows.append(dict(slot=r["slot"],status=o["status"],measure=info,goal=r["goal"],
                    physical=out,seal=digest(f/"seal.json")))
    rejected=[r for r in rows if r["status"]=="sensor_fault"]
    report=dict(transfer=digest(REPORT/"judge-transfer.json"),eligibility=digest(REPORT/"probe-exit.json"),
          attempts=len(rows),terminal_passes=sum(r["physical"]["success"] for r in rows),
          measurement_rejections=len(rejected),out_of_domain=sum(r["measure"].get("rejection")=="depth_out_of_domain"
          for r in rejected),rows=rows)
    receipt(REPORT/"audit_only/support-diagnosis.json",report)
    print({k:v for k,v in report.items() if k!="rows"})
    print([(r["goal"][0],round(r["measure"].get("inferred_mm",0),2)) for r in rejected])


if __name__=="__main__":
    close()
