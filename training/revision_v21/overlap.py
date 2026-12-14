"""Post hoc switch opportunities on native validation sensors. Never dispatch."""
from pathlib import Path
from tempfile import TemporaryDirectory
import cv2
import numpy as np
from training.revision_v2.contracts import check,load,digest,DEST,ControlV2
from training.revision_v2.rgb import read_native
from training.revision_v2.features import wrist_points
from training.revision_v2.handoff import arrival,centre
from training.revision_v2.sensors import tip_pose,images
from .contracts import REPORT,OUT,HERE,once
from .roles import ROLES,schedule
from .route_actor import RoutedActor,START
from .executor import LOG,guarded
from .instrument import read


def scan(row,authority,worker):
    path=OUT/"slots"/row["slot"]
    m,info,_,crops=read(row,authority)
    boundaries=info["boundaries"]
    begin,end=boundaries["lift"],boundaries["arrival"]
    log=np.fromfile(path/"motor.bin",dtype=LOG)
    records=[]
    for i,(t,ws,wr) in enumerate(read_native(path,m["frames"])):
        if not begin<t<=end:
            continue
        check(np.array_equal(images(ws,wr),crops[i]) and t>=4,"Noncausal exposure")
        q=m["q"][t]
        ok=arrival(wr,q)
        xy=centre(wr,q)
        margin=float(1000*np.linalg.norm(xy-np.asarray(DEST[:2]))) if xy is not None else None
        r=dict(tick=t,confirmed=None if ok is None else bool(ok),remaining=end-t,
               xy_mm=margin,z_mm=float(1000*tip_pose(q)[0][2]),gap_mm=float(1000*q[7:].sum()))
        records.append(r)
        if not ok:
            continue
        packet=ControlV2(m["q"][t-4:t+1],m["targets"][t-1],crops[i,2],crops[i,3],t,t,2,
                         np.array(DEST,np.float32))
        raw,key=worker.predict(packet,wrist_points(wr),START)
        u,code,reason,_,forced=guarded(q,raw,2,"P1",0)
        check(not forced and int(log[t]["stage"])==(1 if t<end else 2),"Unexpected event")
        current=log[t]["target"]
        if t==end:
            check(np.array_equal(u,current) and np.array_equal(raw[:280],log[t]["raw"][:280]),
                  "Actual switch differs from independent entry")
        r.update(packet=key,code=int(code),guard=int(reason),
                 max_arm_difference_mrad=float(1000*np.max(np.abs(u[:7]-current[:7]))),
                 gap_difference_mm=float(1000*(u[7:].sum()-current[7:].sum())),
                 hypothetical_tip_difference_mm=float(1000*np.linalg.norm(tip_pose(u)[0]-tip_pose(current)[0])))
    check(records[-1]["remaining"]==0 and records[-1]["confirmed"],"Missing factual handoff")
    candidates=[r for r in records[:-1] if r["confirmed"]]
    return dict(slot=row["slot"],group=row["group"],layout=row["layout"],goal=row["goal"],
         seal=digest(path/"seal.json"),carry_ticks=end-begin,interior=len(records)-1,
         early=len(candidates),max_advance=max([r["remaining"] for r in candidates],default=0),
         unknown=sum(r["confirmed"] is None for r in records),readings=records)


def run():
    cv2.setNumThreads(1)
    src=REPORT/"place-screen.json"
    rows=[r for r in schedule(ROLES[1]) if r["native"] and r["arm"]=="P1"]
    check(len(rows)==6 and load(src)["decision"]["candidate"]=="P1","Missing native validation")
    with TemporaryDirectory(prefix="rw21-overlap-") as temp:
        worker=RoutedActor(Path(temp))
        try:
            outputs=[scan(r,load(src)["authority"],worker) for r in rows]
        finally:
            worker.close()
    once(REPORT/"switch-window.json",dict(code=digest(HERE/"overlap.py"),actor=worker.identity,
         source=digest(src),rows=outputs,scope="Sensor and first-command diagnosis only. No physical switch."))
    print([(r["layout"],r["goal"],r["early"],r["max_advance"]) for r in outputs])


if __name__=="__main__":
    run()
