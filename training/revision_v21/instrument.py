"""Readback of all accepted targets, proposal/veto rows and sensor timing."""
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from training.revision_v2.contracts import ControlV2, PickupV2, DEST, check, digest, load, verify
from training.revision_v2.control_data import grasp_goal
from training.revision_v2.actuator import dispatch, event
from training.revision_v2.features import wrist_points
from training.revision_v2.isolation import isolated_broker, assemble
from training.revision_v2.rgb import read_native
from training.revision_v2.replay import camera,unpack
from training.revision_v2.policy import pack
from training.revision_v2.sensors import images, pickup_frame
from .contracts import OUT, REPORT, PARENT, once
from .events import reduce_events
from .journal import consumed, verify_authority
from .roles import ROLES, schedule
from .regression import run as regression
from .recovery import SLOT, check_incident

LOG = np.dtype([("sha","u1",32),("ns","<u8"),("values","<f4",152)])


def read(row, authority, native=False):
    folder = OUT/"slots"/row["slot"]
    check(consumed(folder,row,authority), "Unspent record")
    m=unpack(folder/"motion.npz")
    info,cmd=load(folder/"outcome.json"),load(folder/"command.json")
    q,u,s,f = [m[k] for k in ("q","targets","stage","frames")]
    check(len(f) and f[0]==0 and np.all(np.diff(f)>0) and
          np.array_equal(q[0],m["initial"][-1]) and len(u)==info["ticks"], "Trace timing")
    issued = np.fromfile(folder/"issued.bin",dtype=[("stage","i1"),("u","<f4",9)])
    check(np.array_equal(issued["stage"],s) and np.array_equal(issued["u"],u), "Dispatch journal")
    check(info["source"]==cmd["source"]=="actor" and info["assistance"]==0 and
          cmd["goal"]==row["goal"], "Wrong source")
    crops=unpack(folder/"images.npz")["crops"]
    check(crops.shape==(len(f),4,128,128,3) and crops.dtype==np.uint8, "Bad exposure")
    for name,t in info["boundaries"].items():
        views=[camera(folder/f"{name}-{view}.png") for view in ("workspace","wrist")]
        check(t in f and np.array_equal(images(*views),crops[np.searchsorted(f,t)]), "Checkpoint mismatch")
        if name=="start":
            xy,axis=pickup_frame(*views,q[0])
            for k,v in (("tab_xyz",xy),("tab_axis",axis)):
                check(np.array_equal(v,cmd["local"][k]), "Localization mismatch")
        if name in ("start","settled"):
            check(camera(folder/f"{name}-comparison.png").std()>6, "Missing near reference")
    if native:
        for i,(_,ws,wr) in enumerate(read_native(folder,f)):
            check(np.array_equal(crops[i],images(ws,wr)), "Native crop mismatch")
    if info["status"]=="withdrawn":
        check(info["boundaries"]["withdrawal"]+45==info["boundaries"]["settled"]==len(s) and
              np.all(s[-45:]==3) and np.all(u[-45:]==u[-46]), "Settlement mismatch")
    reduce_events(m,info)
    return m,info,cmd,crops


def packets(folder,m,info,cmd,crops):
    hist=np.vstack([m["initial"][:-1],m["q"]])
    prev=np.vstack([m["rest"],m["targets"]])
    f=m["frames"]
    n=int((m["stage"]!=3).sum())
    abort=info["status"].startswith("abort_")
    for tick in range(n+int(abort)):
        if tick<n:
            j=int(m["stage"][tick])
        else:
            j=("lift","arrival","withdrawal").index(info["status"].split("_")[-1])
        if tick==0 or j!=int(m["stage"][tick-1]):
            key=("start","lift","arrival")[j]
            pixel=wrist_points(camera(folder/(key+"-wrist.png")))
            goal=(grasp_goal(cmd["local"],PickupV2(*cmd["goal"])) if j==0 else np.array(DEST,np.float32))
        i=int(np.searchsorted(f,tick,side="right"))-1
        a,b=((0,1),(1,2),(3,2))[j]
        yield ControlV2(hist[tick:tick+5],prev[tick],crops[i,b],crops[i,a],tick,int(f[i]),j,goal),pixel,tick<n


def inspect(row,authority,broker=None,native=False):
    folder=OUT/"slots"/row["slot"]
    m,info,cmd,crops=read(row,authority,native)
    log=np.fromfile(folder/"policy.bin",LOG)
    check(info["actor"]==digest(PARENT/"bundle.json"),"Parent identity")
    n=0
    limits=0
    for p,pixel,applied in packets(folder,m,info,cmd,crops):
        record=log[n]
        signature=digest(pack(p,pixel))
        check(signature==record["sha"].tobytes().hex(), "Policy input mismatch")
        if broker:
            a,e,b,k=broker.predict(p,pixel)
            check(k==signature and np.array_equal(np.r_[a.ravel(),e.ravel(),b],record["values"]), "Isolated replay")
        y=record["values"]
        u=dispatch(p.q[-1],y[:8])
        if applied:
            check(np.array_equal(u,m["targets"][n]) and event(y[64:67])!=2, "Dispatch mismatch")
        limits+=int(np.max(abs(p.q[-1,:7]+y[:7]-u[:7]))>1e-6 or abs(y[7]-u[7])>1e-6)
        n+=1
    check(n==len(log) and (log["ns"]<=10**10).all(),"Missing decisions")
    return dict(slot=row["slot"],seal=digest(folder/"seal.json"),decisions=n,clamps=limits,
                exact_replays=n if broker else 0, native_frames=len(m["frames"]) if native else 0)


def instrument():
    role=ROLES[0]
    key=digest(REPORT/(role+"-authority.json"))
    verify_authority(role,key)
    rows=schedule(role)
    report=[]
    with TemporaryDirectory(prefix="rw21-replay-") as tmp:
        d=Path(tmp)
        broker=isolated_broker(d)(assemble(d,PARENT))
        try:
            for r in rows:
                if r["slot"] == SLOT:
                    report.append(check_incident()["interrupted"])
                    continue
                first=r["draw"]<2 and r["ordinal"]==0
                result=inspect(r,key,broker if first else None,first)
                print(result,flush=True)
                report.append(result)
        finally:
            broker.close()
    data=dict(authority=key,source=digest(Path(__file__)),regression=regression(),attempts=report)
    once(REPORT/"instrument.json",data)


if __name__=="__main__":
    instrument()
