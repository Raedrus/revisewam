"""Independent fixture and chronology verification only. No physical inputs to the skills."""
import math
import numpy as np
from .protocol import (ROOT,OUT,HERE,checked,read,verify,digest,hashes,require)
from .collect import geometry
from .motor import original
from training.revision_sliding.audit import camera,no_files
from training.revision_discovery.data import checked_save
import json


def store(path,data):
    checked_save(path,(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n").encode())


def check_setup(block,item):
    path=OUT/"audit/setup"/(item.get("trial",item["scene"])+".json")
    saved=read(path)
    expected=geometry(block["jitter"],item)
    err=0.
    yaw=expected["yaw"]
    for name in ("stop","support","rear"):
        view=saved[name]
        for pos in (view["visual"],view["physical"][:3]):
            err=max(err,float(np.max(np.abs(np.subtract(pos,expected[name])))))
        quat=np.array([math.cos(yaw/2),0,0,math.sin(yaw/2)])
        require(abs(abs(np.dot(quat,view["physical"][3:]))-1)<1e-6 and
                abs(math.radians(view["angle"])-yaw)<1e-6,"Part angle changed")
    require(err<1e-6,"Part relocation error")
    return path,err


def start_packet(item):
    p=OUT/"starts"/item.get("source",item["scene"])
    verify(p,read(p/"receipt.json"))
    with np.load(p/"encoders.npz") as z:
        q=z["q_start"]
    return [camera(p/f"start-{k}.png") for k in ("workspace","wrist")],q


def check_starts():
    m=checked()
    orig=original()
    files,err=[],[]
    for b in m["blocks"]:
        for a in b["starts"]:
            path,delta=check_setup(b,a)
            files.append(path)
            err.append(delta)
            images,q=start_packet(a)
            with no_files():
                loc,axis=orig.table_tab_pose(*images,q)
            require(np.isfinite(loc).all() and np.isfinite(axis).all(),"Invalid sensor packet")
    require(len(files)==48,"Incomplete")
    store(OUT/"setup-check.json",dict(files=hashes(files+[HERE/"integrity.py"]),max_m=max(err)))
    print("Setup and localization verified",len(files),max(err))


if __name__=="__main__":
    check_starts()
