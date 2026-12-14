"""Replay the planner's legal encoder and first proposed motion against sealed live commands."""
import torch
import cv2
import numpy as np
from training.world_model.models_v2 import PandaFK
from .bundle import encode,Start
from .contracts import OUT,REPORT,HERE,check,digest,load,publish,PickupV2
from .cohorts import receipt
from .features import dino
from .policy import models
from .replay import camera,unpack
from .dataset import RECORD
from .actuator import imagine
from .sensors import pickup_frame
from .control_data import grasp_goal


def start_only(folder):
    # Only for auditing archived exposure zero. Live inference accepts Start, never a folder.
    with np.load(folder/"motion.npz",allow_pickle=False) as a:
        q,prev=a["initial"],a["rest"]
    return Start(camera(folder/"start-workspace.png"),camera(folder/"start-wrist.png"),q,prev)


def command_tensor(frame,candidates):
    ref=frame
    n=len(candidates)
    mm=ref.new_tensor([[c.x,c.z] for c in candidates])
    normalized=(mm-ref.new_tensor([10.,15.]))/ref.new_tensor([22.,2.])
    xy=frame[:2]+.001*mm[:,:1]*frame[2:]
    yaw=torch.atan2(frame[3],frame[2])
    return torch.cat([xy,.001*mm[:,1:],yaw.expand(n,1),normalized],-1)


@torch.inference_mode()
def compare():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    info=load(REPORT/"actor_qualify-0-6.json")
    chosen=load(OUT/"actor_selection.json")
    check(info["actor"]==chosen["bundle"] and load(REPORT/"actor-screen.json")["passed"],"Open role")
    policy=models(OUT/"actors"/chosen["name"])[0]
    fk=PandaFK().cuda()
    net=dino()
    results=[]
    for r in info["rows"]:
        folder=OUT/"slots"/r["slot"]
        check(r["trial_seal"]==digest(folder/"seal.json"),"Sensor record changed")
        start=start_only(folder)
        d=encode(start,policy,net)
        x=d["x"]
        goal=command_tensor(d["frame"],[PickupV2(*r["goal"])])
        q=x[64:73][None]
        act,logit=policy.decode(x[:64][None],goal,fk(q)[1])
        u=imagine(q,act[:,0])[0].cpu().numpy()
        # First read the previously dispatched command after the reconstruction.
        rec=np.fromfile(folder/"policy.bin",dtype=RECORD,count=1)["values"][0]
        command=np.fromfile(folder/"issued.bin",dtype=[("s","i1"),("u","<f4",(9,))],count=1)["u"][0]
        b=float(abs(x[:64].cpu().numpy()-rec[88:]).max())
        arm=float(abs(u[:7]-command[:7]).max())
        jaw=float(abs(u[7:]-command[7:]).max())
        results.append(dict(slot=r["slot"],embedding=b,arm_rad=arm,jaw_m=jaw))
    maximum={k:max(r[k] for r in results) for k in ("embedding","arm_rad","jaw_m")}
    result=dict(qualification=digest(REPORT/"actor_qualify-0-6.json"),actor=info["actor"],
        program=digest(HERE/"start_audit.py"),n=len(results),maximum=maximum,
        passed=maximum["embedding"]<1e-4 and maximum["arm_rad"]<1e-4 and maximum["jaw_m"]<2e-5,
        results=results)
    receipt(REPORT/"first-command.json",result)
    print(maximum,result["passed"],flush=True)


if __name__=="__main__":
    compare()
