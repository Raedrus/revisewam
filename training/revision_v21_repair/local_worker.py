"""Isolated CARRY context. The only added input to this process is a sealed numeric calibration."""
from pathlib import Path
from multiprocessing.connection import Connection
import sys,os
import cv2, torch
import numpy as np
from training.revision_v2.actors import SkillActor,point_design
from training.revision_v2.contracts import check,digest,load,ControlV2
from training.revision_v2.policy import LENGTH,unpack
from training.revision_v21.motor_worker import Motor,ARMS
from .kernel import residual

class LocalCarry(SkillActor):
    def __init__(self,anchor,model):
        super().__init__(1)
        self.load_state_dict(anchor.state_dict(),strict=True)
        self.model=model
        self.to(anchor.endpoint.device).eval().requires_grad_(False)

    def context(self,pixel,entry,goal):
        ctx=super().context(pixel,entry,goal)
        x=point_design(pixel)[:,1:3].detach().cpu().numpy()
        offsets=ctx.new_tensor([residual(self.model,z)*.001 for z in x])
        ctx[:,6]+=offsets
        return ctx

def worker(fd):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.set_float32_matmul_precision('highest')
    pipe=Connection(fd)
    bundle=Path('bundle')
    weights=Path('weights')
    model=Motor(bundle,weights)
    model.old.actor[1]=LocalCarry(model.old.actor[1],load('calibration.json'))
    for t,s in enumerate([0,1,2,2]):
        rgb=np.zeros((128,128,3),np.uint8)
        p=ControlV2(np.zeros((5,9),np.float32),np.zeros(9,np.float32),rgb,rgb,t,t,s,np.zeros(3 if s else 6,np.float32))
        model.step(p,np.zeros(7,np.float32),'P1')
    check(not any(n.startswith(('isaaclab','isaacsim','training.revision_v2.evaluate','training.revision_v2.demonstrator',
           'training.revision_v21.audit','training.revision_v21_repair.fit','sim.scene')) for n in sys.modules),'Invalid import')
    key=digest(b''.join(Path(n).read_bytes() for n in ('bundle/bundle.json','weights/bundle.json','calibration.json')))
    def deny(name,args):
        if name in ('open','os.system','subprocess.Popen','os.listdir','os.scandir') or name.startswith('socket.'):
            raise PermissionError(name)
    sys.addaudithook(deny)
    pipe.send_bytes(key.encode())
    while True:
        packet=pipe.recv_bytes(LENGTH+1)
        if not packet:return
        check(len(packet)==LENGTH+1 and packet[0]==ARMS.index('P1'),'Wrong motor or unexpected information')
        p,px=unpack(packet[1:])
        pipe.send_bytes(model.step(p,px,'P1').tobytes())

if __name__=='__main__':
    worker(int(sys.argv[1]))
    os._exit(0)
