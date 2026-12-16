"""M2 intervention-only learned decoder. The only extra input is the physical goal."""
from multiprocessing.connection import Connection
import math
import os
from pathlib import Path
import sys
import struct
import cv2
import numpy as np
import torch
from training.revision_v2.actors import SkillActor
from training.revision_v2.contracts import check, digest, HORIZON
from training.revision_v2.policy import ClosedLoop, LENGTH, unpack

GOAL = struct.Struct("<2f")


class CarryGoal(SkillActor):
    """Expose two goal errors to the trained trunk. No prescribed motion."""
    def __init__(self,source):
        super().__init__(1)
        self.load_state_dict(source.state_dict(),strict=True)
        self.to(source.endpoint.device).requires_grad_(False).eval()
        self.offset=(0.,0.)

    def set_goal(self,x_mm,pitch_deg):
        check(math.isfinite(x_mm) and math.isfinite(pitch_deg) and
              abs(x_mm)<=12 and abs(pitch_deg)<=8, 'Invalid CARRY goal')
        self.offset=(x_mm,pitch_deg)

    def decode(self,b,goal,pinv):
        xy=b[...,-2:]*self.pose_scale[:2]+self.pose_mean[:2]
        pose=b[...,40:46]*self.pose_scale+self.pose_mean
        desired=torch.cat((xy,torch.zeros_like(pose[...,2:5]),goal[...,2:3]),-1)
        desired[...,0]+=self.offset[0]*.001
        desired[...,4]+=math.radians(self.offset[1])
        error=(pose-desired)/self.pose_scale
        code=torch.cat((error, torch.asinh(error*12)*.5),-1)
        h=self.trunk(torch.cat((b,code),-1))
        raw=self.motor(h).unflatten(-1,(HORIZON,8))
        arm=(raw[...,:6]*self.action_scale[:6])@pinv.transpose(-1,-2)
        arm=arm+torch.nn.functional.pad(raw[...,6:7]*self.action_scale[6],(6,0))
        return torch.cat((arm,raw[...,7:8]*self.action_scale[7]),-1), self.event(h).unflatten(-1,(HORIZON,3))


def worker(fd):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    cv2.setNumThreads(1)
    conn=Connection(fd)
    model=ClosedLoop(Path('bundle'))
    actor=CarryGoal(model.actor[1])
    model.actor[1]=actor
    key=digest(Path('bundle/bundle.json'))
    check(not set(sys.modules).intersection({'isaaclab','isaacsim','sim.scene',
        'training.revision_v2.demonstrator','training.rack_skills','training.revision_v21.audit'}),
        'Disallowed import')
    def deny(name,args):
        if name in ('open','os.listdir','os.scandir','os.system','subprocess.Popen','socket.connect'):
            raise PermissionError(name)
    sys.addaudithook(deny)
    conn.send_bytes(key.encode())
    while True:
        wire=conn.recv_bytes(LENGTH+GOAL.size)
        if not wire:
            break
        check(len(wire)==LENGTH+GOAL.size,'Input length')
        packet,pixel=unpack(wire[GOAL.size:])
        x,pitch=GOAL.unpack_from(wire)
        check(packet.stage in (0,1),'No permission for PLACE')
        if packet.stage==0:
            check((x,pitch)==(0.,0.), 'No CARRY context during GRASP')
        elif model.stage!=1:
            actor.set_goal(x,pitch)
        else:
            check(actor.offset==(x,pitch),'Goal changed during CARRY')
        reply=model.step(packet,pixel)
        conn.send_bytes(reply.tobytes())
    os._exit(0)


if __name__=='__main__':
    worker(int(sys.argv[1]))
