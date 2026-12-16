"""Two-phase selector/decoder boundary for the single-invocation M1 experiment.

This file also runs in a stripped policy process. It owns perception and the
choice. It never accepts a runner-supplied skill, offset, goal or stage.
"""
import struct
from pathlib import Path
import numpy as np
import torch
from training.revision_v2.actors import SkillActor
from training.revision_v2.actuator import dispatch, event
from training.revision_v2.contracts import TICKS, check, digest, serial
from training.revision_v2.control_data import grasp_goal
from training.revision_v2.features import dino, vision, robot, wrist_points
from training.revision_v2.sensors import pickup_frame, resize, finger_gap_m
from .contracts import Observation22, PANEL
from .decision import observation_decision

HEADER = struct.Struct("<II")
PIXELS = 960*1280*3
PREFIX = HEADER.size+54*4
MAX_PACKET = PREFIX+2*PIXELS


def pack(obs):
    check(type(obs) is Observation22, "Wire only accepts observations")
    rgb = obs.workspace.tobytes()+obs.wrist.tobytes() if obs.tick==obs.exposure else b""
    return HEADER.pack(obs.tick, obs.exposure)+obs.history.tobytes()+obs.previous.tobytes()+rgb


def unpack(blob, old):
    check(PREFIX <= len(blob) <= MAX_PACKET, "Malformed packet")
    t, image = HEADER.unpack_from(blob)
    fields = np.frombuffer(blob, np.float32, 54, HEADER.size).copy()
    if image==t:
        check(len(blob)==MAX_PACKET, "Missing exposure")
        rgb = np.frombuffer(blob, np.uint8, offset=PREFIX).copy().reshape(2,960,1280,3)
        ws, wr = rgb
    else:
        check(len(blob)==PREFIX and old is not None and image==old.exposure,"Cache mismatch")
        ws, wr = old.workspace,old.wrist
    return Observation22(ws,wr,fields[:45].reshape(5,9),fields[45:],t,image)


def bounded(current, raw, count):
    row = raw[:8]
    target = dispatch(current,row)
    arm = np.max(abs(current[:7]+row[:7]-target[:7]))
    jaw = abs(float(row[7]-target[7]))
    count = count+1 if arm>.010 or jaw>.005 else 0
    code=event(raw[64:67])
    reason="actor_abort" if code==2 else "limit" if count>=5 else None
    return target, dict(event=code, severe=count, veto=reason, arm_clip=float(arm),
                        jaw_clip=jaw)


class WiringWAM:
    def __init__(self, root):
        self.net = dino()
        self.actor = SkillActor(0)
        self.actor.load_state_dict(torch.load(root/'grasp.pt',weights_only=True,map_location='cpu'))
        self.actor.cuda().eval().requires_grad_(False)
        with np.load(root/'lift-selector.npz',allow_pickle=False) as z:
            self.model = {name:z[name] for name in z.files}
        check(set(self.model)=={'mean','weights','rms'}, "Model schema")
        self.reset()

    def reset(self):
        self.last=self.pending=self.written=self.hidden=None
        self.closed=False
        self.severe=0

    @torch.inference_mode()
    def begin(self, obs):
        check(not self.closed and self.pending is None and type(obs) is Observation22, "Reentrant decision")
        if self.last is not None:
            obs.follows(self.last,self.written)
        else:
            check(obs.tick==obs.exposure==0, "Missing entry")
        check(obs.tick<TICKS[0], "Exhausted motor allowance")
        if obs.tick==obs.exposure:
            crops = np.stack([resize(obs.workspace,(260,260,620,620)),
                              resize(obs.wrist,(192,288,1088,864))])
            desc, spatial = vision(self.net,crops[None])
            self.view=self.actor.encode_vision(self.tensor(desc),self.tensor(spatial))
        if self.last is None:
            try:
                center,axis=pickup_frame(obs.workspace,obs.wrist,obs.history[-1])
            except (ValueError,RuntimeError):
                center=axis=None
            decision=observation_decision(self.model,desc[0].astype(np.float64),
                    localized=center is not None,free_hand=finger_gap_m(obs.history[-1])>=.045)
            if decision['pick'] is not None:
                self.selection=decision
                self.goal=grasp_goal(dict(tab_xyz=center,tab_axis=axis),PANEL[decision['pick']])
                self.pixel=wrist_points(obs.wrist)
                decision.update(center=center.tolist(),axis=axis.tolist(),goal=self.goal.tolist())
            else:
                self.closed=True
        else:
            decision=dict(result='CONTINUE',selected='GRASP',pick=self.selection['pick'],
                          intent=self.selection['intent'],goal=self.goal.tolist())
        data=serial(dict(packet=obs.key(),tick=obs.tick,exposure=obs.exposure,**decision))
        if not self.closed:
            self.pending=(obs,digest(data))
        return data

    @staticmethod
    def tensor(x):
        return torch.as_tensor(x,dtype=torch.float32,device="cuda")

    @torch.inference_mode()
    def decode(self, decision_digest):
        check(not self.closed and self.pending is not None and self.pending[1]==decision_digest,
              "Unacknowledged decision")
        obs,_=self.pending
        self.pending=None
        q=obs.history
        pos,_,inv=robot(q[-1])
        to=self.tensor
        if self.last is None:
            self.goal_tensor=to(self.goal)[None]
            self.context=self.actor.context(to(self.pixel)[None],to(pos)[None],self.goal_tensor)
            self.prior=pos
        # Keep the source's cuDNN vision convention. Full precision only for
        # the recurrent path, without changing the DINO or spatial features.
        old_precision=torch.backends.cudnn.allow_tf32
        torch.backends.cudnn.allow_tf32=False
        try:
            b,self.hidden=self.actor.observe(to(q[-1])[None,None],to(obs.previous)[None,None],
                to(pos)[None,None],to(pos-self.prior)[None,None],to(q[-1]-q[-2])[None,None],
                to([[obs.tick-obs.exposure]]), self.view[:,None],self.context[:,None],self.hidden)
            u,logits=self.actor.decode(b[:,0],self.goal_tensor,to(inv)[None])
        finally:
            torch.backends.cudnn.allow_tf32=old_precision
        raw=torch.cat([u.flatten(),logits.flatten(),b.flatten()]).cpu().numpy()
        check(raw.shape==(152,) and np.isfinite(raw).all(), "Broken motor")
        self.written,guard=bounded(q[-1],raw,self.severe)
        self.severe=guard['severe']
        self.closed=guard['event']!=0 or guard['veto'] is not None
        self.last=obs
        self.prior=pos
        return raw


def worker(fd,root):
    import cv2
    import os
    import sys
    from multiprocessing.connection import Connection
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.set_float32_matmul_precision("highest")
    client=Connection(fd)
    policy=WiringWAM(root)
    # Warm up kernels only on an empty image. No demonstration or recorded commands.
    blank=np.zeros((1,2,128,128,3),np.uint8)
    desc,spatial=vision(policy.net,blank)
    with torch.inference_mode():
        policy.actor.encode_vision(policy.tensor(desc),policy.tensor(spatial))
    forbidden=('training.rack_skills','sim.scene','isaaclab','training.revision_v2.demonstrator',
               'training.revision_v21.inspector_fit','training.fixture_seat_evaluation.terminal')
    check(not set(forbidden).intersection(sys.modules), "Privileged import")
    key=digest((digest(root/'grasp.pt')+digest(root/'lift-selector.npz')).encode())
    def deny(evt,args):
        if evt in ('open','subprocess.Popen','os.system','socket.connect','os.listdir','os.scandir'):
            raise PermissionError('Isolated worker has no filesystem or network access')
        if evt=='import' and args[0] in forbidden:
            raise PermissionError('No external model inputs')
    sys.addaudithook(deny)
    client.send_bytes(key.encode())
    while True:
        blob=client.recv_bytes(MAX_PACKET+1)
        if not blob:
            break
        if blob[:1]==b'O':
            client.send_bytes(policy.begin(unpack(blob[1:],policy.last)))
        else:
            check(blob[:1]==b'D' and len(blob)==65,'Unknown request')
            client.send_bytes(policy.decode(blob[1:].decode()).tobytes())
    os._exit(0)


if __name__=='__main__':
    import sys
    worker(int(sys.argv[1]),Path.cwd())
