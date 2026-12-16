"""File-isolated, non-actuating preview parity service. Accept only typed causal packets."""
from multiprocessing.connection import Connection
from pathlib import Path
import sys
import os
import cv2
import torch
import numpy as np
from training.revision_v2.contracts import load,verify,check,digest
from training.revision_v2.policy import LENGTH,unpack
from training.revision_v21.invocation import START,SWITCH,CONTINUE
from training.revision_v21.rollout import proposal,guard
from training.world_model.models_v2 import PandaFK
from .motor import GOAL
from .temporal_bank import TemporalBank


def parse(blob):
    check(len(blob) in (1+GOAL.size+LENGTH,49+GOAL.size+LENGTH),'Unexpected packet length')
    mode=blob[0]
    check(mode in (START,SWITCH,CONTINUE),'Unexpected invocation')
    p,pixel=unpack(blob[1+GOAL.size:1+GOAL.size+LENGTH])
    extra=GOAL.unpack(blob[1:1+GOAL.size])
    suffix=blob[1+GOAL.size+LENGTH:]
    check(len(suffix)==(48 if p.stage==2 and mode!=CONTINUE else 0),'Illegal entry field')
    z=np.frombuffer(suffix,'<f8').copy() if suffix else None
    return p,pixel,mode,extra,z


@torch.inference_mode()
def main(fd):
    port=Connection(fd)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    verify(Path('.'),load(Path('runtime.json')))
    template=TemporalBank(Path('bundle'),Path('weights'),load(Path('context.json')),Path('motion'))
    belief=torch.zeros(1,64,device='cuda')
    fk=PandaFK().cuda()
    ident=digest(Path('runtime.json'))
    check(not set(sys.modules)&{'isaaclab','isaacsim','sim.scene','training.rack_skills',
          'training.revision_v22.clearance_teacher','training.revision_v22.release_fit',
          'training.revision_v22.reviewer','training.revision_v22.release_external',
          'training.revision_v22.temporal_refit','training.revision_v22.temporal_margin',
          'training.revision_v22.settling_practice','training.revision_v22.temporal_jaw'},'Forbidden import')
    def deny(evt,args):
        if evt in ('open','os.listdir','os.scandir','subprocess.Popen','os.system') or evt.startswith('socket.'):
            raise PermissionError(evt)
    sys.addaudithook(deny)
    port.send_bytes(ident.encode())
    active=None
    while True:
        wire=port.recv_bytes(49+LENGTH+GOAL.size)
        if not wire:break
        if wire==b'NEW':
            active=template.fresh()
            port.send_bytes(b'OK')
            continue
        check(active is not None,'Missing attempt')
        p,x,mode,extra,observation=parse(wire)
        prior_window=active.live.actors[2][0].condition
        untouched=None if prior_window is None else prior_window.window.clone()
        prediction=active.snapshot().predict(p,x,mode,belief,extra,observation)
        check(active.live.actors[2][0].condition is prior_window and
              (untouched is None or torch.equal(untouched,prior_window.window)),'Preview affected execution')
        actual,sig=active.predict(p,x,mode,extra,observation)
        check(sig==prediction.wire and prediction.proposal==digest(actual.tobytes()),'Unsafe preview')
        u,logits,modes=proposal(prediction.actors,fk,prediction.state)
        check(modes is None,'Unexpected categorical jaw')
        bounded,code,_,_=guard(prediction.state.q,u,logits,prediction.state.severe)
        alt=np.r_[bounded[0].cpu().numpy(),float(code.item())].astype(np.float32)
        port.send_bytes(actual.tobytes()+alt.tobytes())
    port.close()


if __name__=='__main__':
    main(int(sys.argv[1]))
    os._exit(0)
