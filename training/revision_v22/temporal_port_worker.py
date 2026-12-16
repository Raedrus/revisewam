"""Cold PLACE compatibility only. No routing policy, live writes or training."""
from multiprocessing.connection import Connection
from pathlib import Path
from types import SimpleNamespace
import sys
import os
import cv2
import torch
import numpy as np
from training.revision_v2.contracts import load,verify,check,digest,TICKS
from training.revision_v2.features import DINO_SHA
from training.world_model.models_v2 import PandaFK
from .contracts import PANEL
from .controller import unpack,MAX_PACKET
from .invocation import request
from .optical_control import FusedInstrument
from .temporal_control import TemporalMotor,TemporalEffects
from .temporal_bridge import TemporalImagination
from .temporal_bank import TemporalBank
from .encoder import SensorCache
from .planning import Ledger
from .dynamics import Imagination


class Probe:
    """No progress evidence. Exercise one proposed option, never choose an action."""
    def measure(self,*_):
        return SimpleNamespace(terminal=False,flags=(None,)*5,veto=lambda op:None)


@torch.inference_mode()
def examine(o,template,radii,model):
    ledger=Ledger(sum(TICKS))
    opts=ledger.offers(PANEL)
    i=next(i for i,opt in enumerate(opts) if opt.skill=='PLACE')
    bank=template.fresh()
    motor=TemporalMotor(bank,radii)
    exposure=SensorCache(bank.live.net,DINO_SHA).read(o)
    sensor=FusedInstrument(Probe(),motor).measure(o,exposure,ledger)
    denied=[sensor.veto(opt) if opt.skill=='PLACE' else 'outside_single_option_probe' for opt in opts]
    belief=torch.zeros(1,64,device='cuda')
    result=model.imagine(o,opts,motor.snapshot(),ledger,belief,denied)
    check(bank.live.clock.last is None and all(m.locked is None and m.condition is None for m in bank.live.actors[2]),
          'Hypothetical call changed actual memory')
    if sensor.handoff is None:
        check(result.veto[i] and result.evidence[i] is None,'Absent observation accepted')
        return b'N'
    check(not result.veto[i] and result.evidence[i] is not None,'No preview')
    p,x,mode=request(o,opts[i],ledger,bank.live)
    raw,key=motor.predict(p,x,mode,result.evidence[i].adjustment)
    result.evidence[i].confirm(key,raw)
    return b'Y'+np.asarray(sensor.reading.parameters,dtype='<f8').tobytes()+raw.tobytes()


def main(fd):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.manual_seed(22640)
    verify(Path('.'),load(Path('runtime.json')))
    bank=TemporalBank(Path('bundle'),Path('weights'),load(Path('context.json')),Path('motion'))
    radii=load(Path('radii.json'))
    # The endpoint models are deliberately untrained. Only the actor output
    # and the input/proposal identity enter the compatibility test.
    models=[Imagination(0),Imagination(1),TemporalImagination()]
    model=TemporalEffects(models,PandaFK(),(0.,)*3,endpoint_only=True).eval().requires_grad_(False).cuda()
    port=Connection(fd)
    key=digest(Path('runtime.json'))
    check(not set(sys.modules)&{'training.world_model.dataset','training.rack_skills',
          'training.revision_v22.clearance_teacher','training.revision_v22.release_fit',
          'training.revision_v22.reviewer','training.revision_v22.release_external',
          'training.revision_v22.temporal_bridge_fit','training.revision_v22.temporal_margin',
          'training.revision_v22.temporal_refit','training.revision_v22.temporal_jaw',
          'isaaclab','isaacsim','sim.scene'},'Unauthorized module')
    def deny(evt,args):
        if evt in ('open','os.listdir','os.scandir','subprocess.Popen','os.system') or evt.startswith('socket.'):
            raise PermissionError(evt)
    sys.addaudithook(deny)
    port.send_bytes(key.encode())
    while True:
        raw=port.recv_bytes(MAX_PACKET+1)
        if not raw:break
        check(len(raw)==MAX_PACKET,'Missing image or extra metadata')
        o=unpack(raw,None)
        check(o.tick==o.exposure==0,'Expected cold reset')
        port.send_bytes(examine(o,bank,radii,model))


if __name__=='__main__':
    main(int(sys.argv[1]))
    os._exit(0)
