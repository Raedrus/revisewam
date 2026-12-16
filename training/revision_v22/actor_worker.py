"""Read-isolated equivalence test for counterfactual copies and actual learned invocations."""
from multiprocessing.connection import Connection
from pathlib import Path
import sys
import os
import cv2
import torch
from training.revision_v2.contracts import check,digest
from training.revision_v2.policy import LENGTH,unpack
from training.revision_v21.invocation import START,CONTINUE,SWITCH
from .invocation import Bank


def main(fd):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    chan=Connection(fd)
    bank=Bank(Path('bundle'),Path('weights'))
    belief=torch.zeros(1,64,device='cuda')
    check(not set(sys.modules)&{'isaaclab','isaacsim','sim.scene','training.rack_skills',
          'training.revision_v2.demonstrator','training.revision_v21.audit'},'Forbidden import')
    def deny(event,args):
        if event in ('open','os.listdir','os.scandir','os.system','subprocess.Popen') or event.startswith('socket.'):
            raise PermissionError(event)
    sys.addaudithook(deny)
    chan.send_bytes(bank.identity.encode())
    while True:
        blob=chan.recv_bytes(1+LENGTH)
        if not blob:break
        check(len(blob)==1+LENGTH and blob[0] in (START,SWITCH,CONTINUE),'Hidden field')
        packet,x=unpack(blob[1:])
        predicted=bank.snapshot().predict(packet,x,blob[0],belief)
        real,signature=bank.predict(packet,x,blob[0])
        check(signature==predicted.wire and digest(real.tobytes())==predicted.proposal,
              'Imagined command disagrees with live motor')
        chan.send_bytes(real.tobytes())
    chan.close()
    os._exit(0)


if __name__=='__main__':
    main(int(sys.argv[1]))
