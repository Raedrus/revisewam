"""Compare an isolated goal-conditioned actor with its parent on training sensors."""
from contextlib import ExitStack
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from training.revision_v2.contracts import check, ControlV2, DEST
from training.revision_v2.features import wrist_points
from training.revision_v2.sensors import images
from training.revision_v2.isolation import isolated_broker,assemble
from training.revision_v21 import opening
from .carry_client import client
from .probe import example
from .practice import enrollment,sample


def compare():
    # One reset and one real held-tab packet. This tests sensitivity on
    # fixed inputs only. The abrupt jump is never a dynamics training example.
    o=example()
    crops=images(o.workspace,o.wrist)
    req=ControlV2(o.history,o.previous,crops[1],crops[0],0,0,0,
                  np.asarray([.47,-.105,.013,0.,-10/22,-1.],np.float32))
    w,s,h=sample(enrollment()[0][0],'lift')
    views=images(s,w)
    held=ControlV2(h,h[-1],views[2],views[1],1,1,1,np.asarray(DEST,np.float32))
    with TemporaryDirectory(prefix='carry22-base-') as tmp,client() as actor:
        dest=Path(tmp)
        orig=isolated_broker(dest)(assemble(dest,opening.folder('arrival')))
        shifts=[]
        try:
            for dx,pitch in ((0,0),(-2,0),(2,0),(0,-4),(0,4)):
                actor.extra=(dx,pitch)
                for p,px in ((req,wrist_points(o.wrist)),(held,wrist_points(w))):
                    raw,_=actor.predict(p,px,'P1')
                    a,e,z,_=orig.predict(p,px)
                    if p.stage==0 or (dx,pitch)==(0,0):
                        check(np.array_equal(raw[:152],np.r_[a.flatten(),e.flatten(),z]),'Baseline mismatch')
                shifts.append(raw[:7].astype(float))
        finally:
            orig.close()
    differences=[float(abs(shifts[k+1]-shifts[k]).max()) for k in (1,3)]
    check(min(differences)>1.e-6, 'Dormant goal')
    return dict(exact_zero_change=True,delta_x_command_rad=differences[0],delta_pitch_command_rad=differences[1])


if __name__=='__main__':
    print(compare())
