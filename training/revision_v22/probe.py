"""Read-only exact motor comparison on a training prefix. Never sends a command."""
import numpy as np
from training.revision_v2.replay import camera
from .contracts import Observation22, digest, serial, check
from .roles import fit_sources
from .isolation import isolated


def example():
    folder,_,_,_=fit_sources()[0]
    with np.load(folder/'motion.npz',allow_pickle=False) as data:
        return Observation22(camera(folder/'start-workspace.png'), camera(folder/'start-wrist.png'),
                             data['initial'],data['rest'],0,0)


if __name__=='__main__':
    with isolated() as c:
        o=example()
        d=c.begin(o)
        print(d,flush=True)
        raw=c.decode(digest(serial(d)))
        print(raw[:8],raw[64:67])
