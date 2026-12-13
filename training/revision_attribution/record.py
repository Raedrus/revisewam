"""Passive joint taps for GRASP and CARRY. PLACE already has a separate trace."""
import io
from unittest.mock import patch
import numpy as np
from training.fixture_b_zeroshot import scene_runner as engine
from training.revision_qualification.record import traced_branch as original
from .protocol import publish,write,hashes


def traced_branch(runner,job,cmd,start,decision_hash,root):
    folder=root/"audit/transport"/job["branches"][str(cmd)]
    data={}
    def tap(name,fn):
        def wrapped(sense,step,*args,**kwargs):
            q=[sense()[2].copy()]
            targets=[]
            def move(x):
                targets.append(x.copy())
                step(x)
                q.append(sense()[2].copy())
            try:
                return fn(sense,move,*args,**kwargs)
            finally:
                data[name+"_q"]=np.stack(q)
                data[name+"_targets"]=np.asarray(targets)
        return wrapped
    with patch.object(runner,"breakaway",tap("grasp",runner.breakaway)),patch.object(
            engine,"execute_carry",tap("carry",engine.execute_carry)):
        original(runner,job,cmd,start,decision_hash,root)
    f=io.BytesIO()
    np.savez_compressed(f,**data)
    publish(folder/"motion.npz",f.getvalue())
    write(folder/"receipt.json",hashes([folder/"motion.npz"],folder))
