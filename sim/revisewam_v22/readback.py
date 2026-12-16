"""Actuation audit only. Never provides simulator state to the model."""
from unittest.mock import patch
import numpy as np


def equal_target(expected,actual):
    if expected.shape!=(9,) or actual.shape!=(9,) or expected.dtype!=np.float32 or \
       actual.dtype!=np.float32 or not np.isfinite(actual).all() or not np.array_equal(expected,actual):
        raise ValueError('Actuator target mismatch')


def host(value):
    return value.detach().cpu().numpy().copy()


def apply(env,target,log):
    """Observe the final PhysX setter, backend command buffer and physics step count.

    No contact, payload, pose or grade query. The measured joints are the ordinary
    next policy observation. Drive targets remain in the audit receipt.
    """
    robot=env.scene.robot
    view=robot.root_physx_view
    step=env.scene.sim.step
    write=view.set_dof_position_targets
    writes=[]
    steps=[]
    def tap(*args,**kwargs):
        value=args[0] if args else kwargs['data']
        actual=host(value)[0]
        equal_target(target,actual)
        if writes or steps:
            raise ValueError('Out-of-order actuator call')
        result=write(*args,**kwargs)
        writes.append(actual)
        log('setter',dict(target=actual.tolist()))
        return result
    def advance(*args,**kwargs):
        if len(writes)!=1:
            raise ValueError('Unacknowledged target')
        result=step(*args,**kwargs)
        steps.append(1)
        return result
    with patch.object(view,'set_dof_position_targets',tap), patch.object(env.scene.sim,'step',advance):
        measured=env.step(target)
    if len(writes)!=1 or len(steps)!=4:
        raise ValueError('Unexpected number of writes or physics substeps')
    backend=host(view.get_dof_position_targets())[0]
    log('response',dict(readback=backend.tolist(),q=measured.tolist(),substeps=len(steps)))
    equal_target(target,backend)
    return measured
