"""A visible removable-part intervention, never an instrument or a training environment."""
from unittest.mock import patch


def make(layout,assembly):
    from sim.revisewam_v2.preparation import make as prepare
    from sim import rack_scene as rack
    if layout not in ('IO','OI') or assembly not in ('original','removed'):
        raise ValueError('Unknown diagnostic environment')
    if assembly=='original':
        return prepare(layout)
    fixed=rack.fixed_box
    missing=[]
    def omit(path,size,center,color):
        name=path.rsplit('/',1)[-1]
        if name in ('LipPost','LipLedge'):
            missing.append(name)
            return
        return fixed(path,size,center,color)
    with patch.object(rack,'fixed_box',omit):
        scene=prepare(layout)
    if sorted(missing)!=['LipLedge','LipPost']:
        raise ValueError('Unknown removable assembly')
    return scene
