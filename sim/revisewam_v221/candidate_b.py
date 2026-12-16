"""One identical low, visible center stop on each original keyed layout."""
from unittest.mock import patch

COLOR=(.075,.355,.66)


def geometry(layout):
    if layout not in ('IO','OI'):raise ValueError('Unknown layout')
    # Station center (340,115) mm. A narrow cantilever on the positive Y finger lane.
    return {'CenterPost':((.002,.006,.018),(.340,.141,.016)),
            'CenterLedge':((.002,.014,.010),(.340,.137,.030))}


def make(layout):
    from sim.revisewam_v2 import preparation
    from sim.rack_scene import fixed_box
    original=preparation.add_parts
    def build(scene):
        original(scene)
        for key,(dims,center) in geometry(layout).items():
            fixed_box('/World/Fixture/'+key,dims,center,COLOR)
    with patch.object(preparation,'add_parts',build):
        return preparation.make(layout)
