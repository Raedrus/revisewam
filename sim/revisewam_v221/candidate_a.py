"""Setup only. A stationary, visible finger obstruction outside the tab corridor."""
from unittest.mock import patch

COLOR=(.075,.355,.66)


def geometry(layout):
    if layout not in ('IO','OI'):raise ValueError('Unregistered layout')
    side=-1 if layout=='IO' else 1
    parts={}
    # Millimetres from the station in XY and from the table in Z.
    for stem,x,width in [('Center',0,6),('Wing',side*25,30)]:
        for name,dy,dz,y,z in [('Post',6,59,-35,36.5),('Bar',16,16,-24,58)]:
            parts['Opportunity'+stem+name]=((width/1000,dy/1000,dz/1000),
                                            ((340+x)/1000,(115+y)/1000,z/1000))
    return parts


def make(layout):
    from sim.revisewam_v2 import preparation as setup
    from sim.rack_scene import fixed_box
    original=setup.add_parts
    def build(scene):
        original(scene)
        for key,(dims,center) in geometry(layout).items():
            fixed_box('/World/Fixture/'+key,dims,center,COLOR)
    with patch.object(setup,'add_parts',build):
        return setup.make(layout)
