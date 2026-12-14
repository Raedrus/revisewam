import json
from training.revision_v2.contracts import serial
from training.revision_v21.events import Event,EventRecord21


def test_gap_history_json_identity():
    e=Event(False,3,"no_opening")
    result=EventRecord21(*([e]*9),"u",0,(4,7))
    assert type(result.dips) is tuple
    packet=result.pack()
    assert json.loads(serial(packet))!=packet
    fixed=dict(packet,dips=list(packet["dips"]))
    assert json.loads(serial(fixed))==fixed and serial(fixed)==serial(packet)
