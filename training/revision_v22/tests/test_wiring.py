from types import SimpleNamespace
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch
import pytest
from training.revision_v22.contracts import Observation22, PANEL, digest, serial
from training.revision_v22.controller import bounded, pack, unpack, WiringWAM
from training.revision_v22.decision import choose, Option
from training.revision_v22.journal import verify_choice, Journal, read
from sim.revisewam_v22.readback import apply


def start():
    rgb=np.zeros((960,1280,3),np.uint8)
    return Observation22(rgb,rgb,np.zeros((5,9),np.float32),np.zeros(9,np.float32),0,0)


def test_sensor_wire():
    o=start()
    assert unpack(pack(o),None).key()==o.key()
    with pytest.raises(TypeError):
        Observation22(o.workspace,o.wrist,o.history,o.previous,0,0,stage=0)
    for suffix in (b'0', b'IO', b'passed', b'clearance', b'jitter'):
        with pytest.raises(ValueError):
            unpack(pack(o)+suffix,None)
    nextobs=Observation22(o.workspace,o.wrist,o.history,o.previous,1,0)
    nextobs.follows(o,o.previous)
    with pytest.raises(ValueError):
        nextobs.follows(o,o.previous+1)
    with pytest.raises(ValueError):
        unpack(pack(nextobs),None)


@pytest.mark.parametrize('field',('pick','intent','height','goal','axis','packet'))
def test_substitutions(monkeypatch,field):
    o=start()
    monkeypatch.setattr('training.revision_v22.journal.pickup_frame',lambda *a:(np.zeros(3),np.array([1.,0.])))
    row=dict(panel=[[a.x,a.z] for a in PANEL],packet=o.key(),tick=0,exposure=0,pick=3,
             options=['GRASP']*7+['CARRY','PLACE'],rejected=[None]*7+['veto']*2,
             intent=[12,17],axis=[1.,0.],center=[0.]*3,result='GRASP',
             scores=[.1,.1,.1,.9,.2,.1,.1,None,None],
             goal=np.array([.012,0,.017,0,2/22,1],np.float32).tolist())
    verify_choice(o,row)
    if field=='height':
        row['intent'][1]=13
    elif field=='intent':
        row[field][0]=0
    elif field in ('axis','goal'):
        row[field][0]+=.001
    else:
        row[field]=0
    with pytest.raises(ValueError):
        verify_choice(o,row)


def test_dispatch():
    options=[Option('PLACE'),Option('CARRY',resume=True)]
    assert choose(options,[.6,.5],[None,None])==(0,'PLACE')
    assert choose(options,[.5,.6],[None,None])==(1,'CARRY')
    assert choose(options,[None,None],['bad']*2)==(None,'ABSTAIN')
    assert choose(options,[.6,.5],[None,None],terminal=True)==(None,'STOP')
    with pytest.raises(ValueError):
        choose(options,[.6,.5],['veto',None])
    w=WiringWAM.__new__(WiringWAM)
    w.reset()
    with pytest.raises(ValueError):
        w.decode('0'*64)


def test_receipts(tmp_path):
    path=tmp_path/'journal'
    j=Journal(path,'anchor')
    j.append('decision',0,dict(index=1))
    j.append('proposal',0,dict(values=[1.0]))
    j.close()
    assert len(read(path,'anchor',j.head))==2
    with pytest.raises(FileExistsError):
        Journal(path,'anchor')
    path.write_bytes(path.read_bytes().replace(b'1.0',b'1.1'))
    with pytest.raises(ValueError):
        read(path,'anchor',j.head)


@pytest.mark.parametrize('fault', ('ok','target','readback','missing','repeat','ticks'))
def test_final_actuator(fault):
    t=np.arange(9,dtype=np.float32)
    v=SimpleNamespace()
    v.set_dof_position_targets=lambda x,idx:setattr(v,'buffer',x.clone())
    v.get_dof_position_targets=lambda:v.buffer+int(fault=='readback')
    sim=SimpleNamespace(step=lambda:None)
    def step(u):
        for _ in range(0 if fault=='missing' else (2 if fault=='repeat' else 1)):
            v.set_dof_position_targets(torch.tensor(u)[None]+int(fault=='target'),None)
        for _ in range(4-int(fault=='ticks')):
            sim.step()
        return u*.1
    env=SimpleNamespace(scene=SimpleNamespace(robot=SimpleNamespace(root_physx_view=v),sim=sim),step=step)
    log=[]
    if fault=='ok':
        assert np.array_equal(apply(env,t,lambda *x:log.append(x)),t*.1)
        assert [x[0] for x in log]==['setter','response']
    else:
        with pytest.raises(ValueError):
            apply(env,t,lambda *x:log.append(x))
