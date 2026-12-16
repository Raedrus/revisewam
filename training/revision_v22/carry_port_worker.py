"""Pure CARRY goal proposals on synchronized lift sensors. No action assignment channel."""
from multiprocessing.connection import Connection
from pathlib import Path
import json
import sys
import cv2
import numpy as np
import torch
from training.revision_v2.actors import point_design
from training.revision_v2.features import wrist_points
from training.revision_v2.sensors import tip_pose,finger_gap_m
from training.revision_v2.contracts import check,digest,serial
from training.revision_v21_repair.optics_worker import decode,WIRE
from training.revision_v21_repair.contour import estimate
from . import identified,carry_range_model as model

ARMS=(*model.CONTROLS,'previous')


def validate(config):
    check(set(config)=={'candidate','prior'},'Unexpected field')
    c,p=config['candidate'],config['prior']
    check(set(p)=={'endpoint','support','coefficient','constant','radius'} and
          set(c)=={'original','original_support','radius','endpoint','coefficient','commands',
                   'block','support','constant','delta'} and
          c['original']==p['coefficient'] and c['original_support']==p['support'] and
          c['endpoint']==p['endpoint'] and c['radius']==p['radius'],'Unmatched prior')
    n=len(c['block'])
    check(n==197 and set(c['block'])==set(range(18)) and c['radius']>0,'Missing practice blocks')
    for k,shape in dict(original=(7,2),original_support=(110,4),coefficient=(7,3),
                  commands=(n,2),support=(n,4),block=(n,),constant=(2,),delta=(3,),endpoint=(10,)).items():
        a=np.asarray(c[k])
        check(a.shape==shape and np.isfinite(a).all(),'Invalid weights')
    check(np.asarray(p['constant']).shape==(2,) and np.isfinite(p['constant']).all(),'Invalid prior')


def propose(config,w,s,h):
    c,p=config['candidate'],config['prior']
    if not (.018<=finger_gap_m(h[-1])<=.030 and tip_pose(h[-1])[0][2]>=.110):
        return dict(reason='invalid_lift')
    design=point_design(torch.from_numpy(wrist_points(w))).numpy()[:3].astype(float)
    base=float(design@np.asarray(c['delta']))
    if not np.isfinite(base) or abs(base)>12:return dict(reason='range_stop')
    optic=estimate(w,s,h)
    alternatives={'anchor':dict(extra=[0.,0.])}
    if 'parameters' not in optic:
        alternatives.update({a:dict(reason='unresolved_lift') for a in ARMS if a!='anchor'})
        return dict(base=base,arms=alternatives)
    prior,x=identified.optical_features(w,optic,c['endpoint'])
    for a in model.CONTROLS[1:]:
        alternatives[a]=model.propose(c,prior,x,base,a)
    if np.linalg.norm(np.asarray(p['support'])-x,axis=1).min()>p['radius']:
        alternatives['previous']=dict(reason='outside_support')
    else:
        coeff=np.asarray(p['coefficient'])
        y=prior+np.r_[1.,x]@coeff[:-2]
        alternatives['previous']=dict(extra=identified.goal_request(coeff,y,'both').tolist())
    for name,q in alternatives.items():
        if 'reason' in q:continue
        u=np.asarray(q['extra'],np.float32).astype(float)
        check(u.shape==(2,) and np.isfinite(u).all() and abs(u[0])<=10 and abs(u[1])<=8,'Invalid action')
        if abs(base+u[0])>12:
            check(name=='previous','Candidate violated bound')
            alternatives[name]=dict(reason='range_stop')
        else:alternatives[name]=dict(extra=u.tolist())
    return dict(base=base,arms=alternatives)


def main(fd):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    data=Path('frozen.json').read_bytes()
    config=json.loads(data)
    validate(config)
    pipe=Connection(fd)
    check(not set(sys.modules).intersection({'isaaclab','isaacsim','training.rack_skills',
             'training.revision_v2.demonstrator','training.revision_v2.evaluate','sim.scene'}),'Unsafe import')
    def deny(name,args):
        if name in ('open','os.listdir','os.scandir','os.system','subprocess.Popen') or name.startswith('socket.'):
            raise PermissionError(name)
    sys.addaudithook(deny)
    pipe.send_bytes(digest(data).encode())
    while True:
        packet=pipe.recv_bytes(WIRE)
        if not packet:break
        pipe.send_bytes(serial(propose(config,*decode(packet))))
