"""Independent audit of actual controller replay on recorded measurements."""
import numpy as np
from training.revision_v2.contracts import ControlV2, PickupV2, DEST
from training.revision_v2.control_data import align, grasp_goal
from training.revision_v2.features import wrist_points
from training.revision_v2.replay import camera,unpack
from training.revision_v2.sensors import pickup_frame
from training.revision_v21.executor import LOG
from .response import BASE, AUTH, jobs, client
from .contracts import check,digest,load,verify,REPORT,publish_once


def replay(folder,broker,extra):
    verify(folder,load(folder/'seal.json'))
    m=unpack(folder/'motion.npz')
    images=unpack(folder/'images.npz')['crops']
    command=load(folder/'command.json')
    xyz,axis=pickup_frame(camera(folder/'start-workspace.png'),camera(folder/'start-wrist.png'),m['q'][0])
    g=grasp_goal(dict(tab_xyz=xyz,tab_axis=axis),PickupV2(*command['goal']))
    records=np.fromfile(folder/'motor.bin',dtype=LOG)
    broker.extra=extra
    for stage,boundary in enumerate(('start','lift')):
        if stage not in m['stage']:break
        lo,hi,ids,age,history,previous=align(m,stage)
        goal=g if stage==0 else np.array(DEST,np.float32)
        px=wrist_points(camera(folder/(boundary+'-wrist.png')))
        for i,t in enumerate(range(lo,hi)):
            a,b=((0,1),(1,2))[stage]
            p=ControlV2(history[i],previous[i],images[ids[i],b],images[ids[i],a],t,int(t-age[i]),stage,goal)
            values,key=broker.predict(p,px,'P1')
            r=records[t]
            check(key==r['sha'].tobytes().hex() and np.array_equal(values,r['raw']),
                  'Non-reproducible motion')
    return dict(commands=len(m['targets']),carry=int((m['stage']==1).sum()),seal=digest(folder/'seal.json'))


def audit():
    # Deterministic one per intervention per layout. Every other write is
    # independently covered by the full bounded-command and readback audit.
    rows=jobs()
    selected={}
    for r in rows:
        selected.setdefault((r['layout'],tuple(r['extra'])),r)
    results={}
    with client() as broker:
        for r in reversed(list(selected.values())):
            result=replay(BASE/r['slot'],broker,r['extra'])
            results[r['slot']]=result
            print(r['slot'],result['commands'],result['carry'],flush=True)
    publish_once(REPORT/'carry-response-replay.json',dict(authority=digest(AUTH),traces=results,
        ticks=sum(x['commands'] for x in results.values()),carry=sum(x['carry'] for x in results.values())))


if __name__=='__main__':
    audit()
