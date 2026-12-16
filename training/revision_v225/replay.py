"""Exact legacy P1 actor replay against the independent setter and readback records."""
import numpy as np
from training.revision_v2.handoff import arrival
from training.revision_v2.replay import camera,unpack
from training.revision_v2.sensors import images,pickup_frame
from training.revision_v21 import executor,instrument
from training.revision_v21.journal import consumed
from training.revision_v22.clearance_replay import written
from training.revision_v22.contracts import check,load,digest
from . import practice as t


def verify_trial(f,row,actor,authority=t.AUTH):
    check(consumed(f,row,digest(authority)),'Missing or substituted start')
    m=unpack(f/'motion.npz')
    info=load(f/'outcome.json')
    cmd=load(f/'command.json')
    u=written(f,m)
    crops=unpack(f/'images.npz')['crops']
    check(info['actor']==actor.identity==load(authority)['actor'] and info['role']==row['role']
          and info['bundle']==load(authority)['bundle'] and row['arm']==info['arm']=='P1'
          and cmd['goal']==row['goal'] and info['source']==cmd['source']=='actor'
          and not info['assistance'] and not info['engineered_control'] and len(u)==info['ticks']
          and np.array_equal(m['initial'][-1],m['q'][0]),'Different motion source')
    for name,tick in info['boundaries'].items():
        ws,wr=[camera(f/(name+'-'+key+'.png')) for key in ('workspace','wrist')]
        check(tick in m['frames'] and np.array_equal(images(ws,wr),crops[np.searchsorted(m['frames'],tick)]),
              'Exposure mismatch')
        if name=='start':
            pos,axis=pickup_frame(ws,wr,m['q'][0])
            check(tick==0 and np.array_equal(pos,cmd['local']['tab_xyz']) and
                  np.array_equal(axis,cmd['local']['tab_axis']),'Different grasp localization')
        if name=='arrival':check(arrival(wr,m['q'][tick])==info['arrived'],'Different handoff')
    log=np.fromfile(f/'motor.bin',executor.LOG)
    stage=None
    for (p,pixel,applied),r in zip(instrument.packets(f,m,info,cmd,crops),log,strict=True):
        if stage!=p.stage:
            check((stage,p.stage) in ((None,0),(0,1),(1,2)),'Unexpected invocation')
            stage,count=p.stage,0
            if stage==2:check(info['arrived'] is True and p.tick==info['boundaries']['arrival'],'Invalid entry')
        raw,key=actor.predict(p,pixel,'P1')
        check(key==r['sha'].tobytes().hex() and np.array_equal(raw,r['raw']) and p.stage==r['stage'],
              'Isolated P1 diverged')
        target,code,why,count,override=executor.guarded(p.q[-1],raw,stage,'P1',count)
        check(not override and not r['override'] and np.array_equal(target,r['target'])
              and why==r['reason'] and applied==(code!=2 and count<5)
              and (not applied or np.array_equal(target,u[p.tick])),'Different issued target')
    hold=int((m['stage']==3).sum())
    check((info['status']=='withdrawn' and hold==45 and np.all(u[-45:]==u[-46]))
          or (info['status']!='withdrawn' and hold==0),'Incorrect settlement')
    return dict(slot=f.name,seal=digest(f/'seal.json'),calls=len(log),written=len(u),status=info['status'],
                grasp=int((m['stage']==0).sum()),carry=int((m['stage']==1).sum()),
                place=int((m['stage']==2).sum()),hold=hold,invoked=bool(np.any(log['stage']==2)))


def run(full=False):
    """Read only already signed payloads. Do not compute or disclose task labels."""
    import time
    from .common import REPORT,BASE,AUTH,STORE,CYCLE,ROSTER,serial,publish
    from training.revision_v21.recovery import host_available
    cache=BASE/'reproduction'
    rows=t.jobs()
    schedule={x['slot']:x for x in rows}
    if full:check(ROSTER.exists(),'Open study')
    registry=t.ledger.open_book(CYCLE,t.history())
    with t.motor() as actor:
        for i in range(len(rows)):
            f=BASE/'signed-sources'/CYCLE/f'{i:05d}.json'
            while not f.exists():
                if full:raise ValueError('Missing record')
                time.sleep(4)
            item=load(f)
            t.ledger.ingest(registry,item)
            k=item['source']['slot']
            source=STORE/k
            out=cache/(k+'.json')
            if full or not out.exists():
                if not full and host_available()<6000:
                    print('Paused before replay',flush=True)
                    return
                rec=verify_trial(source,schedule[k],actor)
                check(rec['seal']==registry.sources[k].payload,'Unbound source')
                if full:check(serial(rec)==out.read_bytes(),'Changed actor or receipt')
                else:publish(out,rec)
            check(load(out)['seal']==registry.sources[k].payload,'Changed recording')
            print('REPLAY',i+1,len(rows),flush=True)
    while not ROSTER.exists():time.sleep(4)
    lock=load(ROSTER)
    b=t.book()
    check(b.head==lock['head'] and lock['authority']==digest(AUTH),'Unsealed roles')
    records=[load(cache/(x['slot']+'.json')) for x in rows]
    check(len(records)==154 and all(x['seal']==b.sources[x['slot']].payload for x in records),'Lost assignment')
    proof=dict(roster=digest(ROSTER),rows=records,writes=sum(x['written'] for x in records),
               calls=sum(x['calls'] for x in records))
    path=REPORT/'practice-replay.json'
    if full:check(serial(proof)==path.read_bytes(),'Coverage changed')
    else:publish(path,proof)


if __name__=='__main__':
    import sys
    run('--full' in sys.argv)
