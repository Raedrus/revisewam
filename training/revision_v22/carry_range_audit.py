"""Independently replay the sealed motor responses and reduce the registered contrasts."""
from collections import Counter,defaultdict
import time
import sys
import cv2
import numpy as np
import torch
from training.revision_v2.replay import camera,unpack
from training.revision_v2.sensors import pickup_frame,images
from training.revision_v2.policy import models,tensor
from training.revision_v2.features import robot
from training.revision_v2.contracts import DEST
from training.revision_v21 import executor,opening,instrument
from training.revision_v21.journal import consumed
from . import carry_range as t,clearance_replay,response_score
from .motor import CarryGoal
from .contracts import ROOT,HERE,check,load,digest,hashes,verify,publish

LOCK=t.REPORT/'readout.json'


def register():
    t.jobs()
    check(not t.ledger.locked(t.CYCLE).exists() and not t.RESULT.exists(),'Late readout specification')
    publish(LOCK,dict(sources=hashes([t.PLAN,t.AUTH,t.SCHEDULE,HERE/'carry_range_audit.py',
                 HERE/'tests/test_carry_range_audit.py']),time_ns=time.time_ns(),external=False,
                 scope='Full population. Read optical estimates only after signed source closure.'))


@torch.inference_mode()
def same_input(decoder,q,raw,extra,base):
    # CARRY goal offsets enter only decode. Reuse the exact replay-verified belief.
    belief=tensor(raw[88:152].copy())[None]
    pinv=tensor(robot(q)[2])[None]
    goal=tensor(np.array(DEST,np.float32))[None]
    def command(offset):
        decoder.set_goal(*offset)
        return decoder.decode(belief,goal,pinv)[0][0,0,:7].cpu().numpy()
    check(np.array_equal(command(extra),raw[:7]),'Belief or command reconstruction drift')
    origin=command((0.,0.))
    return {name:float(abs(command(t.perturb(base,name))-origin).max()) for name in ('x','pitch')}


def measure(f,m,point,tool):
    w,s=[camera(f/(point+'-'+k+'.png')) for k in ('wrist','workspace')]
    h=m['q'][tool-4:tool+1]
    check(tool>=4 and tool in m['frames'] and m['stage'][tool-1]==int(point=='arrival'),'No fresh exposure')
    return response_score.measure(w,s,h),w,s,h


def replay(r,book,client,decoder,optical):
    f=t.STORE/r['slot']
    check(consumed(f,r,digest(t.AUTH)) and digest(f/'seal.json')==book.sources[f.name].payload,'Seal mismatch')
    m=unpack(f/'motion.npz')
    written=clearance_replay.written(f,m)
    cmd=load(f/'command.json')
    info=load(f/'outcome.json')
    crops=unpack(f/'images.npz')['crops']
    log=np.fromfile(f/'motor.bin',executor.LOG)
    check(info['role']==r['role']=='actor_rollin_fit' and info['actor']==client.identity and
          info['source']==cmd['source']=='actor' and not info['assistance'] and not info['engineered_control']
          and info['arm']=='P1' and cmd['goal']==r['goal'] and not log['override'].any()
          and len(written)==info['ticks'] and np.isin(m['stage'],[0,1]).all()
          and np.array_equal(m['q'][0],m['initial'][-1]),'Untrusted motor execution')
    for point,j in info['boundaries'].items():
        s,w=[camera(f/(point+'-'+k+'.png')) for k in ('workspace','wrist')]
        check(j in m['frames'] and np.array_equal(images(s,w),crops[np.searchsorted(m['frames'],j)]),
              'Exposure drift')
        if point=='start':
            xyz,axis=pickup_frame(s,w,m['q'][0])
            check(j==0 and np.array_equal(xyz,cmd['local']['tab_xyz']) and
                  np.array_equal(axis,cmd['local']['tab_axis']),'Different localization')
    lift=info['boundaries'].get('lift')
    arrival=info['boundaries'].get('arrival')
    status=info['status']
    check((arrival is not None)==(status=='carry_completed') and
          (book.sources[f.name].state=='complete')==(arrival is not None),'Status mismatch')
    row={k:r[k] for k in ('slot','match','group','layout','goal','arm')}
    row.update(seal=digest(f/'seal.json'),status=status,calls=len(log),written=len(written),
         carry=int((m['stage']==1).sum()),clamps=int(((log['reason']&3)>0).sum()),
         lift=None,arrival=None,decision=None,extra=None,command=None,
         lift_ok=bool(lift is not None and executor.lift_ok(m['q'][lift])))
    client.extra=None
    if lift is not None:
        row['lift'],w,s,h=measure(f,m,'lift',lift)
        if row['lift_ok']:
            base=t.reference(w)
            extra=t.perturb(base,r['arm'])
            if extra is None:check(status=='range_stop','Missing bound refusal')
            else:
                check(base==info['base_dx_mm'] and extra==info['requested_extra']
                      and base+extra[0]==info['total_dx_mm'],'Unexpected CARRY request')
                row.update(extra=extra,base=base,total=base+extra[0])
                client.extra=tuple(extra)
    check((client.extra is not None)==bool((log['stage']==1).any()),'Unauthorized CARRY')
    stage=None
    for (p,pixel,applied),record in zip(instrument.packets(f,m,info,cmd,crops),log,strict=True):
        first=p.stage!=stage
        if first:
            check((stage,p.stage) in ((None,0),(0,1)),'Invalid stage transition')
            stage,count=p.stage,0
        raw,key=client.predict(p,pixel,'P1')
        check(key==record['sha'].tobytes().hex() and np.array_equal(raw,record['raw'])
              and stage==record['stage'],'Isolated actor mismatch')
        target,code,why,count,override=executor.guarded(p.q[-1],raw,stage,'P1',count)
        check(not override and record['reason']==why and np.array_equal(target,record['target'])
              and applied==(code!=2 and count<5) and (not applied or np.array_equal(target,written[p.tick])),
              'Guard or actuator mismatch')
        if first and stage==1:
            check(p.tick==lift,'Late intervention')
            row['command']=same_input(decoder,p.q[-1],raw,client.extra,row['base'])
    if arrival is not None:
        row['arrival'],w,s,h=measure(f,m,'arrival',arrival)
        result=optical('arrival',w,s,h)
        row['decision']=result['decision']
        if 'relative' in row['arrival']:
            check(np.array_equal(result['measurement']['parameters'][:6],row['arrival']['relative']),
                  'Optical reconstruction drift')
            if 'relative' in row['lift']:
                row['slip_mm']=float(np.linalg.norm(np.subtract(row['arrival']['relative'][:3],row['lift']['relative'][:3])))
    return row


def admitted(row):
    return row['decision'] is not None and row['decision']['admit'] is True


def paired(groups,axis):
    name=('x','pitch')[axis]
    slopes=[]
    changes=[]
    for d in groups:
        a,b=d['anchor'],d[name]
        if a['command'] and abs(t.perturb(a['base'],name)[axis])>=1:
            changes.append(a['command'][name])
        if not all(r['arrival'] and 'tab' in r['arrival'] for r in (a,b)):continue
        span=b['extra'][axis]-a['extra'][axis]
        if abs(span)<1:continue
        check(a['extra'][1-axis]==b['extra'][1-axis]==0,'Confounded axis')
        values={k:(b['arrival'][k][axis]-a['arrival'][k][axis])/span for k in ('hand','tab')}
        slopes.append(dict(parent=a['group'],layout=a['layout'],match=a['match'],**values))
    n=len(slopes)
    parents=len({x['parent'] for x in slopes})
    layouts=dict(Counter(x['layout'] for x in slopes))
    positive=sum(x['hand']>0 for x in slopes)
    med={k:float(np.median([x[k] for x in slopes])) if n else None for k in ('hand','tab')}
    ok=bool(n>=8 and parents>=5 and len(layouts)==2 and 4*positive>3*n and min(med.values())>.25
            and changes and min(changes)>1.e-6)
    return dict(n=n,parents=parents,layouts=layouts,positive=positive,median=med,pass_axis=ok,
                commands=len(changes),min_command_rad=min(changes,default=None),pairs=slopes)


def cell(rows):
    known=[r for r in rows if r['arrival'] and 'tab' in r['arrival']]
    def med(v):return float(np.median(v)) if v else None
    return dict(n=len(rows),lift=sum(r['lift_ok'] for r in rows),completed=sum(r['arrival'] is not None for r in rows),
        measured=len(known),admitted=sum(map(admitted,rows)),
        limited=sum(r['arm'] in ('x','both') and r['extra'] is not None and r['extra'][0]>-4.5 for r in rows),
        reasons=dict(Counter(r['decision']['reason'] if r['decision'] else r['status'] for r in rows)),
        x_mm=med([r['arrival']['tab'][0]-340. for r in known]),pitch_deg=med([r['arrival']['tab'][1] for r in known]),
        x_request=med([r['extra'][0] for r in rows if r['extra'] is not None]),
        slip_mm=med([r['slip_mm'] for r in rows if 'slip_mm' in r]))


def summarize(records):
    groups=defaultdict(dict)
    for r in records:
        check(r['arm'] not in groups[r['match']],'Duplicate arm')
        groups[r['match']][r['arm']]=r
    check(len(groups)==24 and all(set(d)==set(t.ARMS) and
          len({(r['group'],r['layout'],tuple(r['goal'])) for r in d.values()})==1 for d in groups.values()),
          'Lost paired support')
    axes={k:paired(groups.values(),i) for i,k in enumerate(('x','pitch'))}
    target=[d for d in groups.values() if d['anchor']['goal']==[32,13]]
    check(len(target)==6,'Lost primary matches')
    gains=[d['both']['match'] for d in target if admitted(d['both']) and d['anchor']['decision'] and
           d['anchor']['decision']['admit'] is False and 'tab' in d['anchor']['arrival']]
    wins=[d['both']['layout'] for d in target if admitted(d['both'])]
    delta=len(wins)-sum(admitted(d['anchor']) for d in target)
    reach=len(wins)>=3 and len(set(wins))==2 and delta>=2 and len(gains)>=2
    cells={f'{x}_{z}':{a:cell([r for r in records if r['goal']==[x,z] and r['arm']==a])
                      for a in t.ARMS} for x,z in t.GOALS}
    return dict(cells=cells,axes=axes,primary=dict(gains=gains,layouts=wins,net=delta,reach=reach),
            permits_response_fit=reach and all(s['pass_axis'] for s in axes.values()),
            totals=cell(records),max_abs_total=max((abs(r['total']) for r in records if r['extra']),default=None),
            **{k:sum(r[k] for r in records) for k in ('calls','written','carry','clamps')})


def audit():
    verify(ROOT,load(LOCK)['sources'])
    rows=t.jobs()
    book=t.ledger.authorize(t.CYCLE,t.previous())
    check(load(LOCK)['time_ns']<max(s.finished for s in book.sources.values()),'Readout registered too late')
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    decoder=CarryGoal(models(opening.folder('arrival'))[1])
    records=[]
    with t.response.client() as actor,t.roll.instruments.isolated(
            calibration=load(t.roll.calibrate.RESULT)['radius']) as optical:
        check(actor.identity==load(t.AUTH)['actor'],'Different policy')
        for r in rows:
            records.append(replay(r,book,actor,decoder,optical))
            print('VERIFIED',len(records),flush=True)
    return dict(records=records,summary=summarize(records),authority=digest(t.AUTH),readout=digest(LOCK),
                head=book.head,external=False,promotion=False,confirmation=False,routing=False)


if __name__=='__main__':
    if sys.argv[1:]==['register']:register()
    elif sys.argv[1:]==['audit']:publish(t.RESULT,audit())
    else:raise ValueError('Unknown operation')
