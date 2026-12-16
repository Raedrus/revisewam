"""Offline implementation of §8.2 with two prediction times on one charged start.

The trusted host pins each returned digest outside the journal, before actuating.
The sensor service authenticates an observation window against a preceding lock.
No weights, simulator, motor, raw sensor packets or repair choice are accessible.
"""
from dataclasses import asdict,dataclass
from pathlib import Path
from contextlib import contextmanager
import fcntl
import time
import os
import numpy as np

from training.revision_v21.forks import durable
from training.revision_v21.monitor import representation
from .contracts import ROOT,HERE,digest,serial,check,load
from .registry import Registry,authenticate,sha
from .monitor import CHANNELS,unit
from .monitor_lock import new_monitor
from .alarm_round import AlarmRound
from .sensor_panel import SensorCompetition

VERSION='rw22/staged-monitor/1'


def implementation():
    files=[HERE/(s+'.py') for s in ('staged_monitor','alarm_round','monitor_lock','monitor','registry')]
    files.extend(ROOT/'training/revision_v21'/(s+'.py') for s in ('monitor','forks'))
    return digest(serial([digest(f) for f in files]))


@dataclass(frozen=True,slots=True)
class Pickup:
    packet:str
    source_end:int
    transport:float
    hold:tuple

    def __post_init__(self):
        check(sha(self.packet) and type(self.source_end) is int and unit(self.transport)
              and type(self.hold) is tuple and len(self.hold)>1 and all(map(unit,self.hold))
              and abs(sum(self.hold)-1)<1e-7,'Invalid pickup forecast')


@dataclass(frozen=True,slots=True)
class Arrival:
    start:int
    end:int
    evidence:str
    transport:bool|None
    hold:int|None
    admitted:bool

    def __post_init__(self):
        check(type(self.transport) in (bool,type(None)) and type(self.admitted) is bool
              and (self.hold is None or type(self.hold) is int and self.hold>=0 and self.transport is True)
              and (not self.admitted or self.hold is not None),'Unsupported arrival')


@dataclass(frozen=True,slots=True)
class Placement:
    packet:str
    response:float
    nested:float
    execution:float

    def __post_init__(self):
        check(sha(self.packet) and all(map(unit,(self.response,self.nested,self.execution))),
              'Invalid placement forecast')


@dataclass(frozen=True,slots=True)
class Outcome:
    start:int
    end:int
    evidence:str
    response:bool|None
    execution:bool|None

    def __post_init__(self):
        check(all(type(x) in (bool,type(None)) for x in (self.response,self.execution)),
              'Invalid sensor feedback')


STEPS=(Pickup,Arrival,Placement,Outcome)


def message(root,pin,reading):
    check(sha(root) and sha(pin) and type(reading) in (Arrival,Outcome),'Unknown witness')
    return serial([VERSION,root,pin,type(reading).__name__,asdict(reading)])


def signals(seq):
    """Missing consequences suspend their own channels. A skipped PLACE has no forecast."""
    initial,arrival=seq[:2]
    loss=lambda p,z:None if z is None else (p-float(z))**2
    forecast=None
    if arrival.hold is not None:
        check(arrival.hold<len(initial.hold),'Hold outside issued support')
        forecast=.5*sum((v-float(i==arrival.hold))**2 for i,v in enumerate(initial.hold))
    response=extra=execution=None
    if arrival.admitted:
        place,y=seq[2:]
        response=loss(place.response,y.response)
        if y.response is not None:extra=representation(place.response,place.nested,y.response)
        execution=loss(place.execution,y.execution)
    else:check(len(seq)==2,'Outcome without admission')
    result=dict(transport=loss(initial.transport,arrival.transport),forecast=forecast,
                response=response,representation=extra,execution=execution)
    result['availability']=float(None in result.values())
    check(set(result)==set(CHANNELS) and all(v is None or unit(v) for v in result.values()),
          'Unbounded evidence')
    return result


def update(detector,parent,observations,head,observed):
    """The same six-channel recurrence as Monitor, with separately timed observations."""
    scores={}
    means={}
    for k in CHANNELS:
        v=[x[k] for x in observations]
        means[k]=None if None in v else float(np.mean(v))
        if means[k] is None:detector.suspended.add(k)
        if k in detector.suspended:
            scores[k]=None
            continue
        theta=detector.reference[k]
        detector.wealth[k]=(1+detector.wealth[k])*(1+detector.grid*(means[k]-theta)/theta)
        scores[k]=float(detector.wealth[k].mean())
    ranking=sorted((k for k in CHANNELS if scores[k] is not None),key=lambda k:(-scores[k],k))
    crossing=[k for k in ranking if scores[k]>=detector.threshold]
    item=dict(previous=detector.previous,block=parent,last=observed,observations=head,
              means=means,statistics=scores,ranking=ranking,crossing=crossing,suspended=sorted(detector.suspended),
              conditional_arl_floor=detector.threshold/len(CHANNELS) if detector.nulls and not detector.suspended else None)
    detector.previous=digest(serial(item))
    detector.alarmed=bool(crossing)
    detector.logs.append(item)


class StagedMonitor:
    def __init__(self,folder,root):
        self.folder=Path(folder)
        self.root=root
        self._spec()

    def _spec(self):
        path=self.folder/'plan.json'
        check(sha(self.root) and not path.is_symlink() and digest(path)==self.root,'Unpinned monitor')
        spec=load(path)
        check(spec['schema']==VERSION and spec['code']==implementation(),'Version mismatch')
        return spec

    @classmethod
    def begin(cls,folder,allocations,*,allocator,allocation_root,sensor_key,sensor_program,model,
              schedule,segment,reference,threshold,conditional_nulls,spent):
        check(type(allocations) is Registry and not allocations.sources and not allocations.locked and
              allocations.key==allocator and allocations.root==allocation_root and sha(sensor_program)
              and type(sensor_key) is bytes and len(sensor_key)==32 and sensor_key!=allocator and
              type(spent) is tuple and len(set(spent))==len(spent) and all(map(sha,spent)),
              'Invalid monitoring authority')
        schedule=tuple((g,tuple(ids)) for g,ids in schedule)
        spec=dict(schema=VERSION,code=implementation(),model=model,reference=reference,
                  threshold=threshold,schedule=schedule,nulls=conditional_nulls,segment=segment,spent=spent,
                  allocator=allocator.hex(),sensor_key=sensor_key.hex(),sensor_program=sensor_program,
                  allocation=allocation_root,start=time.time_ns())
        new_monitor(spec)
        keys={k for _,ids in schedule for k in ids}
        check(keys==set(allocations.slots) and not keys.intersection(g for g,_ in schedule)
              and allocations.stamp<spec['start'],'Wrong opportunity schedule')
        for g,ids in schedule:
            for k in ids:
                a=allocations.slots[k]
                check((a.parent,a.bundle,a.cycle,a.role,a.lane)==(g,model,segment,'monitor','monitor'),
                      'Different study or parent')
        path=Path(folder)
        path.mkdir(parents=True,exist_ok=False)
        durable(path/'plan.json',spec)
        return cls(path,digest(path/'plan.json'))

    @contextmanager
    def _lock(self):
        with (self.folder/'writer.lock').open('a') as file:
            fcntl.flock(file,fcntl.LOCK_EX)
            yield

    def _read(self,pin,append=None):
        spec=self._spec()
        detector=new_monitor(spec)
        keys=set(spec['spent'])
        for g,ids in detector.schedule:keys.update([g,*ids])
        charged=0
        head=self.root
        last=spec['start']
        pending=[]
        parent_rows=[]
        files=sorted(self.folder.glob('*.record'))
        for i in range(len(files)+int(append is not None)):
            check(not detector.alarmed and len(detector.logs)<len(detector.schedule),'Closed segment')
            group,slots=detector.schedule[len(detector.logs)]
            slot=slots[len(parent_rows)]
            path=self.folder/f'{i:08d}.record'
            kind=STEPS[len(pending)]
            if i<len(files):
                check(files[i]==path and not path.is_symlink(),'Reordered records')
                record=load(path)
                check(path.read_bytes()==serial(record),'Noncanonical record')
            else:
                check(head==pin,'Stale record')
                value,sig=append
                check(type(value) is kind and type(sig) is bytes,'Incorrect forecast origin or witness')
                record=dict(parent=head,when=time.time_ns(),slot=slot,kind=kind.__name__,
                            data=asdict(value),signature=sig.hex(),nonce=os.urandom(32).hex())
            now=record['when']
            check(type(now) is int and now>last and record['slot']==slot and record['parent']==head
                  and record['kind']==kind.__name__ and sha(record['nonce']),'Stage or timing mismatch')
            data=record['data']
            if kind is Pickup:data=dict(data,hold=tuple(data['hold']))
            value=kind(**data)
            if kind in (Arrival,Outcome):
                authenticate(bytes.fromhex(spec['sensor_key']),bytes.fromhex(record['signature']),
                             message(self.root,head,value))
                check(type(value.start) is type(value.end) is int and last<value.start<=value.end<now
                      and sha(value.evidence) and value.evidence not in keys,'Unusable sensor evidence')
                if kind is Arrival and value.hold is not None:
                    check(value.hold<len(pending[0].hold),'Invalid hold')
                keys.add(value.evidence)
            else:
                check(not record['signature'],'Witness in a forecast')
                if kind is Pickup:
                    check(last<value.source_end<now and value.packet not in keys,'Old or repeated observation')
                    keys.add(value.packet)
                    charged+=1
                else:
                    check(value.packet==pending[1].evidence,'Placement needs this arrival')
            pending.append(value)
            head=digest(serial(record))
            last=now
            if kind is Outcome or (kind is Arrival and not value.admitted):
                parent_rows.append(signals(pending))
                pending=[]
                if len(parent_rows)==len(slots):
                    update(detector,group,parent_rows,head,value.end)
                    parent_rows=[]
            if i==len(files):
                durable(path,record)
                check(digest(path)==head,'Uncommitted forecast')
                return head
        check(head==pin,'Unpinned or truncated journal')
        closed=detector.alarmed or len(detector.logs)==len(detector.schedule)
        return dict(head=pin,charged=charged,pending=bool(pending),blocks=len(detector.logs),
                    next_stage=None if closed else STEPS[len(pending)].__name__,
                    exhausted=len(detector.logs)==len(detector.schedule),suspended=sorted(detector.suspended),
                    alarm=detector.alarmed,decision=None,history=detector.logs,spent=sorted(keys))

    def record(self,pin,value,signature=b''):
        with self._lock():return self._read(pin,(value,signature))

    def inspect(self,pin):
        with self._lock():return self._read(pin)


class StagedAlarmRound(AlarmRound):
    """Reuse the existing competing-repair contract, including one exclusive claim."""
    def __init__(self,path,store,trust,monitor_root,monitor_folder):
        SensorCompetition.__init__(self,path,store,trust)
        self.monitor=StagedMonitor(monitor_folder,monitor_root)
        self.claim=self.monitor.folder/'comparison.json'
