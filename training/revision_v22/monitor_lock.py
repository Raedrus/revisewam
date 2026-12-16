"""Causal, durable single-origin forecast locks for the six-channel monitor.

One issue per opportunity, before *any* scored consequence. A later observation
must be forecast under a distinct allocation, never backdated to this record.
A crossing closes this segment and identifies no winning repair.
"""
from contextlib import contextmanager
from dataclasses import asdict,dataclass
import fcntl
from pathlib import Path
import os
import time
from training.revision_v21.forks import durable
from .contracts import HERE,digest,check,serial,load
from .monitor import Monitor,Forecast,Response,discrepancy
from .registry import Registry,authenticate,sha

SCHEMA='rw22/monitor-lock/1'


@dataclass(frozen=True,slots=True)
class Estimate:
    transport:float
    hold:tuple
    response:float
    nested:float
    execution:float


@dataclass(frozen=True,slots=True)
class Reading:
    """Sensor service only. Evidence identifies the immutable source packet."""
    start:int
    end:int
    evidence:str
    transport:bool|None
    hold:int|None
    response:bool|None
    execution:bool|None

    def __post_init__(self):
        check(type(self.start) is type(self.end) is int and 0<self.start<=self.end and sha(self.evidence),
              'Invalid observation window')


def message(root,issue,reading):
    check(sha(root) and sha(issue) and type(reading) is Reading,'Malformed sensor evidence')
    return serial([SCHEMA,'sensors',root,issue,asdict(reading)])


def new_monitor(spec):
    return Monitor(spec['model'],spec['reference'],spec['threshold'],spec['schedule'],
          conditional_nulls=spec['nulls'],segment=spec['segment'],spent=spec['spent'])


def code():
    return {k:digest(HERE/(k+'.py')) for k in ('monitor','monitor_lock','registry')}


class LockedMonitor:
    """Trusted host. The caller pins the returned head outside the journal at each step."""
    def __init__(self,folder,root):
        self.folder=Path(folder)
        self.root=root
        self._spec()

    def _spec(self):
        meta=self.folder/'plan.json'
        check(sha(self.root) and not meta.is_symlink() and digest(meta)==self.root,'Unpinned plan')
        spec=load(meta)
        check(spec['schema']==SCHEMA and spec['code']==code(),'Changed monitoring code')
        return spec

    @classmethod
    def begin(cls,folder,allocations,*,allocator,allocation_root,sensor_key,sensor_program,model,
              schedule,segment,reference,threshold,conditional_nulls,spent):
        check(type(allocations) is Registry and not allocations.sources and not allocations.locked and
              allocations.root==allocation_root and allocations.key==allocator and
              type(sensor_key) is bytes and len(sensor_key)==32 and sensor_key!=allocator and
              sha(sensor_program) and type(spent) is tuple and len(set(spent))==len(spent)
              and all(map(sha,spent)),'Invalid monitoring authority')
        schedule=tuple((p,tuple(slots)) for p,slots in schedule)
        ids={k for _,slots in schedule for k in slots}
        check(ids==set(allocations.slots) and not ids.intersection(p for p,_ in schedule),
              'Wrong parent or incomplete monitoring allocation')
        for group,slots in schedule:
            for k in slots:
                a=allocations.slots[k]
                check((a.parent,a.cycle,a.bundle,a.role,a.lane)==
                      (group,segment,model,'monitor','monitor'),'Scope drift')
        spec=dict(schema=SCHEMA,code=code(),model=model,segment=segment,reference=reference,
             schedule=schedule,nulls=conditional_nulls,threshold=threshold,spent=spent,
             root=allocation_root,plan=allocations.plan,prior=allocations.previous,
             allocator=allocator.hex(),sensor_key=sensor_key.hex(),sensor_program=sensor_program,
             start=time.time_ns())
        check(allocations.stamp<spec['start'],'Allocation from the future')
        new_monitor(spec)
        folder=Path(folder)
        folder.mkdir(parents=True,exist_ok=False)
        durable(folder/'plan.json',spec)
        return cls(folder,digest(folder/'plan.json'))

    @contextmanager
    def _lock(self):
        with (self.folder/'writer.lock').open('a') as handle:
            fcntl.flock(handle,fcntl.LOCK_EX)
            yield

    def _record(self,seq):return self.folder/f'{seq:08d}.record'

    def _reconstruct(self,pin):
        spec=self._spec()
        monitor=new_monitor(spec)
        head=self.root
        index=0
        outstanding=None
        block=[]
        used=set(spec['spent'])
        stamp=spec['start']
        for i,path in enumerate(sorted(self.folder.glob('*.record'))):
            check(path==self._record(i) and not path.is_symlink() and not monitor.alarmed
                  and index<len(monitor.schedule),'Unregistered or post-alarm record')
            item=load(path)
            check(path.read_bytes()==serial(item) and item['parent']==head and item['sequence']==i and
                  type(item['when']) is int and item['when']>stamp,'Journal truncation or reordering')
            parent,slots=monitor.schedule[index]
            now=slots[len(block)]
            if i%2==0:
                check(item['kind']=='issue' and sha(item['packet']) and item['packet'] not in used and sha(item['nonce']),
                      'No issued prediction')
                f=Forecast(**dict(item['prediction'],hold=tuple(item['prediction']['hold'])))
                check(f.slot==now and f.model==monitor.model and f.issued==item['when'] and
                      type(f.source_end) is int and stamp<f.source_end<f.issued,'Retrospective forecast')
                used.add(item['packet'])
                outstanding=f
            else:
                check(item['kind']=='observation' and outstanding is not None,'Consequence without forecast')
                y=Reading(**item['reading'])
                authenticate(bytes.fromhex(spec['sensor_key']),bytes.fromhex(item['signature']),
                             message(self.root,head,y))
                check(y.evidence not in used and stamp<y.start<=y.end<item['when'],'Unusable response')
                used.add(y.evidence)
                response=Response(digest(serial(asdict(outstanding))),y.end,y.transport,y.hold,y.response,y.execution)
                discrepancy(outstanding,response)
                block.append((outstanding,response))
                outstanding=None
                if len(block)==len(slots):
                    monitor.observe(parent,block)
                    index+=1
                    block=[]
            stamp=item['when']
            head=digest(path)
        check(head==pin,'Unpinned or truncated evidence log')
        return monitor,index,block,outstanding,used,stamp

    def issue(self,pin,source_end,source_packet,prediction):
        with self._lock():
            monitor,index,block,pending,seen,last=self._reconstruct(pin)
            check(pending is None and not monitor.alarmed and index<len(monitor.schedule) and
                  type(prediction) is Estimate and sha(source_packet) and type(source_end) is int and
                  source_end>last and source_packet not in seen,'Unscheduled or repeated forecast')
            counter=sum(len(v) for _,v in monitor.schedule[:index])+len(block)
            slot=monitor.schedule[index][1][len(block)]
            t=time.time_ns()
            f=Forecast(slot,monitor.model,source_end,t,**asdict(prediction))
            item=dict(kind='issue',sequence=2*counter,parent=pin,when=t,nonce=os.urandom(32).hex(),
                      packet=source_packet,prediction=asdict(f))
            path=self._record(item['sequence'])
            durable(path,item)
            return digest(path)

    def observe(self,pin,reading,signature):
        with self._lock():
            monitor,index,block,f,used,stamp=self._reconstruct(pin)
            check(f is not None and type(reading) is Reading,'No pending consequence')
            spec=self._spec()
            authenticate(bytes.fromhex(spec['sensor_key']),signature,message(self.root,pin,reading))
            now=time.time_ns()
            check(stamp<reading.start<=reading.end<now and reading.evidence not in used,'Future or reused response')
            y=Response(digest(serial(asdict(f))),reading.end,reading.transport,reading.hold,
                       reading.response,reading.execution)
            discrepancy(f,y)
            i=sum(len(v) for _,v in monitor.schedule[:index])+len(block)
            path=self._record(2*i+1)
            record=dict(kind='observation',sequence=2*i+1,parent=pin,when=now,
                        reading=asdict(reading),signature=signature.hex())
            durable(path,record)
            return digest(path)

    def inspect(self,pin):
        with self._lock():
            monitor,index,block,pending,seen,_=self._reconstruct(pin)
            charged=sum(len(v) for _,v in monitor.schedule[:index])+len(block)+int(pending is not None)
            return dict(head=pin,charged=charged,pending=pending is not None,blocks=index,
                        exhausted=index==len(monitor.schedule),suspended=sorted(monitor.suspended),
                        alarm=monitor.alarmed,decision=None,history=monitor.logs,
                        spent=sorted(seen|monitor.seen|{p for p,_ in monitor.schedule}|
                                     {k for _,slots in monitor.schedule for k in slots}))
