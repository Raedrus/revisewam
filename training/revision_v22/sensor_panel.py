"""Signed sensor-only adapter for full-task SELECT and VERIFY.

This module does not collect evidence, fit a controller or confer live authority.
The recorder, independent command replay service and isolated scoring service
have separate signing roles. An externally graded result has no input port.
"""
from contextlib import contextmanager
from dataclasses import dataclass,asdict,replace
import fcntl
import numpy as np
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from training.revision_v21.forks import durable
from .contracts import check,serial,digest,load,HERE
from .events import reduce_events,Scope,Invocation,SKILLS
from .forks import Competition,Score
from .registry import sha,authenticate,Registry
from . import reviewer

VERSION='rw22/sensor-panel/1'
USES={'SELECT':'select','VERIFY':'verify'}


def fingerprint(tag,obj):
    return digest(serial([VERSION,tag,obj]))


@dataclass(frozen=True,slots=True)
class Authority:
    allocator:str
    replay:str
    scorer:str
    reviewer:str
    action_budget:str
    replay_program:str
    history:str

    def __post_init__(self):
        check(all(map(sha,asdict(self).values())) and len({self.allocator,self.replay,self.scorer})==3,
              'Distinct recorder, command replay and sensor adjudicator required')

    @property
    def key(self):
        version=[digest(HERE/(k+'.py')) for k in ('sensor_panel','events','reviewer','registry','forks')]
        return fingerprint('authority',[asdict(self),version])


@dataclass(frozen=True,slots=True)
class Trace:
    """Immutable wire bytes. Joints, applied targets and readbacks use little-endian float32."""
    slot:str
    turns:tuple
    termination:str
    measurements:bytes
    requested:bytes
    applied:bytes
    before:bytes
    settled:bytes
    journal:str

    def __post_init__(self):
        check(sha(self.slot) and sha(self.journal) and type(self.turns) is tuple and
              all(type(t) is Invocation and type(t.start) is type(t.end) is int and
                  (t.handoff is None or type(t.handoff) is bool) for t in self.turns),'Invocation schema')
        check(all(type(v) is bytes for v in (self.measurements,self.requested,self.applied,self.before,self.settled)),
              'Only sensor bytes allowed')
        check(len(self.requested)%36==0 and len(self.measurements)==len(self.requested)+36 and
              self.requested==self.applied,'Missing or substituted actuator acknowledgement')
        check(self.termination in ('withdrawn','abort','abstain','expired','stop') and
              len(self.before)==(int(np.prod(reviewer.SHAPE))//2) and
              len(self.settled) in (0,len(self.before)) and
              (self.termination!='withdrawn' or len(self.settled)==len(self.before)),
              'Invalid or additional frames')
        check(self.termination!='withdrawn' or (self.turns and self.turns[-1].skill=='PLACE' and
              self.turns[-1].exit=='finish' and len(self.applied)//36==self.turns[-1].end+45),
              'Unsettled completion')

    @property
    def payload(self):
        return fingerprint('sensor-execution',[self.slot,self.journal,self.termination,
                [asdict(t) for t in self.turns],
                [digest(v) for v in (self.measurements,self.requested,self.applied,self.before,self.settled)]])

    @property
    def state(self):
        if self.termination=='abstain':return 'abstain'
        if self.termination in ('abort','expired'):return 'abort'
        return 'complete'


@dataclass(frozen=True,slots=True)
class Attested:
    trace:Trace
    signature:bytes


def trace_statement(trust,scope,slot,trace):
    """Only an independent caller that verified command ownership can sign this statement."""
    check(type(slot) is Score and slot.sensor_y is None and trace.slot==slot.slot and
          slot.authority==trust.key and sha(scope),'Unregistered execution')
    return serial([VERSION,'unassisted-model-replay',trust.replay_program,scope,asdict(slot),trace.payload])


def adjudicate(trust,scope,slot,source,packet,read):
    check(source.slot==slot.slot,'Wrong trial')
    if source.state=='interrupted':
        check(packet is None,'Cannot complete an interrupted lease')
        return None,dict(slot=slot.slot,reason='interrupted',payload=source.payload)
    check(type(packet) is Attested and type(packet.trace) is Trace,'No caller-supplied outcomes')
    t=packet.trace
    check(source.payload==t.payload and source.state==t.state and digest(t.before) in source.views,
          'Unregistered sensor data')
    authenticate(bytes.fromhex(trust.replay),packet.signature,trace_statement(trust,scope,slot,t))
    q=np.frombuffer(t.measurements,'<f4').reshape(-1,9)
    targets=np.frombuffer(t.applied,'<f4').reshape(-1,9)
    args=Scope(SKILLS,True),t.turns,q,targets,t.termination
    events=reduce_events(*args)
    # Preserve a raw visual decision whenever a settled packet exists. The event
    # reducer masks it for credit and seat supervision when opening/clearance fails.
    review=None
    if t.settled:
        payload=t.before+t.settled
        review=read(np.frombuffer(payload,np.uint8).reshape(reviewer.SHAPE))
        check(type(review) is reviewer.Review and review.instrument==trust.reviewer and
              review.pixels==digest(payload) and review.answer in ('s','m','u'),'Unverified reviewer')
        events=reduce_events(*args,visual=review.answer)
    if events.Y.value is True:
        check(review is not None and review.answer=='s' and events.Y.reason=='whole_task' and
              events.O.value is True and events.W.value is True and events.S.value is True,
              'Insufficient task evidence')
    return events.Y.value,dict(slot=t.slot,payload=t.payload,execution=packet.signature.hex(),
                events=events.pack(),review=None if review is None else asdict(review))


def schedule(root,role,lease,cycle):
    check(role in USES and sha(root) and sha(lease) and sha(cycle),'Incorrect competition role')
    return fingerprint('schedule',[root,role,lease,cycle])


def inventory(book):
    """The allocation service signs the final inventory outside the scoring process."""
    check(type(book) is Registry and book.locked and not book.review,'Unsealed source history')
    return dict(schema=VERSION,kind='paired-inventory',plan=book.plan,head=book.head,
                previous=book.previous,allocation=book.root,
                slots=[asdict(book.slots[k]) for k in sorted(book.slots)],
                sources=[asdict(book.sources[k]) for k in sorted(book.sources)])


def checked_sources(trust,scope,book,head,cycle,role,slots,signature):
    check(type(trust) is Authority and type(book) is Registry and role in USES and
          book.key.hex()==trust.allocator and sha(head) and book.plan==scope,'Wrong authority')
    authenticate(bytes.fromhex(trust.allocator),signature,serial(inventory(book)))
    if role=='SELECT':
        check(book.previous==trust.history,'Detached pre-selection source history')
    required=tuple(x.slot for x in slots)
    check(set(required)==set(book.slots) and len(set(required))==len(required),'Incomplete allocation')
    out=book.authorize(role,USES[role],'pair',required,cycle=cycle,expected=head)
    for row in slots:
        a=book.slots[row.slot]
        check(row.sensor_y is None and row.role==role and row.authority==trust.key and
              (a.parent,a.bundle,a.preparation)==(row.group,row.model,row.match),'Different reset or model')
    return out


class SensorCompetition(Competition):
    """Fail closed on direct scores and on absent or altered signed sensor receipts."""
    def __init__(self,path,store,trust):
        check(type(trust) is Authority,'Trust root required')
        self.trust=trust
        super().__init__(path,store)

    def start(self,**kwargs):
        check(kwargs['authority']==self.trust.key and reviewer.verify_reviewer()==self.trust.reviewer,
              'Incompatible adjudicator')
        return super().start(**kwargs)

    def submit(self,*args,**kwargs):
        raise ValueError('A signed sensor cohort is required')

    def _sensor_lock(self,role):
        check(role in USES,'Unknown competition panel')
        return self.path/(role+'-sensors.json')

    @contextmanager
    def _exclusive(self):
        with (self.path/'adjudicator.lock').open('a') as handle:
            fcntl.flock(handle,fcntl.LOCK_EX)
            yield

    def _check(self,root,role):
        lease=self.path/(role+'-charged.json')
        raw=load(self._sensor_lock(role))
        signature=bytes.fromhex(raw.pop('signature'))
        authenticate(bytes.fromhex(self.trust.scorer),signature,serial(raw))
        recorded=raw['registry']
        authenticate(bytes.fromhex(self.trust.allocator),bytes.fromhex(raw['recorder']),serial(recorded))
        check((recorded['plan'],recorded['head'],recorded['previous'])==
              (raw['scope'],raw['head'],raw['previous']),'Inventory no longer matches')
        rows=load(self.path/(role+'-result.json'))['rows']
        check(raw['schema']==VERSION and raw['authority']==self.trust.key and
              raw['scope']==schedule(root,role,digest(lease),raw['cycle']) and
              raw['rows']==rows and len(raw['proofs'])==len(rows) and sha(raw['head']),
              'Detached independent adjudication')
        if role=='VERIFY':
            check(raw['previous']==load(self._sensor_lock('SELECT'))['head'],'Detached verification cohort')
        return raw

    def replay(self,m,role):
        check(m['authority']==self.trust.key and reviewer.verify_reviewer()==self.trust.reviewer,
              'Role or sensor implementation changed')
        self._check(digest(self.path/'parent.json'),role)
        return super().replay(m,role)

    def submit_sensor_panel(self,root,role,lease,cycle,book,head,signature,packets,signer):
        """packets is an ordered stream. No untrusted callback may generate reviewer decisions."""
        with self._exclusive():
            path=self._sensor_lock(role)
            check(not path.exists() and isinstance(signer,Ed25519PrivateKey) and
                  signer.public_key().public_bytes_raw().hex()==self.trust.scorer,
                  'Unauthorized or repeated adjudication')
            m=self.manifest(root)
            charge=self.path/(role+'-charged.json')
            check(m['authority']==self.trust.key and digest(charge)==lease and
                  not (self.path/'rollback.json').exists() and load(charge)['parent']==root,
                  'Incorrect or retired charge')
            scope=schedule(root,role,lease,cycle)
            slots=tuple(Score(**v) for v in load(charge)['rows'])
            sources=checked_sources(self.trust,scope,book,head,cycle,role,slots,signature)
            registered=inventory(book)
            if role=='VERIFY':
                self.replay(m,'SELECT')
                check(book.previous==load(self._sensor_lock('SELECT'))['head'],'Verification evidence reuse')
            check(reviewer.verify_reviewer()==self.trust.reviewer,'Changed reviewer')
            check(len({r.match for r in slots})==len({r.group for r in slots}),
                  'Parent preparations were not one-to-one')
            votes=[]
            audits=[]
            with reviewer.clean() as reader:
                for row,source,packet in zip(slots,sources,packets,strict=True):
                    y,proof=adjudicate(self.trust,scope,row,source,packet,reader)
                    votes.append(replace(row,sensor_y=y))
                    audits.append(proof)
            statement=dict(schema=VERSION,scope=scope,authority=self.trust.key,cycle=cycle,head=head,
                    previous=book.previous,registry=registered,recorder=signature.hex(),
                    rows=[asdict(v) for v in votes],proofs=audits)
            durable(path,dict(statement,signature=signer.sign(serial(statement)).hex()))
            return super().submit(root,role,lease,votes)
