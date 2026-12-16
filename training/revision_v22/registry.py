"""Trusted-host cohort receipts. Keys stay with the allocator, outside the model worker.

The source store is read-only to learners. They receive typed tensors through a
separate process, never an allocator key, a receipt object or a scoring label.
"""
from dataclasses import dataclass,asdict
from types import MappingProxyType
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.exceptions import InvalidSignature
from .contracts import check,serial,digest

USES={
    'fit':('demo_fit','actor_rollin_fit','judge_fit','handoff_fit','A_fit','B_old_fit',
           'B_new_fit','route_fit','repair_fit'),
    'calibrate':('judge_cal','handoff_cal','route_cal'),
    'screen':('actor_valid','actor_qualify','judge_challenge','handoff_challenge',
              'opportunity_dev','intervention_test','A_valid','A_access','B_old_valid',
              'B_new_valid','route_challenge'),
    'monitor':('monitor',),'select':('SELECT',),'verify':('VERIFY',),
    'audit':('alternative_audit',),'confirm':('confirm',)
}
ROLES=frozenset(r for names in USES.values() for r in names)
LANES=frozenset(('actor','hand','judge','pickup','placement','route','pair','monitor'))
LANE={
    **{r:'actor' for r in ('demo_fit','actor_rollin_fit','actor_valid','actor_qualify')},
    **{r:'hand' for r in ROLES if r.startswith('handoff_')},
    **{r:'judge' for r in ROLES if r.startswith('judge_')},
    **{r:'pickup' for r in ROLES if r.startswith('A_')},
    **{r:'placement' for r in ROLES if r.startswith('B_')},
    **{r:'route' for r in ROLES if r.startswith('route_') or r in ('intervention_test','opportunity_dev')},
    **{r:'pair' for r in ('SELECT','VERIFY','alternative_audit','confirm')},
    'monitor':'monitor'
}


def sha(v):
    return type(v) is str and len(v)==64 and all(c in '0123456789abcdef' for c in v)


@dataclass(frozen=True,slots=True)
class Allocation:
    slot:str
    parent:str
    role:str
    lane:str
    cycle:str
    bundle:str
    preparation:str

    def __post_init__(self):
        check(all(sha(x) for x in (self.slot,self.parent,self.bundle,self.preparation)) and
              self.role in ROLES and self.lane in LANES and bool(self.cycle),'Invalid allocation')
        check((self.role=='repair_fit' and self.lane in ('actor','pickup','placement','route')) or
              LANE.get(self.role)==self.lane,'Cross-pool authorization')


@dataclass(frozen=True,slots=True)
class Source:
    slot:str
    state:str
    begun:int
    finished:int
    payload:str
    views:tuple
    sketches:tuple

    def __post_init__(self):
        check(sha(self.slot) and self.state in ('complete','abstain','abort','interrupted') and
              type(self.begun) is int and type(self.finished) is int and
              0<self.begun<self.finished and sha(self.payload),'Invalid receipt')
        check(type(self.views) is tuple and type(self.sketches) is tuple and
              len(self.views)==len(self.sketches) and all(map(sha,self.views)) and
              all(type(v) is int and 0<=v<2**64 for v in self.sketches)
              and (self.views or self.state=='interrupted'),'Missing sensor identity')


def envelope(kind,plan,previous,stamp,items):
    return serial(dict(schema='rw22-v1',kind=kind,plan=plan,parent=previous,
                       issued=stamp,rows=[asdict(x) for x in items]))


def authenticate(key,signature,message):
    check(type(key) is bytes and len(key)==32 and type(signature) is bytes,'Bad authority')
    try:
        Ed25519PublicKey.from_public_bytes(key).verify(signature,message)
    except InvalidSignature:
        raise ValueError('Untrusted source') from None
    return digest(message+signature)


class Registry:
    """Trust anchor and signed head are pinned by the consuming plan, never by the batch."""
    def __init__(self,public_key,plan,previous,stamp,allocations,signature,*,prior=()):
        check(sha(plan) and sha(previous) and type(stamp) is int and stamp>0 and
              type(allocations) is tuple and allocations and all(type(r) is Allocation for r in allocations),
              'Unregistered allocation')
        self.root=authenticate(public_key,signature,envelope('allocation',plan,previous,stamp,allocations))
        self.key=public_key
        self.previous=previous
        self.plan=plan
        self.stamp=stamp
        self.slots=MappingProxyType({r.slot:r for r in allocations})
        self.parents={}
        self.resets={}
        self.views={}
        self.sketches=[]
        self.payloads=set()
        self.sources={}
        self.head=self.root
        self.last=stamp
        self.locked=False
        self.review=set()
        reserved=set()
        expected='0'*64
        for book in prior:
            check(type(book) is Registry and book.locked and book.key==public_key
                  and book.previous==expected and book.last<stamp,
                  'Unsealed or untrusted history')
            expected=book.head
            check(not reserved.intersection(book.slots),'Duplicate prior registry')
            reserved.update(book.slots)
            self.views.update(book.views)
            self.payloads.update(book.payloads)
            self.sketches.extend((x,book.slots[r.slot].parent) for r in book.sources.values()
                                 for x in r.sketches)
        past=[a for book in prior for a in book.slots.values()]
        check(previous==expected,'History bypass')
        check(len(allocations)==len(self.slots) and not reserved.intersection(self.slots),
              'Replay allocation')
        old_parents={r.parent for r in past}
        old_resets={r.preparation for r in past}
        for a in allocations:
            group=(a.cycle,a.role,a.lane)
            check(a.parent not in old_parents and a.preparation not in old_resets and
                  self.parents.setdefault(a.parent,group)==group and
                  self.resets.setdefault(a.preparation,a.parent)==a.parent,'Sibling or reset leakage')

    def ingest(self,row,stamp,signature):
        check(type(row) is Source and row.slot in self.slots and row.slot not in self.sources and
              not self.locked and type(stamp) is int and self.stamp<row.begun<row.finished<stamp
              and self.last<stamp and row.payload not in self.payloads,'Missing, repeated or noncausal source')
        head=authenticate(self.key,signature,envelope('source',self.plan,self.head,stamp,(row,)))
        parent=self.slots[row.slot].parent
        check(all(self.views.get(v,parent)==parent for v in row.views),'Reused image under a new parent')
        for sketch in row.sketches:
            for other,origin in self.sketches:
                if origin!=parent and (other^sketch).bit_count()<=2:
                    self.review.add(tuple(sorted((parent,origin))))
            self.sketches.append((sketch,parent))
        self.views.update({v:parent for v in row.views})
        self.sources[row.slot]=row
        self.payloads.add(row.payload)
        self.head=head
        self.last=stamp

    def clear_distinct(self,stamp,signature):
        """A separate, signed pre-use inspection can clear only the complete flagged set.

        Pixel-identical repeats never reach here. Their ingestion is refused.
        No decision can move a parent, discard a start or alter recorded scores.
        """
        check(not self.locked and self.review and self.sources.keys()==self.slots.keys()
              and type(stamp) is int and stamp>self.last,'Incomplete review')
        message=serial(dict(schema='rw22-v1',kind='distinct',plan=self.plan,parent=self.head,
                            issued=stamp,pairs=sorted(self.review)))
        self.head=authenticate(self.key,signature,message)
        self.last=stamp
        self.review.clear()

    def freeze(self,pinned_head):
        check(not self.locked and not self.review and self.head==pinned_head and self.sources.keys()==self.slots.keys(),
              'Incomplete or unpinned cohort')
        self.sources=MappingProxyType(self.sources)
        self.views=MappingProxyType(self.views)
        self.payloads=frozenset(self.payloads)
        self.locked=True

    def authorize(self,role,use,lane,slots,*,cycle,expected):
        check(self.locked and self.head==expected and not self.review and role in USES.get(use,()),
              'Unreviewed duplicate or unauthorized use')
        required={k for k,a in self.slots.items() if (a.role,a.lane,a.cycle)==(role,lane,cycle)}
        check(required and required==set(slots) and len(required)==len(slots),
              'Incomplete denominator or mixed partitions')
        return tuple(self.sources[k] for k in slots)
