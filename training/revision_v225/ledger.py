"""Trusted host. Preallocate, record and sign the sensor source before learner access."""
from dataclasses import asdict
import time
import cv2
import numpy as np
from training.revision_v2.replay import camera
from training.revision_v22.contracts import ROOT,check,digest,load,serial,publish
from training.revision_v22.release_ledger import private,locked as prior_locked
from training.revision_v22.registry import LANE,Allocation,Registry,Source,envelope

OUT=ROOT/'outputs/revision-v225-20261215'
REPORT=ROOT/'reports/revision-v225-20261215'


def signed(cycle):return REPORT/(cycle+'-allocation.json')


def locked(cycle):return REPORT/(cycle+'-sources.json')


def allocate(cycle,plan,rows,bundle,prior):
    check(len(prior)>=21 and cycle.startswith("v225-"),"Incomplete history")
    signer=private()
    public=signer.public_key().public_bytes_raw()
    items=tuple(Allocation(r['slot'],r['group'],r['role'],LANE[r['role']],cycle,bundle,digest(serial(r['jitter'])))
                for r in rows)
    parent=prior[-1].head if prior else '0'*64
    now=time.time_ns()
    scope=digest(serial([digest(plan),digest(serial(rows))]))
    sig=signer.sign(envelope('allocation',scope,parent,now,items))
    book=Registry(public,scope,parent,now,items,sig,prior=prior)
    publish(signed(cycle),dict(cycle=cycle,scope=scope,plan=digest(plan),rows=digest(serial(rows)),bundle=bundle,
            public=public.hex(),created=now,signature=sig.hex(),parent=parent,root=book.root,
            allocations=[asdict(a) for a in items]))


def open_book(cycle,prior):
    cfg=load(signed(cycle))
    check(cfg['scope']==digest(serial([cfg['plan'],cfg['rows']])) and cfg['cycle']==cycle,'Allocation drift')
    alloc=tuple(Allocation(**a) for a in cfg['allocations'])
    book=Registry(bytes.fromhex(cfg['public']),cfg['scope'],cfg['parent'],cfg['created'],alloc,
                  bytes.fromhex(cfg['signature']),prior=prior)
    check(book.root==cfg['root'],'Invalid signed allocation')
    return book


def sketch(path):
    crop=camera(path)[260:620,260:620]
    g=cv2.resize(cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY),(9,8),interpolation=cv2.INTER_AREA)
    return int.from_bytes(np.packbits(g[:,1:]>g[:,:-1]).tobytes(),'little')


def ingest(book,record):
    value=dict(record['source'])
    for key in ('views','sketches'):value[key]=tuple(value[key])
    book.ingest(Source(**value),record['stamp'],bytes.fromhex(record['signature']))


class Recorder:
    def __init__(self,cycle,plan,rows,bundle,store,prior=()):
        cfg=load(signed(cycle))
        check(cfg['plan']==digest(plan) and cfg['rows']==digest(serial(rows)) and
              cfg['bundle']==bundle and not locked(cycle).exists(),'Changed assignment or closed ledger')
        self.book=open_book(cycle,prior)
        self.cycle,self.store=cycle,store
        self.folder=OUT/'signed-sources'/cycle
        self.prior=prior
        self.signer=private()
        check(self.signer.public_key().public_bytes_raw()==self.book.key,'Invalid signer')
        self.records=[]
        for path in sorted(self.folder.glob('*.json')):
            item=load(path)
            ingest(self.book,item)
            self.records.append(item)
        # An interrupted write is a charge. Never silently recreate or skip it.
        seen={p.name for p in store.iterdir() if p.is_dir()} if store.exists() else set()
        check(seen==set(self.book.sources),'Unsigned lease or missing source')

    def capture(self,slot,status):
        f=self.store/slot
        start=load(f/'started.json')
        seal=load(f/'seal.json')
        check(seal['started.json']==digest(f/'started.json') and start['slot']==slot,'Source mismatch')
        source=Source(slot,'complete' if status in ('pickup_only','withdrawn') else 'abort',start['started_ns'],
            time.time_ns(),digest(f/'seal.json'),(seal['start-workspace.png'],),(sketch(f/'start-workspace.png'),))
        stamp=time.time_ns()
        sig=self.signer.sign(envelope('source',self.book.plan,self.book.head,stamp,(source,)))
        self.book.ingest(source,stamp,sig)
        record=dict(source=asdict(source),stamp=stamp,signature=sig.hex())
        publish(self.folder/f'{len(self.records):05d}.json',record)
        self.records.append(record)

    def finish(self):
        b=self.book
        check(b.slots.keys()==b.sources.keys(),'Incomplete signed population')
        # Near-duplicate adjudication uses the measured reset estimate, never the
        # setup jitter. Exact images under distinct parents already fail ingestion.
        coordinates={}
        for slot,src in b.sources.items():
            f=self.store/slot
            check(src.payload==digest(f/'seal.json') and
                  load(f/'seal.json')['command.json']==digest(f/'command.json'),'Reset integrity')
            loc=load(f/'command.json')['local']
            axis=loc['tab_axis']
            point=[1000.*float(v) for v in loc['tab_xyz'][:2]]+[float(np.rad2deg(np.arctan2(axis[1],axis[0])))]
            coordinates.setdefault(b.slots[slot].parent,[]).append(point)
        centres={k:np.median(v,axis=0).tolist() for k,v in coordinates.items()}
        history=dict(centres)
        for old in self.prior:
            prior_cycle=next(iter(old.slots.values())).cycle
            from training.revision_v223.ledger import locked as last_locked
            from training.revision_v224.ledger import locked as timescale_locked
            src={'v223-exposure':last_locked,'v224-timescales':timescale_locked}.get(prior_cycle,prior_locked)
            if prior_cycle.startswith('v225-'):src=locked
            history.update(load(src(prior_cycle))['centres'])
        flags=sorted(b.review)
        for a,c in flags:
            diff=np.subtract(history[a],history[c])
            check(np.linalg.norm(diff[:2])>=.3 or abs(diff[2])>=.35,'Ambiguous reset pair')
        resolution=None
        if flags:
            stamp=time.time_ns()
            sig=self.signer.sign(serial(dict(schema='rw22-v1',kind='distinct',plan=b.plan,parent=b.head,
                                            issued=stamp,pairs=flags)))
            b.clear_distinct(stamp,sig)
            resolution=dict(stamp=stamp,signature=sig.hex())
        b.freeze(b.head)
        record=dict(allocation=digest(signed(self.cycle)),head=b.head,records=self.records,
                    centres=centres,pairs=flags,distinct=resolution)
        publish(locked(self.cycle),dict(record,signature=self.signer.sign(serial(record)).hex()))


def authorize(cycle,prior=(),use='screen'):
    b=open_book(cycle,prior)
    info=load(locked(cycle))
    sig=bytes.fromhex(info.pop('signature'))
    from training.revision_v22.registry import authenticate
    authenticate(b.key,sig,serial(info))
    check(info['allocation']==digest(signed(cycle)),'Detached allocation')
    for item in info['records']:ingest(b,item)
    check(sorted(b.review)==list(map(tuple,info['pairs'])),'Changed image evidence')
    if b.review:
        value=info['distinct']
        b.clear_distinct(value['stamp'],bytes.fromhex(value['signature']))
    b.freeze(info['head'])
    return b


def permit(book,role,use,slots):
    cycle=next(iter(book.slots.values())).cycle
    return book.authorize(role,use,LANE[role],tuple(slots),cycle=cycle,expected=book.head)
