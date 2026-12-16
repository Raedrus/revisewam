"""Original optical adjudication over every actually localized reset."""
from .ledger import *
from .ledger import Recorder as Original


class Extended(Original):
    def finish(self):
        b=self.book
        check(b.slots.keys()==b.sources.keys(),'Incomplete signed population')
        # Near-duplicate adjudication uses the measured reset estimate, never the
        # setup jitter. Exact images under distinct parents already fail ingestion.
        coordinates={}
        for slot,src in b.sources.items():
            f=self.store/slot
            if src.state=='interrupted':
                check(not (f/'command.json').exists() and src.payload==digest(f/'seal.json'),'Interruption mismatch')
                continue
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
            src=last_locked if prior_cycle=='v223-exposure' else prior_locked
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


