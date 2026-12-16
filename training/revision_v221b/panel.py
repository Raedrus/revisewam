"""Offline C1 adapter. Lock the actual forecasts and choices before scoring.

No motor, model loader, experiment authorizer or environment access is provided.
The caller must authenticate sensor provenance independently. Hashes establish
internal consistency, not the physical truth of any supplied sensor packet.
"""
from dataclasses import dataclass,asdict,replace
from training.revision_v22.contracts import PANEL,check,digest,serial,load,publish
from training.revision_v22.decision import Option,choose
from training.revision_v22.registry import sha
from training.revision_v22.forks import Competition,Score

OPTIONS=tuple(Option('GRASP',u) for u in PANEL)


@dataclass(frozen=True,slots=True)
class Forecast:
    slot:str
    model:str
    observation:str
    issued:int
    values:tuple
    reasons:tuple

    def record(self):
        check(all(map(sha,(self.slot,self.model,self.observation))) and type(self.issued) is int
              and self.issued>0 and type(self.values) is type(self.reasons) is tuple
              and all(v is None or type(v) is float for v in self.values),'Unbound forecast')
        index,action=choose(OPTIONS,self.values,self.reasons)
        target=None if index is None else [PANEL[index].x,PANEL[index].z]
        return dict(**asdict(self),action=action,goal=target)


@dataclass(frozen=True,slots=True)
class Observation:
    slot:str
    choice:str
    observed:int
    goal:tuple|None
    receipt:str
    sensor_y:bool|None


def allocation(c,root,role,lease):
    check(type(c) is Competition and role in ('SELECT','VERIFY') and
          c.manifest(root)['study']=='C1','Only fixed-actor competition is permitted')
    path=c.path/(role+'-charged.json')
    check(digest(path)==lease,'Lost charge')
    data=load(path)
    check(data['parent']==root and not (c.path/'rollback.json').exists()
          and not (c.path/(role+'-result.json')).exists(),'Closed comparison')
    return [Score(**x) for x in data['rows']]


def lock(c,root,role,lease,predictions):
    rows=allocation(c,root,role,lease)
    records={}
    for row,p in zip(rows,predictions,strict=True):
        check(type(p) is Forecast and p.slot==row.slot and p.model==row.model,
              'Different model, slot or order')
        records[p.slot]=p.record()
    path=c.path/(role+'-options.json')
    publish(path,dict(lease=lease,records=records,menu=[[u.x,u.z] for u in PANEL]))
    return digest(path)


def submit(c,root,role,lease,proof,feedback,*,selection=None):
    rows=allocation(c,root,role,lease)
    path=c.path/(role+'-options.json')
    check(digest(path)==proof and load(path)['lease']==lease,'Options changed')
    data=load(path)
    check(data['menu']==[[u.x,u.z] for u in PANEL] and set(data['records'])=={x.slot for x in rows},
          'Changed action set')
    spent=set()
    if role=='VERIFY':
        check(replay(c,root,'SELECT',selection)!='KEEP','Invalid SELECT evidence')
        prior=load(c.path/'SELECT-feedback.json')
        check(prior['choices']==digest(c.path/'SELECT-options.json') and
              prior['lease']==digest(c.path/'SELECT-charged.json'),'Lost prior evidence')
        spent.update(x['receipt'] for x in prior['observations'])
    graded=[]
    observed=[]
    for row,y in zip(rows,feedback,strict=True):
        p=data['records'][row.slot]
        proposal=Forecast(p['slot'],p['model'],p['observation'],p['issued'],tuple(p['values']),tuple(p['reasons']))
        check(p['model']==row.model and p['slot']==row.slot and serial(p)==serial(proposal.record()),
              'Forecast could not be reproduced')
        check(type(y) is Observation and y.slot==row.slot and y.choice==digest(serial(p)) and
              type(y.observed) is int and y.observed>p['issued'] and sha(y.receipt)
              and y.receipt not in spent and type(y.sensor_y) in (bool,type(None)),'Invalid feedback')
        if p['goal'] is None:
            check(y.goal is None and y.sensor_y is False,'Abstentions must be charged failures')
        else:
            check(type(y.goal) is tuple and tuple(p['goal'])==y.goal,'Different executed intent')
        spent.add(y.receipt)
        graded.append(replace(row,sensor_y=y.sensor_y))
        observed.append(asdict(y))
    receipt=c.path/(role+'-feedback.json')
    publish(receipt,dict(lease=lease,choices=proof,observations=observed))
    return c.submit(root,role,lease,graded),digest(receipt)


def replay(c,root,role,receipt):
    """Recompute the chain through the paired competition from externally retained digests."""
    check(type(c) is Competition and role in ('SELECT','VERIFY'),'Unknown comparison')
    path=c.path/(role+'-feedback.json')
    check(digest(path)==receipt,'Feedback changed')
    a=load(path)
    check(a['choices']==digest(c.path/(role+'-options.json')) and
          a['lease']==digest(c.path/(role+'-charged.json')),'Broken prediction chain')
    options=load(c.path/(role+'-options.json'))
    check(options['lease']==a['lease'] and options['menu']==[[u.x,u.z] for u in PANEL],
          'Wrong option set')
    rows=load(c.path/(role+'-result.json'))['rows']
    for row,y in zip(rows,a['observations'],strict=True):
        p=options['records'][row['slot']]
        check(y['slot']==row['slot']==p['slot'] and row['model']==p['model']
              and p['goal']==y['goal'] and y['choice']==digest(serial(p))
              and y['sensor_y'] is row['sensor_y'] and p['issued']<y['observed'],'Detached outcome')
    return c.replay(c.manifest(root),role)
