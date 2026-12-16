"""Bounded interruption record. One pre-proposal charge, no synthesized state or replacement."""
from dataclasses import asdict
import inspect
import time
import sys
from training.revision_v22.registry import Source,envelope
from . import collect as c,ledger,close_ledger
from .common import *

RECORD=REPORT/'interruption.json'
LOG=BASE/'logs/first-start.log'
KEY='68f029d3075d19ccf0f4091748e5059f32f4887aecc8359463cc992bbc4b0063'


def register():
    plan=c.ready()
    folder=STORE/KEY
    check(plan[0]['slot']==KEY and [p for p in STORE.iterdir() if p.is_dir()]==[folder]
          and not RECORD.exists() and not BLIND.exists() and
          not list((BASE/'signed-sources'/CYCLE).glob('*.json')),'Unrecognized recovery')
    files={'start-workspace.png','start-wrist.png','issued.bin','readback.bin','started.json'}
    check(set(x.name for x in folder.iterdir())==files and
          all((folder/name).stat().st_size==0 for name in ['issued.bin','readback.bin'])
          and "NameError: name 'PickupV2' is not defined" in LOG.read_text(errors='replace'),
          'Recovery requires an empty command history')
    start=load(folder/'started.json')
    check(start['slot']==KEY and start['authority']==digest(MOTION),'Wrong charge')
    from . import resume
    check(inspect.getsource(c.execute)==inspect.getsource(resume.execute) and
          inspect.getsource(c.acquire)==inspect.getsource(resume.acquire),'Different motor implementation')
    publish(RECORD,dict(slot=KEY,authority=digest(MOTION),created=time.time_ns(),
        original=hashes([folder/x for x in files]),log=digest(LOG),charged=True,replaced=False,
        cause='Missing PickupV2 import. No pose history was persisted and no forecast or action was issued.',
        remedy='Bind the missing class. Preserve all 41 unused assignments and the original models, thresholds and actuator path. No retry.',
        comparison='The first forecast of group 0 is absent. All its pairs are unsupported for the original contrast. Retain them with zero positive credit. A separate descriptive sensitivity uses its first available real forecast, never replacing a missing goal.',
        sources=hashes([HERE/x for x in ['resume.py','close_ledger.py','interruption.py','tests/test_recovery.py']])))
    publish(folder/'interruption.json',dict(record=digest(RECORD),calls=0,writes=0))
    publish(folder/'seal.json',{f.name:digest(f) for f in folder.iterdir() if f.is_file()})
    b=ledger.open_book(CYCLE,c.history())
    row=Source(KEY,'interrupted',start['started_ns'],time.time_ns(),digest(folder/'seal.json'),
              (digest(folder/'start-workspace.png'),),(ledger.sketch(folder/'start-workspace.png'),))
    stamp=time.time_ns()
    sig=ledger.private().sign(envelope('source',b.plan,b.head,stamp,(row,)))
    b.ingest(row,stamp,sig)
    publish(BASE/'signed-sources'/CYCLE/'00000.json',dict(source=asdict(row),stamp=stamp,signature=sig.hex()))
    verify_recovery()


def verify_recovery():
    note=load(RECORD)
    check(digest(MOTION)==note['authority'] and note['slot']==KEY and note['charged'] and not note['replaced']
        and note['log']==digest(LOG) and load(STORE/KEY/'interruption.json')['record']==digest(RECORD),'Lost charge')
    verify(ROOT,note['sources'])
    verify(ROOT,note['original'])
    verify(STORE/KEY,load(STORE/KEY/'seal.json'))
    check(not (STORE/KEY/'command.json').exists(),'Synthetic replacement prohibited')


def close():
    verify_recovery()
    plan=c.ready()
    if not ledger.locked(CYCLE).exists():
        close_ledger.Extended(CYCLE,PLAN,plan,load(MOTION)['identity'],STORE,c.history()).finish()
    b=ledger.authorize(CYCLE,c.history(),use='screen')
    check(len(b.sources)==len(plan)==42 and {k for k,v in b.sources.items() if v.state=='interrupted'}=={KEY},
          'Lost or additional interruption')
    table={}
    for r in plan:
        k=r['slot']
        f=STORE/k
        check(c.consumed(f,r,digest(MOTION)) and b.sources[k].payload==digest(f/'seal.json'),'Missing start')
        table[k]={x.name:digest(x) for x in sorted(f.glob('forecast-*.json'))}
        check(('forecast-0.json' in table[k])==(k!=KEY),'Prediction or loss missing')
    publish(BLIND,dict(rows=table,authority=digest(MOTION),head=b.head,closed=time.time_ns(),
                       interruption=digest(RECORD)))
    print('CLOSED',len(table),flush=True)


if __name__=='__main__':{'register':register,'close':close}[sys.argv[1]]()
