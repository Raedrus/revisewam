"""Read-only verification of the independent 32-start grip-distribution follow-up."""
import json,argparse,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from handoff.check_v22_release import verify
from handoff.check_v225 import source_book
from training.revision_v225b.common import (ROOT,AUTH,BUNDLE,REGISTER,PLAN,REPORT,RESULT,LOCK,SCORE,
    CYCLE,SCHEDULE,MEMORY,STORE,check,digest,load,serial)
from training.revision_v225b import build,execute,readout,media,port
from training.revision_v225 import packets,live,stream
from training.revision_v21.journal import consumed


def validate(full=False):
    cfg=load(PLAN)
    check(not any(cfg[k] for k in ('seating_fit','privileged','promotion','confirmation')),'Wrong scope')
    a,w,u,b,m,g=map(load,(AUTH,BUNDLE,REGISTER,LOCK,RESULT,SCORE))
    v=load(REPORT/'verification-note.json')
    for rec in (a,u,v):verify(ROOT,rec['sources'],full)
    check(a['plan']==digest(PLAN) and a['rows']==digest(serial(load(SCHEDULE)['rows'])) and
          a['created']<w['created']<u['created'] and v['created']<u['created']
          and w['scope']==digest(AUTH) and w['parent']==digest(port.port.BUNDLE) and
          not w['qualified'] and not w['promoted'],'Tuning or substitution')
    history=execute.history()
    book=source_book(CYCLE,history,SCHEDULE,PLAN)
    records=load(readout.PROOF)
    check(len(book.parents)==4 and len(book.sources)==len(records['records'])==32
          and b['authority']==digest(REGISTER) and b['head']==book.head and records['lock']==digest(LOCK)
          and u['created']<min(x.begun for x in book.sources.values()) and
          max(x.finished for x in book.sources.values())<b['time']<m['created']<g['created']
          and g['sensor']==digest(RESULT) and g['no_training'],'Time or count error')
    readout.verify_results()
    for r,assignment,grade in zip(records['records'],load(SCHEDULE)['rows'],g['rows'],strict=True):
        slot=r['slot']
        check(slot==grade['slot']==assignment['slot'] and r['seal']==book.sources[slot].payload
            and r['blind']==b['rows'][slot] and 'goal' not in assignment
            and all(r[k]==assignment[k] for k in ('draw','layout','arm'))
            and r['first']['model']==digest(BUNDLE) and grade['scored']==(r['status']=='withdrawn')
            and (grade['scored'] or not grade['seated']),'Unmatched execution')
        if r['choice'] is not None:
            d=r['first']
            check(d['selected']==live.port_pick(d) and d['intent']==r['choice'] and
                 r['entries'][0][2]==d['goal']==d['details']['intent'][d['selected']],'Substituted command')
            values=[]
            for x,z in zip(d['details']['grasp'],d['details']['route'],strict=True):
                c=x['comparison']
                p=np.array(c['distribution'])
                q=np.array(c['payoffs'])
                t=np.array(x['survival'])
                check(c['arm']==r['arm'] and p.shape==(7,28) and (p>=0).all() and
                      np.allclose(p.sum(1),1.) and (np.sum(p>0,axis=1)==4).all()
                      and np.allclose(t*(p@q),c['values']['matched'],atol=1.e-6)
                      and np.allclose(t*(np.roll(p,1,axis=0)@q),c['values']['swapped'],atol=1.e-6)
                      and x['scores']['world']==c['values']['parent'],'Counterfactual mismatch')
                values.append(np.array(c['values'][r['arm']])*z['preference'][0])
            check(np.allclose(np.mean(values,0),d['scores'][:7],atol=1.e-6),'Value drift')
        if full:check(consumed(STORE/slot,assignment,digest(REGISTER)),'Missing raw execution')
        r.update(grade)
    check(g['arms']==readout.table(records['records'],['seated','scored','release','sensor'])
          and g['comparisons']==readout.compare(records['records'],'seated'),'Changed grade')
    film=load(media.MANIFEST)
    check(film['sha']==digest(media.VIDEO) and film['proof']==digest(readout.PROOF)
          and film['independent']==digest(SCORE) and sum(x['frames'] for x in film['chapters'])==film['frames']
          and [x['slot'] for x in film['chapters']]==[x['slot'] for x,_ in media.selected(media.cases())]
          and media.TABLE.read_bytes()==media.table(media.cases()),'Changed presentation')
    if full:
        from training.revision_v225b.verify_grade import verify as verify_grades
        verify_grades()
        bank,report=build.assemble()
        check(packets.equal(bank,packets.read(MEMORY)) and report==w['inspection'],'Rebuilt bank differs')
    summary=dict(n=len(book.sources),calls=m['calls'],applied=m['applied'],active=m['active'],
            physical={k:x['seated'] for k,x in g['arms'].items()},release_gate=m['release_screen'],
            incremental=m['incremental_screen'],promotion=False)
    if (REPORT/'verification.json').exists():
        note=load(REPORT/'verification.json')
        check(note['summary']==summary,'Changed report')
        verify(ROOT,note['artifacts'],full)
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--full',action='store_true')
    print(json.dumps(validate(p.parse_args().full),sort_keys=True))
