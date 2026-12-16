"""Verify signed assignment, model and outcome lineage without launching the simulator."""
from pathlib import Path
import sys,argparse,json
from collections import Counter
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from handoff.check_v22_release import verify
from training.revision_v225.common import (BASE,REPORT,ROOT,AUTH,PLAN,SCHEDULE,CYCLE,ROSTER,PANEL,
                                           check,load,digest,serial)
from training.revision_v225 import (practice,packets,live,port,stream,ledger,audit,film,recovery,
                                     recovered_score as grading,revision)
from training.revision_v22.registry import LANE

CERT=REPORT/'verification.json'


def source_book(cycle,prior,path,plan):
    rows=load(path)['rows']
    book=ledger.authorize(cycle,prior)
    allocation=load(ledger.signed(cycle))
    check(allocation['plan']==digest(plan) and allocation['rows']==digest(serial(rows)) and
          allocation['created']<min(x.begun for x in book.sources.values()) and
          set(book.slots)=={x['slot'] for x in rows} and len(book.sources)==len(rows),'Lost or changed assignment')
    for x in rows:
        record=book.slots[x['slot']]
        check(record.parent==x['group'] and record.preparation==digest(serial(x['jitter']))
              and record.role==x['role'] and record.lane==LANE.get(x['role'],'pickup')
              and record.bundle==allocation['bundle'],'Role or preparation changed')
    if cycle==CYCLE:
        for role in {x['role'] for x in rows}:
            name='calibrate' if role=='route_cal' else 'screen' if role=='B_old_valid' else 'fit'
            ledger.permit(book,role,name,[x['slot'] for x in rows if x['role']==role])
    elif cycle==stream.FIT:
        book.authorize('repair_fit','fit','pickup',tuple(book.slots),cycle=cycle,expected=book.head)
    else:ledger.permit(book,'intervention_test','screen',tuple(book.slots))
    return book


def practice_check(book,full):
    training=load(packets.FIT_AUTH)
    manifest=load(packets.CHECKPOINT)
    practice_meta=load(AUTH)
    plan=load(packets.FIT_PLAN)
    replay=load(packets.REPLAY)
    for meta in (training,practice_meta):verify(ROOT,meta['sources'],full)
    verify(ROOT,manifest['artifacts'],full)
    check(practice_meta['created']<min(x.begun for x in book.sources.values())
          and max(x.finished for x in book.sources.values())<load(ROSTER)['created']<manifest['created']
          and replay['roster']==digest(ROSTER)==manifest['roster'] and load(ROSTER)['head']==book.head
          and training['plan']==digest(packets.FIT_PLAN) and training['practice']==digest(AUTH)
          and training['created']<load(ROSTER)['created'] and manifest['fit']==digest(packets.FIT_AUTH)
          and not manifest['qualified'] and not manifest['seating'],'Practice boundary violation')
    index={r['slot']:r for r in replay['rows']}
    check(len(index)==len(book.sources)==154 and len(book.parents)==15 and
          sum(x['calls'] for x in index.values())==replay['calls'] and
          sum(x['written'] for x in index.values())==replay['writes'],'Practice count')
    for key,src in book.sources.items():
        check(index[key]['seal']==src.payload and index[key]['written']==sum(index[key][k] for k in
             ('grasp','carry','place','hold')),'Unbound practice')
    for k,n in dict(A_fit=28,B_old_fit=56,B_old_valid=16,route_fit=42,route_cal=12).items():
        bank=load(packets.index(k))
        check(len(bank['rows'])==n and bank['replay']==digest(packets.REPLAY) and
              bank['authority']==digest(packets.FIT_AUTH) and
              (bank['time']>manifest['created'])==(k=='B_old_valid'),'Wrong exposure timing')
        for r in bank['rows']:
            key=r['slot']
            check(r['parent']==book.slots[key].parent and r['role']==book.slots[key].role==k
                  and r['source']==book.sources[key].payload,'Crossed role')
            if full:check(digest(packets.PACKETS/k/(key+'.pt'))==r['sha'],'Altered tensor')
    check(sorted(map(int,manifest['seeds']))==plan['seeds']==[22501,22502,22503],'Changed seed')
    for summary in manifest['seeds'].values():
        check(summary['A']['fit_parents']==4 and summary['A']['parents']==3 and
              sum(summary['A']['support'])==42 and summary['A']['attempts']==28 and
              summary['B']['both']['attempts']==56 and all(not z['seat'] for z in summary['B'].values())
              and manifest['created']>summary['created']>training['created'],'Missing fit')
    return replay


def live_check(book,full):
    d=load(REPORT/'live-design.json')
    models=load(packets.CHECKPOINT)
    liveauth=load(live.AUTHORITY)
    closure=load(live.LOCK)
    bundle=load(port.BUNDLE)
    rec=load(recovery.RECEIPT)
    for meta in (d,rec,liveauth):verify(ROOT,meta['sources'],full)
    verify(ROOT,rec['original'],full)
    verify(ROOT,bundle['files'],full)
    check(d['created']<models['created']<liveauth['created']<min(x.begun for x in book.sources.values())
         and d['plan']==digest(live.PROTOCOL) and d['rows']==digest(serial(load(live.ALLOCATION)['rows']))
         and closure['head']==book.head and closure['authority']==digest(live.AUTHORITY)
         and liveauth['model']==digest(port.BUNDLE)==rec['bundle'] and not bundle['qualified']
         and not bundle['seating_fit'] and not liveauth['promotion'] and not liveauth['confirmation'],
         'Review or model lock drift')
    check({k for k,x in book.sources.items() if x.state=='interrupted'}=={recovery.KEY}
          and rec['charged'] and not rec['replaced'] and rec['calls']==rec['writes']==1
          and book.sources[recovery.KEY].begun<rec['created']<min(v.begun for k,v in
              book.sources.items() if k!=recovery.KEY),'Recovery outside recorded scope')
    proof=load(audit.PROOF)
    sensor=load(live.RESULT)
    ext=load(live.SCORE)
    rows=proof['records']
    check(len(rows)==64 and len(book.parents)==4 and proof['lock']==digest(live.LOCK)
          and sensor['proof']==digest(audit.PROOF) and not sensor['all_decisions_replayed']
          and ext['sensor']==digest(live.RESULT) and ext['no_training'] and
          max(s.finished for s in book.sources.values())<closure['time']<sensor['closed']<ext['created'],
          'Causal ordering or interrupted slot changed')
    for r,case,grade in zip(rows,load(live.ALLOCATION)['rows'],ext['rows'],strict=True):
        key=case['slot']
        check('goal' not in case and r['slot']==grade['slot']==key and
             all(r[k]==case[k] for k in ('draw','layout','arm')) and r['seal']==book.sources[key].payload
             and r['blind']==closure['rows'][key] and r['active']+r['hold']==r['writes']
             and grade['scored']==(r['status']=='withdrawn') and (grade['scored'] or not grade['seated']),
             'Mismatched receipt')
        d=r['first']
        check(d['model']==digest(port.BUNDLE) and d['tick']==0 and d['fresh']
              and d['arm']==('world' if r['arm']=='cold' else r['arm']),'Wrong model or time')
        if d['selected'] is not None:
            j=d['selected']
            check(j==live.port_pick(d) and r['entries'][0]==[0,0 if j<7 else j-6,d['goal']],
                  'Changed first selection')
            if j<7:
                intent=PANEL[j]
                check(d['intent']==r['choice']==[intent.x,intent.z] and d['goal']==d['details']['intent'][j],
                      'Intent mismatch')
                for seed in d['details']['grasp']:
                    p=np.array(seed['distribution'])
                    q=np.array(seed['dictionary_payoff'])
                    v=np.array(seed['survival'])
                    check(np.allclose(p.sum(1),1.) and np.allclose(v*(p@q),seed['scores']['world'],atol=1e-6)
                          and np.allclose(v*(np.roll(p,1,axis=0)@q),seed['scores']['swapped'],atol=1e-6),
                          'Wrong consequence composition')
        if r['slot']==recovery.KEY:check(r['reset'] is None and r['events'] is None,'Fabricated evidence')
        else:
            events=r['events']
            check((events['O']['value'] is True and events['W']['value'] is True)==r['release']
                  and (events['Y']['value'] is True)==r['sensor'],'Changed feedback')
        r.update(grade)
    limits=load(live.b.entry_audit.MATCH)['matching']
    contrasts=[k for k in live.ARMS if k!='world']
    check(grading.metrics(rows,['release','sensor'])==sensor['arms'] and
          grading.metrics(rows,['seated','scored','release','sensor'])==ext['arms'] and
          grading.paired(rows,'release',contrasts,limits)==sensor['release_pairs'] and
          grading.paired(rows,'seated',contrasts,limits)==ext['comparisons'],'Score or pair drift')
    check(sum(r['calls'] for r in rows)==sensor['actor_calls'] and
          sum(r['active'] for r in rows)==sensor['active'] and sum(r['writes'] for r in rows)==sensor['applied']
          and set(ext['false_seats'])=={r['slot'] for r in rows if r['sensor'] and not r['seated']},
          'Changed command totals or missed result')
    return sensor,ext


def stream_check(ancestors,full):
    design=load(stream.DESIGN2)
    verify(ROOT,design['sources'],full)
    check(design['plan']==digest(stream.PLAN2) and design['created']<load(live.LOCK)['time'],'Late update policy')
    prior=ancestors
    for c,n in ((stream.FIT,8),(stream.TEST,16)):
        book=source_book(c,prior,stream.assignments(c),stream.PLAN2)
        prior=(*prior,book)
        check(len(book.sources)==n and len(book.parents)==8,'Wrong stream cohort')
        a=load(stream.auth(c))
        verify(ROOT,a['sources'],full)
        evidence=load(stream.reviewed(c))
        check(evidence['head']==book.head and evidence['authority']==digest(stream.auth(c))
              and len(evidence['rows'])==n and all(x['seal']==book.sources[x['slot']].payload for x in evidence['rows']),
              'Unbound replay')
    memory=load(stream.MEMORY)
    result=load(stream.RESULT2)
    revised=load(stream.REVISED)
    learned=load(REPORT/'stream-learning.json')
    check(revised['update']==digest(stream.MEMORY) and result['lock']==digest(stream.reviewed(stream.TEST))
          and learned['fit']==digest(stream.reviewed(stream.FIT)) and
          revised['learning']==digest(REPORT/'stream-learning.json') and not revised['promotion']
          and revised['parent']==digest(port.BUNDLE) and revised['created']<load(stream.auth(stream.TEST))['registered']
          and revised['created']>max(x.finished for x in prior[-2].sources.values())
          and not result['promotion'] and not result['seat_claim'] and result['update']==digest(stream.REVISED),
          'Stream chronology drift')
    check(len(learned['rows'])==8 and len(result['rows'])==16 and len(result['pairs'])==8 and
          learned['examples']==sum(learned['samples']) and memory['strength']==revision.STRENGTH,
          'Incomplete observation accounting')
    for i,values in enumerate(learned['loo']):
        eligible=len(values)>=3 and bool((np.mean(values,axis=0)>0).all()) and int((np.mean(values,axis=1)>0).sum())*2>len(values)
        check(eligible==learned['active'][i] and all(sum(seed[i])==(len(values) if eligible else 0)
                    for seed in memory['counts']),'Unauthorized memory')
    for draw,x in enumerate(result['pairs']):
        pair={r['arm']:r for r in result['rows'] if r['draw']==draw}
        a,b=pair['parent'],pair['candidate']
        check(x['changed']==(a['choice']!=b['choice']) and x['win']==(b['clear'] and not a['clear'])
              and x['loss']==(a['clear'] and not b['clear']) and x['gained']==(None if 'before' not in b else
              float(np.mean(b['before'])-np.mean(b['brier']))),'Changed transfer comparison')
    return dict(samples=learned['samples'],active=learned['active'],wins=sum(r['win'] for r in result['pairs']),
                losses=sum(r['loss'] for r in result['pairs']),changed=sum(r['changed'] for r in result['pairs']))


def validate(full=False):
    base=practice.history()
    pre=source_book(CYCLE,base,SCHEDULE,PLAN)
    replay=practice_check(pre,full)
    book=source_book(live.CYCLE2,(*base,pre),live.ALLOCATION,live.PROTOCOL)
    sensor,external=live_check(book,full)
    revision_result=stream_check((*base,pre,book),full)
    clip=load(film.MANIFEST)
    check(clip['sha']==digest(film.VIDEO) and clip['proof']==digest(audit.PROOF)
         and clip['score']==digest(live.SCORE) and clip['design']==digest(live.PROTOCOL)
         and clip['frames']==sum(c['frames'] for c in clip['chapters']),'Film mismatch')
    selected=[(x['arm'],x['layout']) for x in clip['chapters']]
    check(selected==[('world','IO'),('world','OI'),('cold','IO'),('cold','OI')],'Film selection')
    for ch in clip['chapters']:
        check(any(r['arm']==ch['arm'] and r['layout']==ch['layout'] and r['draw']==0 and
              r['slot']==ch['slot'] for r in load(live.ALLOCATION)['rows']),'Film substitution')
    if full:
        from training.revision_v21.journal import consumed
        from training.revision_v225 import recovered_external,partial,fit
        for folder,reg,roster in [(practice.STORE,AUTH,SCHEDULE),(live.RECORDS,live.AUTHORITY,live.ALLOCATION),
                 *((stream.directory(c),stream.auth(c),stream.assignments(c)) for c in (stream.FIT,stream.TEST))]:
            for r in load(roster)['rows']:
                check(consumed(folder/r['slot'],r,digest(reg)),'Missing raw source')
        recovery.verify_recovery()
        fit.checkpoints()
        grading.verify()
        result=load(live.SCORE)
        result.pop('created')
        check(serial(result)==serial(recovered_external.evaluate()),'Physical evaluation drift')
    summary=dict(practice=len(pre.sources),practice_calls=replay['calls'],assigned=len(book.sources),
        replayed=sensor['replayed'],interrupted=sensor['interrupted'],calls=sensor['actor_calls'],
        commands=sensor['applied'],seated={key:x['seated'] for key,x in external['arms'].items()},
        release={key:x['release'] for key,x in external['arms'].items()},
        competing_skills=sensor['competing_skills'],revision=revision_result,promotion=False,confirmation=False)
    if CERT.exists():
        receipt=load(CERT)
        check(receipt['summary']==summary,'Summary changed')
        verify(ROOT,receipt['artifacts'],full)
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--full',action='store_true',help='Hash all raw sources and reproduce external scoring locally')
    print(json.dumps(validate(p.parse_args().full),sort_keys=True))
