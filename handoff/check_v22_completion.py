"""Verify the signed M2 PLACE comparison without enrollment, training or actuator access."""
import argparse
import contextlib
from collections import Counter
from pathlib import Path
import json
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from handoff.check_v22_release import ROOT,check,read,digest,verify
from training.revision_v22 import completion_live as t,completion_tables as csv,completion_film as film
from training.revision_v22 import completion_bank_check as bank
from training.revision_v22.contracts import digest as sha,serial

fit=t.fit
R=t.REPORT


def training(full):
    for path in (fit.interface.FOLDER,fit.audit.REPORT,fit.practice.REPORT):
        prev=read(path/'verification.json')
        verify(ROOT,prev['artifacts'],full)
        check(not prev['promotion'] and not prev['confirmation'],'Different prior scope')
    for path in (fit.AUTH,t.port.AUTH,t.parity.AUTH):
        item=read(path)
        verify(ROOT,item['sources'],full)
        check(not item['live'],'Unexpected live permission')
    trained=read(fit.RESULT)
    port=read(t.port.RESULT)
    frozen=read(fit.old.CACHE)
    check(trained['summary']==fit.summary(trained['demo'],trained['records']) and
          trained['summary']['eligible_for_parity'] and trained['training_source'] and
          trained['authority']==digest(fit.AUTH) and not any(trained[k] for k in
          ('external','live','confirmation','promotion')),'Different training test')
    book=t.ledger.authorize(fit.practice.CYCLE,fit.practice.previous())
    check(frozen['head']==read(fit.AUTH)['head']==book.head and
          set(book.slots)=={v['slot'] for v in trained['records']} and
          set(frozen['active'])=={v['slot'] for v in trained['records'] if v['present']} and
          set(port['entries'])==set(frozen['active']) and len(port['entries'])==94,
          'Wrong practice source')
    for row in trained['records']:
        a=book.slots[row['slot']]
        check(a.role=='actor_rollin_fit' and a.parent==row['parent'] and
              all((arm in row)==row['present'] for arm in t.ARMS),'Missing training charge')
    check(read(fit.AUTH)['created']<read(t.port.AUTH)['time_ns']<read(t.parity.AUTH)['created']
          and port['authority']==digest(t.port.AUTH) and port['layout']==digest(t.parity.AUTH)
          and port['fit']==digest(fit.RESULT) and set(port['workers'])==set(t.ARMS[1:])
          and set(trained['head'])=={'finish.pt'} and
          set(trained['feedback'])=={f'P1-{k}/place.pt' for k in read(fit.PLAN)['seeds']}
          and all(set(v)=={'wire','finish','feedback'} for v in port['entries'].values()),
          'Wrong worker or altered packet manifest')
    if full:
        verify(fit.MOTOR,trained['feedback'],True)
        verify(fit.HEAD,trained['head'],True)
        check(fit.evaluate()==trained,'Training-state readout mismatch')
        check(t.parity.run()==port,'Changed isolated replay')


def roster(full):
    meta=read(t.AUTH)
    verify(ROOT,meta['sources'],full)
    assignments=read(t.SCHEDULE)
    rows=assignments['rows']
    slots={v['slot']:v for v in rows}
    prior=t.previous()
    book=t.ledger.open_book(t.CYCLE,prior)
    cert=read(t.ledger.signed(t.CYCLE))
    check(len(rows)==len(slots)==126 and len(book.parents)==3 and set(book.slots)==set(slots) and
          cert['rows']==sha(serial(rows)) and cert['plan']==digest(t.PLAN)
          and cert['bundle']==sha(serial(meta['models'])) and cert['created']<meta['created']
          and assignments['film']==t.film_slots(rows) and set(meta['models'])==set(t.ARMS)
          and len(set(meta['models'].values()))==3 and meta['role']=='actor_valid'
          and not any(meta[k] for k in ('promotion','external','confirmation','training','routing')),
          'Wrong validation scope')
    for group in book.parents:
        observed=Counter((r['layout'],tuple(r['goal']),r['policy']) for r in rows if r['group']==group)
        expected=Counter((rack,(g.x,g.z),arm) for rack in ('IO','OI') for g in t.PANEL for arm in t.ARMS)
        check(observed==expected,'Missing assigned sibling')
    for k,row in slots.items():
        a=book.slots[k]
        pair=sha(serial([t.CYCLE,a.parent,row['layout'],row['goal']]))
        check(a.parent==row['group'] and a.lane=='actor' and a.role==row['role']=='actor_valid'
              and a.cycle==t.CYCLE and a.preparation==sha(serial(row['jitter'])) and
              a.bundle==cert['bundle'] and row['pair']==pair and k==sha(serial([pair,row['policy']]))
              and row['arm']=='both' and row['mode']=='flat2' and row['gap']==16,'Different assignment')
    if full:check(rows==t.jobs(),'Draw generator drift')
    return slots,prior,book


def status():
    slots,_,book=roster(False)
    for f in sorted((t.OUT/'signed-sources'/t.CYCLE).glob('*.json')):
        t.ledger.ingest(book,read(f))
    return dict(assigned=len(slots),signed=len(book.sources),locked=t.BLIND.exists(),audited=t.RESULT.exists(),
                enrolled=bool(book.slots),promotion=False)


def physical(row,r,call,original,frame):
    f=t.STORE/r['slot']
    check(digest(f/'seal.json')==r['seal'],'Archive substitution')
    verify(f,read(f/'seal.json'),True)
    info,cmd=read(f/'outcome.json'),read(f/'command.json')
    m=t.unpack(f/'motion.npz')
    log=np.fromfile(f/'motor.bin',t.executor.LOG)
    u=t.replay.prefix.written(f,m)
    n=len(u)-r['hold']
    check(info['source']==cmd['source']=='actor' and info['status']==r['status'] and
          info['role']==row['role'] and not info['assistance'] and not info['engineered_control'] and
          info['actor']==info['bundle']==read(t.AUTH)['models'][r['policy']] and cmd['goal']==r['goal']
          and info['arm']=='P1' and len(log)==r['calls'] and len(log) in (n,n+1)
          and np.array_equal(log['target'][:n],u[:n]) and not log['override'].any() and
          np.array_equal(log['stage'][:n],m['stage'][:n]) and len(u)==r['written'],
          'Unverified motor source')
    for index,key in enumerate(('grasp','carry','place','hold')):
        check(int((m['stage']==index).sum())==r[key],'Stage count mismatch')
    if r['finished']:
        rgb=np.stack([t.camera(f/(a+'-'+v+'.png')) for a in ('start','settled')
                      for v in ('comparison','workspace')])
        check(sha(rgb.tobytes())==call['packet'] and np.all(u[-45:]==u[-46]),'Settlement drift')
    if len(log):
        current=None
        for i,entry in enumerate(log):
            if current!=entry['stage']:current=entry['stage'];severe=0
            target,code,reason,severe,override=t.executor.guarded(m['q'][i],entry['raw'],int(current),'P1',severe)
            check(not override and reason==entry['reason'] and np.array_equal(target,entry['target'])
                  and (i<n)==(code!=2 and severe<5),'Guard or veto drift')
    compared=t.same_input(original,frame,f,m,log) if r['policy']=='finish' else 0
    base={k:r[k] for k in ('slot','seal','status','calls','written','grasp','carry','place','hold','invoked')}
    computed=t.reduce(row,base,info,m,log,call,compared)
    check(serial(computed)==serial(r),'Different event stream or outcome')
    return log



def bank_check(records,full):
    auth=read(bank.AUTH)
    verify(ROOT,auth['sources'],full)
    proof=read(bank.RESULT)
    schedule=read(t.SCHEDULE)['rows']
    table={r['slot']:r for r in records}
    check(proof['authority']==digest(bank.AUTH) and proof['validation']==digest(t.RESULT)
          and auth['created']<read(t.BLIND)['created'] and set(proof['results'])==set(t.ARMS[1:])
          and not any(proof[k] for k in ('external','live','training','routing_evidence',
                                          'confirmation','promotion')),'Wrong preview evidence')
    summaries={}
    for name,value in proof['results'].items():
        expected=[r['slot'] for r in schedule if r['policy']==name]
        items=value['records']
        check(len(items)==len(expected)==42 and auth['slots'][name]==expected and
              set(expected)=={r['slot'] for r in items},'Lost preview start')
        flags=Counter()
        stages=Counter()
        for r in items:
            prior=table[r['slot']]
            check(r['calls']==prior['calls']==sum(r['stages'].values()) and
                  r['issued']==prior['written']-prior['hold'] and
                  r['calls']-r['issued'] in (0,1) and
                  set(r['disagreements'])=={'arm','finger','event','veto'}
                  and all(type(v) is int and 0<=v<=r['calls'] for v in r['disagreements'].values())
                  and len(r['largest'])==2 and np.isfinite(r['largest']).all()
                  and all((a>b)==(r['disagreements'][k]>0) for k,a,b in
                     zip(('arm','finger'),r['largest'],(1e-4,2e-5),strict=True)),'Counterfactual mismatch')
            flags.update(r['disagreements'])
            stages.update(r['stages'])
        check(value['numerical_pass']==(not any(flags.values())) and
              sum(r['issued'] for r in items)==value['issued'] and value['calls']==sum(stages.values()),
              'Numerical decision drift')
        summaries[name]=dict(calls=value['calls'],issued=value['issued'],stages=dict(stages),
                mismatches=dict(flags),numerical_pass=value['numerical_pass'],
                largest=np.max([r['largest'] for r in items],axis=0).tolist())
    check(len({v['runtime'] for v in proof['results'].values()})==2,'Worker collision')
    return summaries


def audit(full=False):
    training(full)
    slots,prior,_=roster(full)
    book=t.ledger.authorize(t.CYCLE,prior,use='screen')
    data=read(t.RESULT)
    lock=read(t.BLIND)
    check(lock['head']==data['head']==book.head and lock['authority']==data['authority']==digest(t.AUTH)
          and data['blind']==digest(t.BLIND) and not lock['external'] and
          set(lock['calls'])==set(slots)=={r['slot'] for r in data['records']} and
          data['summary']==t.summary(data['records']) and
          not any(data[k] for k in ('external','promotion','confirmation','actor_qualified')),
          'Detached sensor verdict')
    check(read(t.AUTH)['created']<min(x.begun for x in book.sources.values()) and
          max(x.finished for x in book.sources.values())<lock['created'],'Review order')
    if full:
        fit.old.prepare()
        original,frame=fit.old.base.load_models()
    for r in data['records']:
        k=r['slot']
        row=slots[k]
        call=lock['calls'][k]
        v=r['events']
        check(r['seal']==book.sources[k].payload and all(r[x]==row[x] for x in
              ('pair','layout','goal','policy','group')) and call==dict(packet=r['packet'],answer=r['answer'])
              and (r['packet'] is not None)==r['finished']==(r['status']=='withdrawn') and
              (r['finished'] or r['answer']=='u') and r['hold']==45*r['finished'] and
              r['written']==sum(r[s] for s in ('grasp','carry','place','hold')) and
              r['calls']+r['hold']-r['written'] in (0,1) and r['grasp']<=480 and r['carry']<=260
              and r['place']<=370 and (r['compared']==0 if r['policy']!='finish' else
              r['compared']==r['place']+int(r['invoked'] and r['calls']>r['written']-r['hold'])),
              'Changed invocation or score')
        for label,key in [('L','lift'),('A','entry'),('D','request'),('O','opened'),
                          ('H','sustained'),('W','clear'),('Y','win')]:
            check(r[key]==(v[label]['value'] is True),'Different sensor chain')
        check(v['visual']==r['answer'] and r['known']==(v['S']['value'] is not None) and
              r['valid_finish']==(r['issued_finish'] is not None and not r['closed_finish']
                and r['before_mm']>=90) and r['finished']==(r['settled_mm'] is not None)
              and (not r['clear'] or r['opened'] and r['finished'] and r['settled_mm']>=90),
              'Inconsistent completion accounting')
        if full:physical(row,r,call,original,frame)
    verify(ROOT,read(film.AUTH)['sources'],full)
    chapters,count=film.select(data['records'])
    video=read(film.RECEIPT)
    check(video['sha']==digest(film.FILE) and video['frames']==count and video['chapters']==chapters
          and video['selection']==digest(film.AUTH) and video['data']==digest(t.RESULT)
          and not video['external'] and not video['routing'],'Changed movie')
    proof=csv.check_tables()
    before=read(fit.practice.REPORT/'verification.json')
    check(before['summary']['starts']==2107 and sum(len(x.slots) for x in prior)==954,'Charge ledger mismatch')
    summary=dict(starts=before['summary']['starts']+len(slots),signed_motor_starts=len(slots)+sum(len(x.slots) for x in prior),phase='M2',validation=data['summary'],
                 frames=count,bank=bank_check(data['records'],full),discordant=proof['discordant'],live_skill_routing=False,actor_qualified=False,
                 phase_E_open=False,promotion=False,confirmation=False)
    if (R/'verification.json').exists():
        record=read(R/'verification.json')
        check(record['summary']==summary and not record['confirmation'] and not record['promotion'],
              'Different published decision')
        verify(ROOT,record['artifacts'],full)
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--full',action='store_true')
    p.add_argument('--status',action='store_true')
    args=p.parse_args()
    with contextlib.redirect_stdout(sys.stderr):
        result=status() if args.status else audit(args.full)
    print(json.dumps(result,indent=2))
