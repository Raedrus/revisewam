"""Aggregate official 2.2 receipts. The status command never leases a trial or scores an action."""
import argparse
import contextlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from handoff import check_v22 as core,check_v22_release as release
from handoff import check_v22_stability as stability,check_v22_observer as observer
from handoff.check_v22_release import ROOT,verify,read,check,digest
from training.revision_v22 import learner_coverage as coverage,temporal_margin as timing
from training.revision_v22 import temporal_jaw as jaw,jaw_risk as risk,temporal_refit as fit
from training.revision_v22 import temporal_validation as test,temporal_film as film
from training.revision_v22.contracts import digest as sha,serial
from training.revision_v22.release_ledger import signed,open_book,authorize,ingest

R=coverage.REPORT


def progress(full=False,complete=True):
    auth=read(coverage.AUTH)
    verify(ROOT,auth['sources'],full)
    assignments=read(coverage.SCHEDULE)['rows']
    alloc=read(signed(coverage.CYCLE))
    expected={r['slot']:r for r in assignments}
    check(auth['role']=='actor_rollin_fit' and auth['assisted'] and
          not any(auth[k] for k in ('promotion','external','training','confirmation','review','selection'))
          and alloc['rows']==sha(serial(assignments)) and alloc['plan']==digest(coverage.PLAN)
          and alloc['bundle']==auth['actor'] and len(expected)==len(assignments)==112,
          'Wrong authority')
    previous=coverage.previous()
    acquired=coverage.RESULT.exists()
    check(acquired or not complete,'Coverage replay pending')
    if acquired:
        book=authorize(coverage.CYCLE,previous)
    else:
        book=open_book(coverage.CYCLE,previous)
        base=coverage.OUT/'signed-sources'/coverage.CYCLE
        for path in sorted(base.glob('*.json')):ingest(book,read(path))
    check(set(book.slots)==set(expected),'Unauthorized allocation')
    summary={}
    for layout in ('IO','OI'):
        subset=[r for r in assignments if r['layout']==layout]
        check(len(subset)==56 and len({r['group'] for r in subset})==8,'Missing parents')
        for group in {r['group'] for r in subset}:
            check(sorted([r['goal'] for r in subset if r['group']==group])==
                  sorted([p.x,p.z] for p in coverage.PANEL),'Incomplete menu')
        own=[r['slot'] for r in subset]
        summary[layout]=dict(assigned=len(own),signed=sum(k in book.sources for k in own))
        if not acquired:continue
        check(all(k in book.sources for k in own),'Missing lease')
    if not acquired:return dict(live_authority=False,signed=summary,replay=False)
    proof=read(coverage.RESULT)
    records=proof['records']
    check(proof['authority']==digest(coverage.AUTH) and proof['head']==book.head and proof['assisted']
          and not any(proof[k] for k in ('training','selection','promotion','external','confirmation'))
          and set(expected)=={r['slot'] for r in records} and coverage.summarize(records)==proof['summary'],
          'Missing outcomes or changed scope')
    for r in records:
        k=r['slot']
        registration=expected[k]
        check(r['group']==book.slots[k].parent==registration['group'] and
              book.slots[k].role==registration['role']=='actor_rollin_fit' and
              r['rack']==registration['layout'] and r['seal']==book.sources[k].payload and
              (r['minimum_mm'] is not None)==coverage.complete(r),'Unverified evidence')
        if full:
            from training.revision_v22.clearance_replay import written
            from training.revision_v2.replay import unpack
            import numpy as np
            f=coverage.STORE/k
            check(digest(f/'seal.json')==r['seal'],'Raw trial drift')
            verify(f,read(f/'seal.json'),True)
            m=unpack(f/'motion.npz')
            check(len(written(f,m))==r['written'] and read(f/'outcome.json')['source']=='training_jaw',
                  'Trace identity changed')
            where=np.flatnonzero(m['stage']==2)
            check(len(where)==r['place'],'Different prefix length')
            if not len(where):continue
            teacher=coverage.s.Instructor(read(f/'admission.json')['measurement']['parameters'])
            onset=None
            for i,t in enumerate(where):
                target=np.float32(teacher.step(m['q'][t]))
                check(np.all(m['targets'][t,7:]==target),'Teacher mismatch')
                if target>=.0225 and onset is None:onset=i
            check(onset==r['onset'],'Altered onset')
            if coverage.complete(r):check(coverage.distance(f)==r['minimum_mm'],'Position drift')
    return dict(live_authority=False,signed=summary,replay=True,stats=proof['summary'])


def check_temporal(full):
    auth=read(timing.AUTH)
    config=read(timing.PLAN)
    verify(ROOT,auth['sources'],full)
    value=read(timing.RESULT)
    prior=read(coverage.RESULT)
    check(not any(value[k] for k in ('actor_update','live','external','promotion','confirmation'))
          and value['authority']==digest(timing.AUTH) and auth['head']==prior['head']
          and value['summary']==timing.summary(value['records']),'Incomplete temporal evidence')
    items={r['slot']:r for r in prior['records']}
    check(set(value['excluded'])=={k for k,a in items.items() if not a['place']}
          and {r['key'] for r in value['records']}=={k for k,a in items.items() if a['place']},
          'Changed learner population')
    for row in value['records']:
        match=items[row['key']]
        check(match['group']==row['group'] and match['onset']==row['onset'] and
              row['actor']==timing.decision(match['learner'],match['onset']) and
              row['n']==(match['place'] if match['onset'] is None else match['onset']+1),
              'Lookahead or reassigned parent')
        for model in (*config['models'],'reverse'):
            item=row[model]
            check(item['kind']==timing.decision(item['first'],row['onset']) and
                  (item['first'] is None or 0<=item['first']<row['n']),'Incorrect first-event metric')
    require={f'{m}/{i}-{seed}.pt' for i in range(8) for m in config['models'] for seed in config['seeds']}
    check(set(value['checkpoints'])==require,'Incomplete three-seed evidence')
    if full:
        verify(timing.STORE,value['checkpoints'],True)
        check(timing.evaluate()==value,'Original checkpoint replay discrepancy')
    return dict(arms=value['summary']['metrics'],frozen_place=value['summary']['actor'],
                offline_only=value['summary']['offline_study'])


def check_jaw(full):
    support=read(coverage.RESULT)
    inputs={v['slot']:v for v in support['records'] if v['place']}
    experiments=[]
    for model,names in ((jaw,read(jaw.PLAN)['models']),(risk,risk.ARMS)):
        auth=read(model.AUTH)
        result=read(model.RESULT)
        verify(ROOT,auth['sources'],full)
        check(result['authority']==digest(model.AUTH) and auth['n']==15 and
              not any(obj[k] for obj in (auth,result) for k in ('live','external','promotion','confirmation'))
              and {v['key'] for v in result['records']}==set(inputs) and
              result['summary']==model.summary(result['records']),'Invalid decoder study')
        check(set(result['checkpoints'])=={f'{name}/{fold}.pt' for name in names for fold in range(8)},
              'Missing held-out checkpoint')
        for r in result['records']:
            item=inputs[r['key']]
            check((r['n'],r['onset'],r['group'])==(item['place'],item['onset'],item['group']),
                  'Movement labels, membership or duration changed')
            for name in ('parent',*names):
                v=r[name]
                check(v['kind']==timing.decision(v['first'],r['onset']) and
                      (v['first'] is None or 0<=v['first']<r['n']),'Wrong request')
        if full:
            verify(model.STORE,result['checkpoints'],True)
            check(model.evaluate(write=False)==result,'Decoder checkpoint replay mismatch')
        experiments.append(result)
    first,second=experiments
    initial={v['key']:v for v in first['records']}
    for r in second['records']:
        old=initial[r['key']]
        check(old['parent']==r['parent'] and old['combined']==r['phase_individual'],
              'Comparison changed its control')
    auth=read(fit.AUTH)
    export=read(fit.RESULT)
    parity=read(fit.PARITY)
    verify(ROOT,auth['sources'],full)
    check(not first['summary']['permits_refit'] and second['summary']['permits_refit'] and
          auth['head']==read(jaw.AUTH)['head']==support['head'] and auth['actor']==read(jaw.AUTH)['parent']
          and auth['n']+auth['sensor']==export['scalars']==207 and auth['writable']==['coefficients']
          and auth['sensor_writable']==['location','log_scale'] and export['passed']
          and not any(obj[k] for obj in (auth,export,parity) for k in ('live','external','promotion','confirmation'))
          and export['authority']==parity['authority']==digest(fit.AUTH) and parity['refit']==digest(fit.RESULT)
          and set(export['weights'])==set(fit.parts()) and set(export['excluded'])==
          {v['slot'] for v in support['records'] if not v['place']},'Wrong refit or fit authority')
    check(len(parity['records'])==93 and {v['slot']:v['n'] for v in parity['records']}==
          {k:v['place'] for k,v in inputs.items()} and sum(r['n'] for r in parity['records'])==20799 and
          max(max(v['first_error'],v['streaming_error']) for v in parity['records'])==
          parity['max_error']<=.000002,'Missing or divergent export')
    if full:
        verify(fit.STORE,export['weights'],True)
        check(fit.refit(write=False)==export,'Export evaluation mismatch')
    return dict(arms=second['summary']['arms'],refit_only=export['stats'],
                scalars=export['scalars'],max_error=parity['max_error'])


def validation_progress():
    rows=read(test.SCHEDULE)['rows']
    book=open_book(test.CYCLE,test.previous())
    root=test.OUT/'signed-sources'/test.CYCLE
    for path in sorted(root.glob('*.json')):ingest(book,read(path))
    check(set(book.slots)=={r['slot'] for r in rows},'Unknown assignments')
    return dict(assigned=len(rows),signed=len(book.sources),locked=test.BLIND.exists(),
                replay_complete=test.RESULT.exists())


def trace_checks(folder,row,record,call,models):
    import numpy as np
    from training.revision_v22.clearance_replay import written
    from training.revision_v21.executor import LOG
    check(digest(folder/'seal.json')==record['seal'],'Substituted development run')
    verify(folder,read(folder/'seal.json'),True)
    trace=test.unpack(folder/'motion.npz')
    targets=written(folder,trace)
    command=read(folder/'command.json')
    info=read(folder/'outcome.json')
    raw=np.fromfile(folder/'motor.bin',LOG)
    n=int((trace['stage']<3).sum())
    check(info['actor']==models[row['policy']]==info['bundle'] and
          command['source']==info['source']=='actor' and command['goal']==row['goal']
          and info['role']==row['role'] and info['status']==record['status'] and
          not info['assistance'] and not info['engineered_control'] and
          len(raw)==record['calls'] and len(targets)==record['written'] and
          not raw['override'].any() and np.array_equal(raw['target'][:n],targets[:n]) and
          np.array_equal(raw['stage'][:n],trace['stage'][:n]),'Actor identity or readback mismatch')
    for i,k in enumerate(('grasp','carry','place','hold')):
        check(int((trace['stage']==i).sum())==record[k],'Phase charge drift')
    if record['finished']:
        rgb=np.stack([test.camera(folder/(a+'-'+b+'.png')) for a in ('start','settled')
                      for b in ('comparison','workspace')])
        check(sha(rgb.tobytes())==call['packet'] and record['hold']==45,'Reviewer input mismatch')
    else:
        check(call==dict(packet=None,answer='u') and record['hold']==0,'Spurious settlement')
    end=test.joint_audit.termination(info['status'])
    event=test.reduce_events(test.Scope(test.SKILLS,True),test.joint_audit.turns(trace,info),
                             trace['q'],targets,end,call['answer'])
    check(test.mechanism(trace)==record['motion'] and serial(event.pack())==serial(record['events']) and
          (end in ('abort','expired'))==record['abort'],'Altered observed event or response')


def check_validation(full):
    from training.revision_v22 import temporal_pairs as pairs
    auth=read(test.AUTH)
    verify(ROOT,auth['sources'],full)
    roster=read(test.SCHEDULE)['rows']
    alloc=read(signed(test.CYCLE))
    check(auth['role']=='actor_valid' and len(set(auth['models'].values()))==2 and
          not any(auth[k] for k in ('external','training','promotion','confirmation')) and
          alloc['plan']==digest(test.PLAN) and alloc['rows']==sha(serial(roster)) and
          alloc['bundle']==sha(serial(auth['models'])) and len(roster)==84,
          'Missing signed development allocation')
    if full:check(test.jobs()==roster,'Assignment generator mismatch')
    book=authorize(test.CYCLE,test.previous(),use='screen')
    calls=read(test.BLIND)
    value=read(test.RESULT)
    items={r['slot']:r for r in roster}
    records=value['records']
    check(value['head']==calls['head']==book.head and
          calls['authority']==value['authority']==digest(test.AUTH) and
          value['blind']==digest(test.BLIND) and not calls['external'] and
          not any(value[k] for k in ('actor_qualified','confirmation','promotion','external')) and
          set(book.slots)==set(items)==set(calls['calls'])=={r['slot'] for r in records} and
          value['summary']==test.summary(records),'Incomplete verdict or changed promotion')
    for r in records:
        k=r['slot']
        row=items[k]
        call=calls['calls'][k]
        check(book.slots[k].role==row['role']=='actor_valid' and
              book.slots[k].parent==r['group'] and book.sources[k].payload==r['seal'] and
              all(row[v]==r[v] for v in ('group','pair','policy','goal','layout')) and
              all(call[v]==r[v] for v in ('answer','packet')) and
              r['finished']==(r['status']=='withdrawn') and
              r['reviewed']==(r['finished'] and r['answer']!='u'),'Different pairing, role or visual verdict')
        e=r['events']
        check(e['visual']==call['answer'] and r['known']==(e['S']['value'] is not None) and
              all(r[name]==(e[letter]['value'] is True) for name,letter in
                  zip(('lift','entry','request','opened','clear','win'),'LADOWY',strict=True)) and
              (not r['win'] or (r['opened'] and r['clear'] and r['answer']=='s')) and
              r['written']==sum(r[v] for v in ('grasp','carry','place','hold')),
              'Incorrect seat eligibility or missed targets')
        if full:trace_checks(test.STORE/k,row,r,call,auth['models'])
    subset=read(pairs.RESULT)
    prereg=read(pairs.AUTH)
    verify(ROOT,prereg['sources'],full)
    check(prereg['time_ns']<calls['created'] and subset['verdict']==digest(test.RESULT)
          and subset['authority']==digest(pairs.AUTH) and len(subset['records'])==prereg['assigned']==42
          and not any(subset[k] for k in ('promotion','confirmation','training','external')),
          'Invalid matching analysis')
    index={r['slot']:r for r in records}
    check({r['pair'] for r in subset['records']}=={r['pair'] for r in records},
          'Incomplete pair coverage')
    for pair in subset['records']:
        l,r=[index[k] for k in pair['slots']]
        check(l['pair']==pair['pair']==r['pair'] and (l['policy'],r['policy'])==test.ARMS and
              pair['effect']==int(r['win'])-int(l['win']) and
              pair['reason']==[pairs.reason(l),pairs.reason(r)] and
              pair['comparable']==(pair['prefix'] and pair['pose_close']),'Recoded pair')
    if full:check(pairs.evaluate()==subset,'Different observed motor contrast')
    return dict(assigned=len(records),pair_check=subset['summary'],**value['summary'])


def check_preview(full):
    from training.revision_v22 import temporal_bank_check as bank,temporal_port_check as port
    a=read(bank.AUTH)
    verify(ROOT,a['sources'],full)
    b=read(bank.RESULT)
    study=read(test.RESULT)
    blind=read(test.BLIND)
    rows=read(test.SCHEDULE)['rows']
    actors=[r for r in study['records'] if r['policy']=='temporal']
    check(a['slots']==[r['slot'] for r in rows if r['policy']=='temporal'] and
          a['time_ns']<blind['created'] and b['starts']==len(actors)==42 and
          b['authority']==digest(bank.AUTH) and b['assessment']==digest(test.RESULT) and
          not any(b[k] for k in ('live','selection','routing_evidence')) and
          sum(b['commands'].values())==sum(r['calls'] for r in actors) and
          b['numerical_pass']==(not any(b['numerical_disagreements'].values())),
          'Incomplete preview or routing claim')
    cold=read(port.RESULT)
    gate=read(port.AUTH)
    verify(ROOT,gate['sources'],full)
    check(cold['authority']==digest(port.AUTH) and cold['assessment']==digest(test.RESULT) and
          gate['time_ns']<blind['created'] and gate['slots']==a['slots'] and
          set(cold['rows'])==set(gate['slots']) and
          not any(cold[k] for k in ('live','training','promotion','routing','performance')) and
          sum(cold['counts'].values())==len(actors),'Unverified cold entry')
    check(cold['counts']=={k:list(cold['rows'].values()).count(k) for k in ('exact','denied','no_entry')},
          'Missing handoff result')
    if full:
        for r in actors:
            f=test.STORE/r['slot']
            t=read(f/'outcome.json')['boundaries'].get('arrival')
            expected='no_entry' if t is None else (
                     'exact' if read(f/'admission.json')['decision']['admit'] else 'denied')
            check(cold['rows'][r['slot']]==expected,'Changed handoff')
    chosen=read(film.AUTH)
    movie=read(film.RESULT)
    expected=[[next(r['slot'] for r in rows if r['group']==rows[0]['group'] and
              r['policy']==p and r['layout']==rack and r['goal']==[12,z]) for p in test.ARMS]
              for rack in ('IO','OI') for z in (13,17)]
    check(chosen['pairs']==expected==[c['slots'] for c in movie['chapters']] and
          chosen['plan']==digest(test.PLAN) and chosen['assignments']==digest(test.SCHEDULE) and
          chosen['script']==digest(test.HERE/'temporal_film.py') and chosen['time_ns']<blind['created']
          and movie['sha']==digest(film.FILE) and movie['selection']==digest(film.AUTH)
          and movie['verdict']==digest(test.RESULT) and not movie['external'] and not movie['autonomous'],
          'Invalid video selection or bytes')
    index={r['slot']:r for r in study['records']}
    frames=0
    for c in movie['chapters']:
        pair=[index[k] for k in c['slots']]
        anchor=[r['grasp']+r['carry'] if r['place'] else r['written'] for r in pair]
        check(c['start']==frames and c['aligned']==frames+max(anchor) and
              c['goal']==pair[0]['goal'] and c['layout']==pair[0]['layout'],'Misaligned movie')
        frames=c['aligned']+max(r['written']-i for r,i in zip(pair,anchor,strict=True))+90
    check(movie['frames']==frames,'Missing video frames')
    return dict(calls=b['commands'],consistent=b['numerical_pass'],cold=cold['counts'],frames=frames)


def check_diagnostic(full):
    from training.revision_v22 import temporal_discordance as video,temporal_shadow as shadow
    from training.revision_v22 import temporal_pairs as pairs
    study=read(test.RESULT)
    items={r['slot']:r for r in study['records']}
    selection=read(pairs.RESULT)
    script=read(video.RESULT)
    changed=[r for r in selection['records'] if r['effect']]
    changed.sort(key=lambda r:(r['effect'],r['reason'][1 if r['effect']<0 else 0]!='opening',
                               r['layout'],r['goal'],r['pair']))
    check(script['retrospective'] and script['selection']==digest(pairs.RESULT)
          and script['verdict']==digest(test.RESULT) and script['sha']==digest(video.FILE)
          and script['script']==digest(test.HERE/'temporal_discordance.py')
          and not script['external'] and not script['autonomous'],'Unbound diagnostic film')
    n=0
    for c,x in zip(script['chapters'],changed,strict=True):
        pair=[items[k] for k in x['slots']]
        anchor=[r['grasp']+r['carry'] if r['place'] else r['written'] for r in pair]
        check(all(c[k]==x[k] for k in ('pair','effect','layout','goal')) and c['start']==n
              and c['aligned']==n+max(anchor) and [a['slot'] for a in c['sides']]==x['slots']
              and [a['reason'] for a in c['sides']]==x['reason'],'Incomplete discordant pair')
        n=c['aligned']+max(r['written']-i for r,i in zip(pair,anchor,strict=True))+90
    check(script['frames']==n,'Dropped footage')
    auth=read(shadow.AUTH)
    verify(ROOT,auth['sources'],full)
    result=read(shadow.RESULT)
    check(auth['post_hoc'] and result['post_hoc'] and result['authority']==digest(shadow.AUTH)
          and result['verdict']==digest(test.RESULT) and not any(result[k] for k in
          ('training','promotion','external')) and len(result['records'])==len(items) and
          set(items)=={r['slot'] for r in result['records']} and
          result['calls']==sum(r['place'] for r in items.values()),'Missing diagnostic source')
    for row in result['records']:
        original=items[row['slot']]
        v=row['reading']
        check(row['n']==original['place'] and row['policy']==original['policy'] and
              (v is None)==(row['n']==0),'Different diagnostic population')
        if v is not None:
            check(v['own_error_m']<=.000002 and v[row['policy']]['first']==original['motion']['first'],
                  'Factual request discrepancy')
    if full:check(shadow.evaluate()==result,'Shadow replay changed')
    return dict(retrospective_pairs=len(changed),frames=n,shadow=result['summary'],calls=result['calls'])


def verified_build(full=False):
    # No physical data enters a skill, selector or learning function. Recompute
    # the sensor gate first. Read already sealed external counts for reporting last.
    old=core.verify(full,True)
    motor=release.audit(full)
    launch=stability.audit(full)
    labels=observer.audit(full)
    inventory=progress(full)
    check(not any(v.get('confirmation') for v in (old,motor,launch,labels)) and
          not motor['actor_qualified'] and not motor['sensor_screen'] and not launch['routing'] and
          not labels['eligible'],'Unsupported stage change')
    locked=read(coverage.study.observer.REPORT/'verification.json')
    check(not locked['actors_changed'] and locked['starts']==labels['demo']['assigned'],'Actor changed')
    assigned=(1+sum(v['assigned'] for v in old['panels'].values())+168+
              old['diagnostics']['training_only']+old['diagnostics']['diagnosis_only'])
    check(assigned==1041,'Base denominator')
    intervention=launch['refusal_screen_only']['arms']
    later=launch['settling']['assigned']+sum(sum(v['status'].values()) for v in intervention.values())
    later+=len(read(coverage.s.old.REPLAY)['records'])
    check(assigned+read(release.REPORT/'verification.json')['assignment_total']+later+
          locked['starts']==locked['all_starts'],'Training or intervention count drift')
    contrast=read(release.REPORT/'qualification-contrasts.json')
    check(contrast['report_only'] and not read(release.REPORT/'place-qualification-sensor.json')['task_qualified'],
          'Unbound qualification')
    numbers={}
    for k in ('Y','physical'):
        data=contrast['stats'][k]
        a,b=map(sum,zip(*data['parent_counts']))
        check(b-a==data['gains']-data['losses'] and len(data['parent_counts'])==6,'Qualification mismatch')
        numbers[k]=dict(parent=a,development=b,gains=data['gains'],lost=data['losses'])
    development=check_validation(full)
    result=dict(first_grasp=old['wiring'],qualification=dict(assigned_per_arm=84,parents=6,**numbers),
             stage='M2',qualified=False,live_routing_proven=False,autonomous_revision_proven=False,
             phase_E_open=False,cumulative_assignments=locked['all_starts']+inventory['stats']['assigned']+development['assigned'],
             development=development,preview=check_preview(full),diagnostic=check_diagnostic(full),
             coverage=inventory,temporal=check_temporal(full),jaw=check_jaw(full))
    lock=R/'verification.json'
    if lock.exists():
        stamp=read(lock)
        check(stamp['summary']==result and not stamp['promotion'],'Build status mismatch')
        verify(ROOT,stamp['artifacts'],full)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--status',action='store_true',help='Signed progress only for the motor development study')
    parser.add_argument('--full',action='store_true',help='Also check the raw recordings and saved fit outputs')
    args=parser.parse_args()
    with contextlib.redirect_stdout(sys.stderr):
        result=(dict(coverage=progress(False,False),motor=validation_progress())
                if args.status else verified_build(args.full))
    print(json.dumps(result,indent=2))
