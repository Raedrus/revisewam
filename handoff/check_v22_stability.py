"""Read-only M2 controller and instruction lineage checks. No simulator or scoring imports."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from handoff.check_v22_release import ROOT,OUT,REPORT as RELEASE,read,verify,digest,check
from training.revision_v22 import (opening_practice as opening,opening_analysis as analysis,
    settling_practice as settling,hold_stability as sensing,jaw_coordination as jaw,
    jaw_projection as projection,release_ledger as ledger,timing_study as timing,stability_figure as graph,
    withdrawal_probe as responses,withdrawal_sequential as exact,refusal_probe as refusal,refusal_film as film)
from training.revision_v22.contracts import serial,PANEL,digest as sha

REPORT=opening.REPORT


def record(name):
    return read(REPORT/(name+'.json'))


def receipt(stem,suffix):
    value=record(stem+'-'+suffix if suffix else stem)
    check(value['authority']==digest(REPORT/(stem+'-authority.json')) and
          not any(value.get(k) for k in ('external','promotion','confirmation','routing','performance')),
          'Detached result or excess claim '+stem)
    return value


def practice(module,full):
    book=ledger.authorize(module.CYCLE,module.prior())
    suffix=module.CYCLE.split('-')[0]
    rows=read(module.SCHEDULE)['rows']
    auth=read(module.AUTH)
    result=receipt(suffix,'replay')
    allocation=read(ledger.signed(module.CYCLE))
    check(allocation['plan']==digest(module.PLAN) and allocation['rows']==sha(serial(rows))
          and allocation['bundle']==auth.get('bundle',auth['actor']) and result['head']==book.head,
          'Unsigned fit source')
    slots={r['slot']:r for r in rows}
    records=result['records']
    check(len(slots)==len(rows)==len(records)==result['assigned']==56 and
          set(slots)==set(book.slots)=={r['slot'] for r in records},'Missing or repeated practice')
    for group in {r['group'] for r in rows}:
        for rack in ('IO','OI'):
            goals=[tuple(r['goal']) for r in rows if r['group']==group and r['layout']==rack]
            check(sorted(goals)==sorted((p.x,p.z) for p in PANEL),'Unbalanced motor cohort')
    for r in records:
        slot=r['slot']
        assignment=slots[slot]
        check(r['seal']==book.sources[slot].payload and book.slots[slot].parent==assignment['group'] and
              assignment['role']==book.slots[slot].role=='actor_rollin_fit','Substituted parent')
        if module is settling:
            check(assignment['intervention']=='training_jaw' and r['rack']==assignment['layout']
                  and r['group']==assignment['group'] and r['assisted'] in (r['place'],r['place']+1),
                  'Assistance provenance')
        if full:
            f=module.STORE/slot
            check(digest(f/'seal.json')==r['seal'],'Raw archive changed')
            verify(f,read(f/'seal.json'),True)
            from training.revision_v2.replay import unpack
            from training.revision_v22.clearance_replay import written
            motion=unpack(f/'motion.npz')
            check(len(written(f,motion))==r['written'],'Bad actuator count')
            if module is settling:
                info=read(f/'outcome.json')
                check(info['assistance']==r['assisted'] and info['source']=='training_jaw'
                      and info['engineered_control'],'Assisted record relabeled')
    return result


def audit(full=False,require_settling=True):
    if full:
        from training.revision_v2.replay import unpack
        from training.revision_v22.clearance_replay import written
    counts={}
    pins=verify(ROOT,read(RELEASE/'verification.json')['artifacts'],full)
    for path in sorted(REPORT.glob('*-authority.json')):
        data=read(path)
        check(not any(data.get(k) for k in ('external','promotion','confirmation','review')),
              'Excess authority')
        pins+=verify(ROOT,data['sources'],full)
    sense=receipt('sensing','result')
    check(sense['stats']=={k:sensing.summarize(rows) for k,rows in sense['records'].items()},
          'Incorrect movement statistics')
    port=receipt('port','replay')
    check(not port['live'] and not port['training'] and len(port['rows'])==42 and
          set(port['rows'])==set(record('port-authority')['slots']) and
          Counter(port['rows'].values())==port['counts'],'Incomplete port replay')
    counts['cold_place']=port['counts']
    practice_result=practice(opening,full)
    evidence=receipt('decomposition','')
    records=practice_result['records']
    check(evidence['source']==digest(opening.REPLAY) and evidence['head']==practice_result['head'] and
          {r['slot']:r['n'] for r in evidence['records']}=={r['slot']:r['place'] for r in records}
          and len(evidence['records'])==len(records) and analysis.summary(evidence['records'])==evidence['summary'],
          'Missing member decomposition')
    counts['opening']={k:sum(r[k] for r in records) for k in ('calls','written','place','hold')}
    counts['mechanism']=evidence['summary']['counts']
    calib=receipt('jaw','calibration')
    candidate=receipt('projection','')
    check(not calib['eligible_for_new_development'] and len(calib['snapshots'])==30 and
          set(calib['arms'])=={'independent','coordinated'} and
          not candidate['development'] and not projection.permitted(candidate['parent'],
          candidate['held'],candidate['teacher']),'Incorrect eligibility')
    for arm,report in calib['arms'].items():
        check(not report['passed'] and not jaw.screen(calib['parent'],report['held'],report['teacher'])
              and all(candidate['old'][arm][k]==v for k,v in report['held'].items()),'Wrong screen')
    check(all(v['residual']<1.e-9 and v['reduction']>=0 for v in candidate['solves'].values())
          and all(i not in candidate['solves'][str(i)]['groups'] for i in range(4)),
          'Numerical or parent leak')
    if full:
        import torch
        check(projection.evaluate()==candidate,'Failed deterministic projection replay')
        models,_=analysis.load_models()
        for arm,report in calib['arms'].items():
            root=jaw.STORE/arm
            verify(root,report['weights'],True)
            check(read(root/'bundle.json')==report['weights'],'Changed fit export')
            W=torch.stack([torch.load(jaw.STORE/'optimizers'/arm/f'None-{seed}.pt',weights_only=True,
                         map_location='cuda') for seed in read(jaw.PLAN)['optimizer_seeds']]).mean(0).cpu()
            for member,model,theta in zip(sorted(report['weights']),models,W,strict=True):
                after=torch.load(root/member,weights_only=True,map_location='cpu')
                expected=jaw.export_state(model,theta)
                check(after.keys()==expected.keys() and all(torch.equal(v,after[k]) for k,v in expected.items()),
                      'Unexpected parameter update')
    counts['partial']={k:v['partial'] for k,v in {'parent':candidate['parent'],**candidate['old'],
                                                'projection':candidate['held']}.items()}
    figure=graph.selection()
    check(dict(figure,sha=digest(graph.FIGURE))==read(graph.RECEIPT),'Unverified plot')
    if require_settling:
        data=practice(settling,full)
        check(data['assisted'] and data['summary']==settling.summarize(data['records']) and
              record('settling-authority')['assisted'],'Unsupported timing evidence')
        if full:check(settling.timing_trigger()==record('settling-authority')['timing'],'Timing mismatch')
        counts['settling']=data['summary']
        scope=receipt('timing','support')
        plan=record('timing-authority')
        first_lock=read(ledger.locked(settling.CYCLE))
        check(scope['summary']==data['summary'] and scope['head']==data['head'] and
              scope['replay']==digest(settling.REPLAY) and
              plan['created']<max(r['stamp'] for r in first_lock['records']) and
              scope['eligible']==data['summary']['eligible_for_timing_study'],'Unverified label support')
        if not scope['eligible']:
            check(not timing.RESULT.exists() and not timing.STORE.exists(),'Unsupported fitting')
        else:
            result=receipt('timing','result')
            a,b=[result['arms'][k] for k in ('ordinary','onset')]
            check(result['support']==digest(timing.SUPPORT) and len(result['snapshots'])==30 and
                  result['development']==timing.screen(result['parent'],a,b,result['previous']),
                  'Invalid motor screen')
            for arm in (a,b):
                folds=arm['folds']
                check(set(folds)==set('0123') and all(sum(r[k] for r in folds.values())==val
                      for k,val in arm['held'].items()),'Mismatched cross-fit predictions')
            check(result['parent']['expected']==data['summary']['openings'] and
                  result['parent']['early']==data['summary']['earlier_learner'] and
                  result['parent']['exact']==data['summary']['simultaneous'],'Different parent commands')
            if full:check(timing.evaluate()==result,'Unreproducible timing result')
            counts['timing']={k:v['exact'] for k,v in [('parent',result['parent']),
                             ('ordinary',a['held']),('onset',b['held'])]}
            counts['development_only']=result['development']
        if exact.AUTH.exists():
            trial=receipt('withdrawal-sequential','result')
            check(record('withdrawal-sequential-authority')['initial']==digest(responses.AUTH)
                  and not responses.RESULT.exists() and trial['summary']==responses.summary(trial['records']),
                  'Withdrawal controls changed')
            original={r['slot']:r for r in data['records']}
            check({r['slot'] for r in trial['records']}==set(original) and
                  {r['slot'] for r in trial['batched']}=={k for k,r in original.items() if r['place']},
                  'Different control population')
            for r in trial['records']:
                a=original[r['slot']]
                check(r['parent']==a['group'] and r['n']==a['place'] and r['onset']==a['onset']
                      and r.get('delta',0.)<=.0001 and
                      (a['onset'] is None or set(r['controls'])==set(responses.ARMS)),
                      'Bad control source or resolution')
            counts['diagnostic_only']=trial['summary']
        if refusal.AUTH.exists():
            counter=receipt('refusal','result')
            test=refusal.signed_screen()
            schedule=read(refusal.SCHEDULE)['rows']
            slots={r['slot']:r for r in schedule}
            allocation=read(ledger.signed(refusal.CYCLE))
            check(not counter['training'] and not counter['performance'] and test.head==counter['head'] and
                  allocation['plan']==digest(refusal.PLAN) and allocation['rows']==sha(serial(schedule)) and
                  allocation['bundle']==read(refusal.AUTH)['bundle'] and set(test.slots)==set(slots)
                  and set(slots)=={r['slot'] for r in counter['records']} and
                  refusal.summary(counter['records'])==counter['summary'],'Invalid intervention evidence')
            for r in counter['records']:
                k=r['slot']
                row=slots[k]
                check(row['role']==test.slots[k].role=='intervention_test' and
                      test.slots[k].lane=='route' and r['group']==row['group']==test.slots[k].parent and
                      row['layout']==r['rack'] and test.sources[k].payload==r['seal'] and
                      (r['condition'],r['pair'],r['goal'])==(row['condition'],row['pair'],row['goal']),
                      'Changed comparison')
                if full:
                    f=refusal.STORE/k
                    check(digest(f/'seal.json')==r['seal'],'Different raw intervention')
                    verify(f,read(f/'seal.json'),True)
                    check(len(written(f,unpack(f/'motion.npz')))==r['written'] and
                          refusal.characterize(f,row,r)==r,'Different intervention or measurement')
            movie=read(film.RECEIPT)
            selection=read(film.AUTH)
            check(movie['result']==digest(refusal.RESULT) and movie['sha']==digest(film.FILE) and
                  movie['selection']==digest(film.AUTH) and selection['script']==digest(Path(film.__file__)) and
                  selection['schedule']==digest(refusal.SCHEDULE) and
                  selection['created']<max(r['stamp'] for r in read(ledger.locked(refusal.CYCLE))['records']) and
                  [c['slots'] for c in movie['chapters']]==selection['pairs'] and
                  {k for pair in selection['pairs'] for k in pair}==
                  {r['slot'] for r in schedule if r['group']==schedule[0]['group']} and
                  movie['frames']==sum(c['steps']+58 for c in movie['chapters']) and
                  not movie['grade'] and not movie['routing'],'Unverified comparison film')
            counts['refusal_screen_only']=counter['summary']
    if (REPORT/'verification.json').exists():
        lock=record('verification')
        check(not any(lock[k] for k in ('confirmation','promotion','routing','qualified')),'Claims changed')
        pins+=verify(ROOT,lock['artifacts'],full)
    return dict(source_references=pins,**counts,phase='M2',promotion=False,routing=False,confirmation=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full',action='store_true')
    parser.add_argument('--prior-only',action='store_true',help='Exclude assisted-only data collection')
    args=parser.parse_args()
    print(json.dumps(audit(args.full,not args.prior_only),indent=2))
