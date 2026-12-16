"""Verify the sensor-only first-opening study without live execution."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from handoff.check_v22_release import ROOT,check,read,digest,verify
from training.revision_v22 import (onset_observer as observer,command_reference as command,
        negative_support as supplement,approach_practice as demo,release_ledger as ledger)
from training.revision_v22.contracts import digest as sha,serial

REPORT=observer.REPORT


def check_bundle(module,count,full):
    auth=read(module.AUTH)
    verify(ROOT,auth['sources'],full)
    v=read(module.RESULT)
    check(not any(v[k] for k in ('actor_update','promotion','confirmation','live','external'))
          and not any(auth[k] for k in ('promotion','confirmation','live','external'))
          and v['authority']==digest(module.AUTH) and len(v['checkpoints'])==count,
          'Invalid actor authority or fit result')
    if full:
        verify(module.STORE,v['checkpoints'],True)
        check(v==module.evaluate(),'Checkpoint result drift')
    return v


def keys(rows,n):
    keys={r['key'] for r in rows}
    check(len(rows)==len(keys)==n and all(r['onset'] is None or r['onset']==r['n']-1 for r in rows),
          'Wrong event mask or missing episode')
    return keys


def no_leak():
    # These are the accessible, signed population records. No sensor panels are returned.
    prior=demo.previous()
    settle=prior[-2]
    earlier=(prior[1],prior[5])
    check(all(r.role=='actor_rollin_fit' for b in (settle,*earlier) for r in b.slots.values()),
          'Different training population')
    return set(settle.slots),set().union(*(set(b.slots) for b in earlier))


def cover(used,omitted,permitted):
    check(not used.intersection(omitted) and used.union(omitted)==permitted and
          len(omitted)+len(used)==len(permitted),'Filtered, reused or unauthorized start')


def audit(full=False,prior_only=False):
    parent=read(demo.s.REPORT/'verification.json')
    verify(ROOT,parent['artifacts'],full)
    known,other=no_leak()
    initial=check_bundle(observer,24,full)
    command_fit=check_bundle(command,24,full)
    for v in (initial,command_fit):
        cover(keys(v['records'],47),v['omitted'],known)
        check(observer.summarize(v['records'])==v['summary'],'Incorrect first-event totals')
    cover(keys(command_fit['earlier'],82),command_fit['missing'],other)
    a=command_fit['transfer']
    check(a=={arm:command.stats(command_fit['earlier'],arm) for arm in ('measured','command')} and
          command_fit['permits_representation_study']==command.screen(command_fit['errors'],
          command_fit['summary'],a['measured'],a['command']),'Wrong height interpretation')
    result=dict(eligible=False,qualified=False,live=False,confirmation=False,
                learner=initial['summary']['arms']['history']['exact'],reference=command_fit['errors'],
                earlier=len(command_fit['earlier']))
    if prior_only:return result
    evidence=read(demo.RESULT)
    assignments=read(demo.SCHEDULE)['rows']
    auth=read(demo.AUTH)
    verify(ROOT,auth['sources'],full)
    check(evidence['authority']==digest(demo.AUTH) and not evidence['external'] and
          evidence['role']=='demo_fit' and not any(auth[k] for k in
            ('promotion','external','review','confirmation','online_fit')),'Demo claims changed')
    alloc=read(ledger.signed(demo.CYCLE))
    book=ledger.authorize(demo.CYCLE,demo.previous())
    check(evidence['signed']==digest(ledger.locked(demo.CYCLE)) and evidence['head']==book.head and
          alloc['plan']==digest(demo.PLAN) and alloc['rows']==sha(serial(assignments)) and
          auth['bundle']==alloc['bundle'] and len(book.sources)==48 and
          set(book.sources)=={r['slot'] for r in assignments},'Demonstration source drift')
    by_slot={r['slot']:r for r in assignments}
    for row in evidence['records']:
        key=row['slot']
        check(row['seal']==book.sources[key].payload and row['group']==book.slots[key].parent and
              by_slot[key]['role']==book.slots[key].role=='demo_fit','Changed preparation role')
        if full:
            f=demo.STORE/key
            check(digest(f/'seal.json')==row['seal'],'Different demo')
            verify(f,read(f/'seal.json'),True)
            m=demo.unpack(f/'motion.npz')
            check(len(demo.replay.written(f,m))==row['writes'],'Missing write')
            if row['count']:
                t=read(f/'admission.json')['tick']
                check(demo.recheck(f,by_slot[key],m,t,row['count'])==row['status'],'Teacher changed')
    source=read(supplement.LOCK)
    verify(ROOT,read(supplement.AUTH)['sources'],full)
    check(evidence['summary']==demo.summary(assignments,evidence['records'])==source['summary'] and
          source['eligible']==evidence['summary']['sufficient'] and
          source['proof']==digest(demo.RESULT) and source['authority']==digest(supplement.AUTH) and
          read(supplement.AUTH)['created']<max(r['stamp'] for r in read(ledger.locked(demo.CYCLE))['records']),
          'Invalid support decision')
    result['demo']=source['summary']
    if source['eligible']:
        trained=check_bundle(supplement,36,full)
        check(trained['eligibility']==digest(supplement.LOCK) and
              trained['summary']==supplement.describe(trained['learner'],trained['demo'],trained['earlier']),
              'Different support statistics')
        cover(keys(trained['learner'],47),trained['omitted'],known)
        cover(keys(trained['earlier'],82),trained['missing'],other)
        cover(keys(trained['demo'],48-len(trained['absent'])),trained['absent'],set(book.slots))
        for old,new in zip(command_fit['records'],trained['learner'],strict=True):
            check(all(old[k]==new[k] for k in ('key','group','inputs','onset','n')),'Changed learner features')
        for arm in ('learner','demo'):
            check(len({r['group'] for r in trained[arm]})==4,'Incorrect paired grouping')
        result['screen']=trained['summary']['decision']
        result['eligible']=result['screen']['representation_study']
    else:check(not supplement.RESULT.exists() and not supplement.STORE.exists(),'Unauthorized fit')
    if source['eligible']:
        from training.revision_v22 import observer_contrast as contrast
        view=read(contrast.RESULT)
        check(view['script']==digest(Path(contrast.__file__)) and view['plot']==digest(contrast.PLOT)
              and view['source']==digest(supplement.RESULT) and view['post_hoc'] and not view['selection']
              and not view['training'],'Invalid descriptive report')
        if full:check(view['summary']==contrast.stats(),'Descriptive data drift')
    if (REPORT/'verification.json').exists():
        v=read(REPORT/'verification.json')
        check(not any(v[k] for k in ('qualified','live','promotion','confirmation')),'Invalid claim')
        result['pins']=verify(ROOT,v['artifacts'],full)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full',action='store_true')
    parser.add_argument('--prior-only',action='store_true')
    args=parser.parse_args()
    print(json.dumps(audit(args.full,args.prior_only),indent=2))
