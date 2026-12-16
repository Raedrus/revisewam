"""Read-only audit of the M2 exit decision and signed work since qualification.

This program is incapable of assigning a policy, changing the eligibility rule or
opening a physics report. It reads the frozen sensor decision and the motor ledger.
"""
from collections import Counter
from pathlib import Path
import sys
import json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from handoff.check_v22_release import check,read,digest,ROOT
from training.revision_v22 import carry_choice_live as study
from training.revision_v22.contracts import publish

REPORT=ROOT/'reports/revision-v22-m2-exit-20261215'
FILE=REPORT/'decision.json'
BASE=ROOT/'reports/revision-v22-release-20261215'
SENSOR=BASE/'place-qualification-sensor.json'
ASSIGN=BASE/'place-qualification-assignments.json'
HAND=ROOT/'reports/revision-v22-20261215/entry-verdict.json'
PLAN=ROOT/'plans/revision-v22-placement-qualification.json'


def motor():
    panel=read(SENSOR)
    roster=read(ASSIGN)['rows']
    check(panel['authority']==digest(BASE/'place-qualification-authority.json') and
          panel['lock']==digest(BASE/'place-qualification-blind.json') and
          read(PLAN)['trials']==len(roster)==panel['assigned']==168 and
          set(panel['records'])=={r['slot'] for r in roster},'Different qualification panel')
    check('zero lost original sensor wins' in read(PLAN)['audit'],'Changed retention rule')
    prior=study.previous()
    books=[b for b in prior if next(iter(b.slots.values())).cycle=='place-qualification']
    check(len(books)==1 and set(books[0].slots)==set(panel['records']) and
          all(books[0].sources[k].payload==v['seal'] for k,v in panel['records'].items()),
          'Unbound qualification')
    lookup={(r['pair'],r['policy']):r for r in roster}
    stats={}
    for rack,info in panel['stats'].items():
        pairs=info['paired']
        rows=pairs['records']
        losses=[]
        fixed=Counter()
        base=Counter()
        for p in rows:
            for arm in ('original','candidate'):
                r=lookup[p['pair'],arm]
                trial=panel['records'][r['slot']]
                check(r['layout']==rack and trial['policy']==arm and trial['events']['Y']['value']==p[arm]
                      and r['role']=='actor_qualify','Wrong sensor or role')
            if p['original'] is True and p['candidate'] is not True:
                losses.append(dict(goal=r['goal'],result='unknown' if p['candidate'] is None else 'failure'))
            key='%d_%d'%tuple(r['goal'])
            fixed[key]+=int(p['candidate'] is True)
            base[key]+=1
        thresholds=info['arms']['candidate']['metrics']
        check(len(rows)==42 and len(base)==7 and set(base.values())=={6} and
              len(losses)==pairs['losses'] and all(p['compatible'] for p in rows)
              and pairs['unmatched']==0 and thresholds['screened']==all(thresholds['checks'].values())
              and sum(fixed.values())==thresholds['seated'],'Inconsistent gates')
        old=sum(p['original'] is True for p in rows)
        stats[rack]=dict(floors_passed=sum(thresholds['checks'].values()),floors=len(thresholds['checks']),
           individual=thresholds['screened'],prior_wins=old,preserved=old-len(losses),losses=losses,
           candidate_wins=sum(fixed.values()),assigned=len(rows),compatible=True,by_intent=dict(fixed))
    gate=all(v['individual'] and v['compatible'] and not v['losses'] for v in stats.values())
    check(gate==panel['sensor_screen'] and not panel['promotion'] and not panel['confirmation'],
          'Cannot change verdict')
    return dict(racks=stats,sensor_screen=gate,qualification=digest(SENSOR),plan=digest(PLAN))


def cost():
    books=study.previous()
    current=study.ledger.authorize(study.CYCLE,books,use='screen')
    events=[]
    for book in (*books,current):
        name,role=next(iter({(a.cycle,a.role) for a in book.slots.values()}))
        check(len({(a.cycle,a.role) for a in book.slots.values()})==1 and len(book.sources)==len(book.slots),
              'Mixed roles or missing starts')
        events.append(dict(cycle=name,role=role,starts=len(book.sources),head=book.head))
    indices=[i for i,r in enumerate(events) if r['role']=='actor_qualify']
    check(len(indices)==1,'Audit requires reassessment after another qualification')
    after=events[indices[0]+1:]
    by_role=Counter()
    for r in after:by_role[r['role']]+=r['starts']
    return dict(cycles=events,after_qualification=dict(by_role),total_after=sum(by_role.values()),
                before_current=sum(r['starts'] for r in after[:-1]),total_signed=sum(r['starts'] for r in events))


def assess():
    hand=read(HAND)
    return dict(motor=motor(),cost=cost(),handoff={k:v['checks']['handoff'] for k,v in hand['stats'].items()},
                handoff_record=digest(HAND),current_role=read(study.PLAN)['role'],training=False,
                external=False,promotion=False,confirmation=False)


if __name__=='__main__':
    if sys.argv[1:]==['record']:publish(FILE,assess())
    else:check(sys.argv[1:]==[] and read(FILE)==assess(),'Changed M2 exit evidence')
    print(json.dumps(read(FILE)['motor'],sort_keys=True))
