"""Fail-closed enrollment for the next single seven-intent comparison."""
import random
import sys
from training.revision_v2.contracts import ROOT,check,digest,load,publish,serial,verify
from training.revision_v21.contracts import REPORT,HERE
from handoff import check_closure21 as audit
from .compatibility import M,C,PLAN,bind
from .collect import AUTH,LEDGER,prior
from .measure import FINAL,PRED,READER

PROTOCOL=ROOT/'plans/revision-v21-closure-nominal.json'
SCOPE=M/'A3-scope.json'
SCHEDULE=M/'A3-assignments.json'
REG=M/'A3-protocol.json'

def register():
    check(not FINAL.exists(),'Cannot change the plan after a family decision')
    bind(REG,[AUTH,READER,PROTOCOL,PLAN,C/'nominal.py',ROOT/'handoff/check_closure21.py',
              ROOT/'plans/revision-v2-acquisition.json',ROOT/'plans/revision-v2-policy-controls.json',
              ROOT/'plans/revision-v21-qualification.json',ROOT/'training/revision_v2/qualify.py',
              HERE/'qualify.py',REPORT/'face-freeze-authority.json'],
         enrollment=False,confirmation=False)

def assign(allowed,plans,cfg,seen):
    check(len(set(allowed))==len(allowed) and set(allowed)<=set(('free','flat2')),'Bad family')
    rows=[]
    for family in allowed:
        rng=random.Random(cfg['seed']+(family=='flat2'))
        for draw in range(cfg['draws']):
            jitter=[round(rng.uniform(-v,v),4) for v in (2,3,4)]
            check(tuple(jitter) not in seen,'Reused parent')
            seen.add(tuple(jitter))
            group=digest(serial(['closure_nominal',jitter]))[:20]
            arm_goals=[(k,g) for g in plans['goals'] for k in cfg['variants']]
            for j,(variant,goal) in enumerate(rng.sample(arm_goals,len(arm_goals))):
                pair=digest(serial([group,goal]))[:20]
                rows.append(dict(slot=digest(serial([pair,variant]))[:20],role='closure_nominal',
                        ordinal=j,group=group,match=pair,draw=draw,jitter=jitter,mode=family,
                        layout=cfg['layouts'][draw%2],goal=goal,gap=16 if family=='flat2' else None,
                        arm='P1',variant=variant,gate='checked' if variant=='candidate' else 'legacy'))
    check(len(rows)==84*len(allowed)==len({r['slot'] for r in rows}),'Budget changed')
    return rows

def scope():
    verify(ROOT,load(REG)['sources'])
    audit.sources(True)
    table=audit.lineage()
    audit.archive(table,True)
    jobs=audit.assignments(table)
    t,e=audit.lock(jobs,True)
    allowed=audit.result(jobs,t,e,True)
    check(not SCOPE.exists() and not SCHEDULE.exists(),'No repeat')
    seen=prior()|{tuple(r['jitter']) for r in load(LEDGER)['rows']}
    rows=assign(allowed,load(PLAN),load(PROTOCOL),seen)
    if rows:
        publish(SCHEDULE,dict(source=digest(FINAL),protocol=digest(REG),rows=rows))
    publish(SCOPE,dict(verification=digest(FINAL),protocol=digest(REG),eligible=allowed,
          schedule=digest(SCHEDULE) if rows else None,n=len(rows),confirmation=False,
          independent_control_enrollment=False,allow_live_switch=False,allow_archives=False))
    print('Eligible families',allowed,'nominal starts allocated',len(rows))

if __name__=='__main__':
    {'register':register,'scope':scope}[sys.argv[1]]()
