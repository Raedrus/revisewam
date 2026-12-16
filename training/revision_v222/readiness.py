"""Read-only inventory of declared experience. No outcome table supplies fit permission."""
from collections import Counter
from pathlib import Path
import sys
from training.revision_v22 import roles,reviewer
from training.revision_v221b import screen
from .sources import ROOT,REPORT,PARENT,AUTH,check,digest,load,publish,hashes,verify,serial

OUT=REPORT/'eligibility.json'
RELEASE=ROOT/'reports/revision-v22-release-20261215'
TASK_ROLES={'A_fit','B_old_fit','B_new_fit','route_fit'}
CURRENT=ROOT/'outputs/revision-v21-20261214/actors/bundle.json'


def covered():
    # A bounded inventory. Resolve any newly registered source separately.
    legacy=sorted((roles.OLD/'cohorts').glob('*/schedule.json'))
    panels=sorted(f for family in ('revision-v21-20261214','revision-v21-closure-20261214',
             'revision-v21-repair-20261214','revision-v22-20261215')
             for f in (ROOT/'reports'/family).glob('*-assignments.json'))
    signed=sorted(RELEASE.glob('*-allocation.json'))
    return legacy,panels,signed


def role_count(rows):
    return dict(sorted(Counter(str(r.get('role','unspecified')) for r in rows).items()))


def inventory():
    a=load(PARENT)
    base=roles.ACTOR/'bundle.json'
    legacy=load(base)
    actors=load(CURRENT)
    verify(base.parent,legacy)
    verify(CURRENT.parent,actors)
    members={k:v for k,v in actors.items() if k.startswith('P1-')}
    check(len(members)==3 and a['actor']==digest(CURRENT) and a['baseline']==digest(base)
          and a['reviewer']==reviewer.verify_reviewer() and a['role']=='opportunity_dev'
          and a['bundle']==digest(serial([a['actor'],a['baseline'],'P1',a['reviewer']]))
          and legacy['place.pt'] not in members.values(),'Version mismatch')
    frozen=load(AUTH)
    check(frozen['plan'] and load(roles.ARCHIVE)['description']['actor']==a['baseline'],'Wrong archive')
    books=[*screen.history(),screen.authorized()]
    old,reports,alloc=covered()
    check(len(books)==len(alloc)==19,'Changed ledger history')
    slots={s for b in books for s in b.slots}
    charge=set()
    rows={}
    for group,files,key in [('historical',old,'rows'),('other_development',reports,'rows'),
                            ('signed',alloc,'allocations')]:
        for f in files:
            data=load(f)
            entries=data[key] if isinstance(data,dict) else data
            counts=role_count(entries)
            if group=='signed':
                check(not any(r['slot'] in charge for r in entries),'Repeated charge')
                charge.update(r['slot'] for r in entries)
            if f!=roles.ARCHIVE:
                check(not TASK_ROLES.intersection(counts),'New task role requires review')
            rows[str(f.relative_to(ROOT))]=dict(family=group,roles=counts)
    check(slots==charge and len(slots)==1592,'Missing allocation')
    enrolled={r['lineage']['slot'] for r in frozen['fit']}|{r['slot'] for r in frozen['diagnostic']}
    check(len(enrolled)==140 and not slots & enrolled,'Reused sources')
    arc=load(roles.ARCHIVE)['rows']
    counts=role_count(arc)
    check(counts=={'A_fit':168,'A_valid':56,'B_old_fit':96,'B_old_valid':32},'Archive roles changed')
    check(enrolled<={r['slot'] for r in arc if r['role']=='A_fit'},'Unapproved dynamics source')
    role_tally=Counter()
    for value in rows.values():
        if value['family']=='signed':role_tally.update(value['roles'])
    check(role_tally['opportunity_dev']==224,'Missing opportunity cohort')
    return dict(scope='Known historical archive, declared development assignments and 19 signed cohorts only.',
          hashes=hashes([*old,*reports,*alloc,base,CURRENT,AUTH,PARENT,Path(__file__).resolve()]),
          schedules=rows,signed=dict(roles=dict(role_tally),cohorts=len(books),slots=len(slots)),
          policies=dict(baseline=a['baseline'],p1_bundle=a['actor'],grasp=legacy['grasp.pt'],
               carry=legacy['carry.pt'],excluded_place=legacy['place.pt'],required_p1=members,reviewer=a['reviewer']),
          eligibility=dict(motion_fit=len(frozen['fit']),motion_held=len(frozen['diagnostic']),
               opportunity_for_training=0,old_placement_assigned=counts['B_old_fit'],old_placement_p1_eligible=0,
               routing_fit_eligible=0,new_placement_fit_open=False,live=False,confirmation=False),
          reasons=['BC05 PLACE and P1 have distinct weight sets. No relabeling of the old preparation role.',
                   'No dedicated route_fit assignment in the audited schedules. Motor trials cannot replace it.',
                   'Candidate B has no full family qualification or standalone reviewer clearance.',
                   'A future reader must qualify an archive for its own use. No 2.2.2 role is repurposed.'])


if __name__=='__main__':
    value=inventory()
    if sys.argv[1:]==['record']:publish(OUT,value)
    elif sys.argv[1:]==['verify']:check(serial(value)==serial(load(OUT)),'Eligibility drift')
    else:raise ValueError('Unknown operation')
    print(value['eligibility'])
