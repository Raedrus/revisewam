"""Check M2 closure from immutable records. No Isaac Sim, Torch or task scores."""
import argparse
from collections import Counter
from math import dist, isclose
from statistics import median
from pathlib import Path
import random
if __package__:
    from .check_extension21 import ROOT, R, OUT, need, load, report, raw, sha, lineage
else:
    from check_extension21 import ROOT, R, OUT, need, load, report, raw, sha, lineage

M=ROOT/'reports/revision-v21-closure-20261214'
N=ROOT/'outputs/revision-v21-closure-20261214'
PLAN=ROOT/'plans/revision-v21-closure.json'
A2=ROOT/'plans/revision-v21-closure-handoff.json'

def read(k):
    return load(M/(k+'.json'))

def bound(x,k,name):
    need(x[k]==sha(M/(name+'.json')),'Changed '+name)

def sources(local):
    count=missing=0
    for name in ['A1-register','A1-visibility-authority','A2-authority','A2-read-authority']:
        a=read(name)
        need(a['confirmation'] is False,'Wrong scope')
        for k,h in a['sources'].items():
            f=ROOT/k
            need(ROOT in f.resolve().parents,'External file')
            if not local and k.startswith('outputs/') and not f.exists():
                missing+=1
                continue
            need(sha(f)==h,'Changed source '+k)
            count+=1
    print('Sources verified',count,'not included local files',missing)

def index(rows,key):
    table={r[key]:r for r in rows}
    need(len(rows)==len(table),'Duplicated observations')
    return table

def archive(table,local):
    p=read('A1-predictions')
    d=read('A1-decision')
    v=read('A1-visibility')
    bound(p,'registered','A1-register')
    bound(d,'locked','A1-predictions')
    bound(v,'authority','A1-visibility-authority')
    need(read('A1-register')['registered_ns']<p['locked_ns']<d['decided_ns'] and
         d['sensor_record']==sha(R/'actor_qualify.json'),'A1 invalid chronology')
    cal=report('opening-fit')['delta_mm']
    placement=index(report('actor_qualify')['rows'],'slot')
    obs=index(p['rows'],'slot')
    vis=index(v['rows'],'slot')
    need(len(obs)==42 and set(placement)==set(obs)==set(vis),'A1 cohort')
    for i,r in obs.items():
        need(table[i]['role']=='actor_qualify' and r['seal']==placement[i]['seal'] and
             vis[i]['H2']==r['H2']['checked'] and vis[i]['goal']==table[i]['goal'],'Wrong archived start')
        for k,w in cal.items():
            need(isclose(sum(a*b for a,b in zip(r['x'],w,strict=True)),r['delta'][k],abs_tol=1.e-8),'Changed advice')
        need(r['allowed']==(abs(r['delta']['conditioned'])<=12) and
             isclose(r['increment'],r['delta']['conditioned']-r['delta']['arrival'],abs_tol=1.e-8),'Changed limit')
        if local:
            path=OUT/'slots'/i
            need(sha(path/'seal.json')==r['seal'] and sha(path/'arrival-wrist.png')==vis[i]['png'],'A1 image drift')
    seen=[]
    for s in d['rows']:
        g=s['goal']
        keys=[i for i in obs if table[i]['goal']==g]
        eligible=[i for i in keys if obs[i]['allowed']]
        wins=[i for i in keys if placement[i]['Y'] is True]
        ranges=[obs[i]['delta']['conditioned'] for i in keys]
        need(len(keys)==6 and len(eligible)==s['eligible'] and s['delta_range']==[min(ranges),max(ranges)]
             and len(wins)==s['old_wins'] and len(set(wins)-set(eligible))==s['would_stop_prior_win']
             and s['old_h2_accept']==sum(obs[i]['H2']['checked'] is True for i in keys)
             and s['old_legacy_accept']==sum(obs[i]['legacy'] is True for i in keys)
             and s['racks']==sorted({table[i]['layout'] for i in eligible}),'Archive comparison')
        if len(s['racks'])==2:seen.append(tuple(g))
    need([r['goal'] for r in d['rows']]==load(PLAN)['goals'] and d['no_placement']
         and d['handoff_screen'] and (0,13) in seen and len(seen)>1,'Ineligible A2')
    print('A1 archived starts',len(obs),'within limit',sum(r['allowed'] for r in obs.values()))

def assignments(table):
    a=read('A2-authority')
    ledger=read('A2-assignments')
    need(not a['allow_place'] and ledger['plan']==sha(A2) and not load(PLAN)['training'],'Scope drift')
    new=index(ledger['rows'],'slot')
    previous={tuple(r['jitter']) for r in table.values()}
    need(len(new)==112 and not set(new).intersection(table) and len(table)==2126,'Reused allocation')
    need(not {r['group'] for r in new.values()} & {r['group'] for r in table.values()},'Parent reuse')
    cfg=load(A2)
    rng=random.Random(cfg['seed'])
    need(len({r['group'] for r in new.values()})==4,'Group count')
    for j in range(4):
        jitter=tuple(round(rng.uniform(-s,s),4) for s in (2,3,4))
        need(jitter not in previous,'Jitter reused')
        previous.add(jitter)
        for layout in cfg['layouts']:
            pairs=[(m,g) for m in cfg['modes'] for g in load(PLAN)['goals']]
            rows=[r for r in new.values() if r['draw']==j and r['layout']==layout]
            need(len(rows)==14 and len({r['group'] for r in new.values() if r['draw']==j})==1,'Invalid grouping')
            for order,(r,(mode,goal)) in enumerate(zip(rows,rng.sample(pairs,14),strict=True)):
                need(tuple(r['jitter'])==jitter and (r['mode'],r['goal'])==(mode,goal) and
                     r['role']==cfg['role'] and r['ordinal']==order and r['gap']==(16 if mode=='flat2' else None),
                     'Allocation mismatch')
    print('A2 disjoint draws',len(new),'across 4 independent reset groups')
    return new

def lock(jobs,local):
    p=read('A2-predictions')
    bound(p,'reader','A2-read-authority')
    bound(p,'authority','A2-authority')
    r=read('B2-command-replay')
    bound(r,'source','A2-predictions')
    need(read('A2-read-authority')['registered_ns']<p['locked_ns']<r['locked_ns'] and r['dispatched']==0,
         'Late lock or premature dispatch')
    a=index(p['attempts'],'id')
    t=index(p['terminal'],'id')
    e=index(p['interior'],'id')
    scans=index(p['scans'],'id')
    commands=index(r['rows'],'id')
    need(set(jobs)==set(a)==set(scans) and set(t)=={i for i in a if a[i].get('arrival') is not None}
         and set(commands)==set(e),'Missing data')
    if local:
        need({folder.name for folder in (N/'handoff/slots').iterdir()}==set(jobs),'Unexpected execution')
    calibration=report('gate-isolation')['rows'][0]['calibration']
    for i,b in a.items():
        if local:
            f=N/'handoff/slots'/i
            raw(f,b['seal'])
            start=load(f/'started.json')
            need(start['slot']==i and start['authority']==p['authority'] and
                 read('A2-authority')['registered_ns']<start['started_ns']<p['locked_ns'],'Bad start')
            need(not (f/'settled-workspace.png').exists(),'Unexpected settlement')
        if i in t:
            z=t[i]
            h=z['checked']
            if h['accepted'] is True:
                need(z['isolated']['verified'] and h['before_projection'] is True and
                     z['isolated']['distance']+z['isolated']['radius']<=10 and h['validity']==[1.,1.,0.],
                     'Unsupported admission')
            need(z['isolated']['calibration']==calibration and z['seal']==b['seal'] and z['tick']==b['arrival']==b['issued'] and z['sample']=='arrival'
                 and z['isolated']['checked']==z['checked']['accepted'] and abs(b['correction'])<=12,
                 'Terminal decision or correction changed')
        near=b['near']
        calls=scans[i]['calls']
        need(len(near)<=12 and sorted(set(near))==near and
             [x['tick'] for x in calls]==near[:len(calls)] and all(x['isolated']['calibration']==calibration and x['id']==i and x['seal']==b['seal']
              and x['sample']=='near'+str(x['tick']) for x in calls),'Noncausal scan')
        accepted=[j for j,x in enumerate(calls) if x['isolated']['checked'] is True]
        need(accepted==([len(calls)-1] if accepted else []) and (accepted or len(calls)==len(near)),
             'Did not stop at first positive')
        need((i in e)==bool(accepted and calls[-1]['tick']<b['issued']),'Wrong interior eligibility')
        if i in e:
            need(e[i]==calls[-1] and commands[i]['tick']==e[i]['tick'] and commands[i]['seal']==b['seal'],
                 'Unbound comparison')
    print('A2 attempts',len(a),'terminal',len(t),'B2 unexecuted comparisons',len(e))
    return t,e

def result(jobs,t,e,local):
    s=read('A2-decision')
    bound(s,'locked','A2-predictions')
    bound(s,'commands','B2-command-replay')
    need(not s['confirmation'] and not s['deployment'] and s['decided_ns']>read('B2-command-replay')['locked_ns'],
         'Decision order')
    if local:
        d=N/'blinded/natural_and_interior'
        need(sha(d/'reference.json')==s['reference'] and sha(d/'votes.json')==s['votes'],'Blind record drift')
        ref=load(d/'reference.json')
        need(ref['votes']==s['votes'] and load(d/'votes.json')['panels']==sha(d/'panels.json'),'Unbound review')
        for name,h in load(d/'panels.json').items():
            need(Path(name).name==name and sha(d/name)==h,'Changed anonymous panel')
        def evidence(rows):
            unique={(x['id'],x['tick']):{key:x[key] for key in ('pose','valid','reason','held','sample','seal')}
                    for x in rows}
            need(len(unique)==len(rows),'Duplicate reference')
            return unique
        need(evidence(ref['rows'])==evidence(s['rows']+s['early']),'Reference drift')
    for table,rows in [(t,s['rows']),(e,s['early'])]:
        need(set(index(rows,'id'))==set(table),'Incorrect readback')
        for r in rows:
            i=r['id']
            need(all(r[k]==v for k,v in table[i].items()) and
                 all(r[k]==jobs[i][k] for k in ('group','mode','layout','goal')),'Post-lock drift')
    rule=load(ROOT/'plans/revision-v21-handoff.json')['qualification']
    eligible=[]
    for family in ('free','flat2'):
        for layout in ('both','IO','OI'):
            def match(r):
                return r['mode']==family and layout in ('both',r['layout'])
            st=s['stats'][family][layout]
            sub=[z for z in s['rows'] if match(z)]
            measured=[z for z in sub if z['pose']]
            good=[z for z in sub if z['valid'] is True]
            bad=[z for z in sub if z['valid'] is False]
            unknown=[z for z in sub if z['valid'] is None]
            need(st['starts']==sum(map(match,jobs.values())) and sum(st['status'].values())==st['starts'],'Lost start')
            for k,fn in [('always',lambda z:True),('legacy',lambda z:z['incumbent']),('H2',lambda z:z['checked']['accepted'])]:
                w=st[k]
                count=lambda xs:sum(fn(z) is True for z in xs)
                need([w[x] for x in ('reached','valid','invalid','accepted_valid','false_accept','unknown_accepted',
                    'unsupported','references','groups')]==[len(sub),len(good),len(bad),count(good),count(bad),count(unknown),
                    sum(fn(z) is None for z in sub),len(measured),len({z['group'] for z in measured})],'Bad handoff counts')
                need(w['coverage']==(count(good)/len(good) if good else None),'Wrong coverage')
            w=st['H2']
            errors=[dist(z['pose']['centre_mm'],z['checked']['centre_mm']) for z in measured]
            need((not errors and w['median_mm'] is None) or (errors and isclose(median(errors),w['median_mm'])),'Median')
            for fault in ('blackout','truncate','occlude'):
                need(w['rejection'][fault]==(sum(z['checked'][fault] is not True for z in sub)/len(sub) if sub else None),
                     'Fault rejection')
            passed=bool(len(measured)>=rule['min_reference_per_family'] and w['groups']>=rule['min_draws_per_family']
                and len(bad)>=rule['min_known_invalid'] and w['false_accept']<=rule['max_false_accept']
                and w['unknown_accepted']==0 and (w['coverage'] or 0)>=rule['min_coverage_given_reference']
                and w['median_mm']<=rule['max_center_median_mm'] and w['rejection']['blackout']>=rule['min_blackout_reject'])
            need(passed==w['passed'],'Admission changed')
            if layout=='both':
                print(family,'admitted for additional testing',passed,'known invalid',len(bad),'unknown',len(unknown))
                if passed:eligible.append(family)
    need(s['eligible']==eligible,'Unauthorized scope')
    return eligible

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--local',action='store_true')
    p.add_argument('--through',choices=('registration','lock','decision'),default='decision')
    args=p.parse_args()
    sources(args.local)
    table=lineage()
    archive(table,args.local)
    jobs=assignments(table)
    if args.through=='registration':return
    term,early=lock(jobs,args.local)
    if args.through=='lock':return
    result(jobs,term,early,args.local)
    print('No confirmation authority.')

if __name__=='__main__':
    main()
