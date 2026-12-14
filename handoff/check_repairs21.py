"""Read-only, standard-library reproduction of the two sensor repair decisions."""
from collections import Counter,defaultdict
import argparse,hashlib,json,math,random
from statistics import mean,median
if __package__:
    from .check_closure21 import ROOT,OUT,M,lineage,assignments,need,load,sha,raw
else:
    from check_closure21 import ROOT,OUT,M,lineage,assignments,need,load,sha,raw

R=ROOT/'reports/revision-v21-repair-20261214'
O=ROOT/'outputs/revision-v21-repair-20261214'
A=('arrival','conditioned','local')
F=('partial','full','H2')
TRAIN=ROOT/'plans/revision-v21-repair.json'
METHOD=ROOT/'plans/revision-v21-repair-method.json'
HAND=ROOT/'plans/revision-v21-partial.json'

def read(name):
    return load(R/(name+'.json'))

def bound(r,k,name):
    need(r[k]==sha(R/(name+'.json')),'Broken link '+name)

def near(a,b):
    return (a is b) if a is None or b is None else math.isclose(a,b,abs_tol=1.e-8,rel_tol=1.e-9)

def unique(rows,key):
    t={r[key]:r for r in rows}
    need(len(t)==len(rows),'Duplicate '+key)
    return t

def digest(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()

def check_sources(local):
    matched=missing=0
    for name in ('practice','calibration','fit','comparison','optics','score'):
        d=read(name+'-authority')
        need(d['confirmation'] is False,'Forbidden role')
        for k,h in d['sources'].items():
            path=ROOT/k
            need(ROOT in path.resolve().parents,'External file')
            if k.startswith('outputs/') and not path.exists() and not local:
                missing+=1
                continue
            need(sha(path)==h,'Changed bound file '+k)
            matched+=1
    context=read('practice-authority')
    for name in ('calibration','comparison'):
        b=read(name+'-authority')
        need(all(context[k]==b[k] for k in ('place','bundles')),'Changed source motor')
    if local:
        for skill in ('grasp.pt','place.pt'):
            need(sha(OUT/'opening/conditioned'/skill)==sha(OUT/'carry/conditioned'/skill)==
                 sha(ROOT/'outputs/revision-v2-20261214/actors/bc05'/skill),'Changed actor')
        need(sha(OUT/'actors/bundle.json')==context['place'],'Changed actor bundle')
        for k,h in load(OUT/'actors/bundle.json').items():
            need(sha(OUT/'actors'/k)==h,'Model mutation')
    print('Source checks',matched,'unavailable local references',missing)

def schedules():
    old=lineage()
    earlier=assignments(old)
    prior={tuple(v['jitter']) for v in [*old.values(),*earlier.values()]}
    slots=set(old)|set(earlier)
    groups={r['group'] for r in [*old.values(),*earlier.values()]}
    goals=load(TRAIN)['goals']
    need(len({tuple(g) for g in goals})==7,'Reduced menu')
    out={}
    for k,role,count,arms,cfg in [('practice','motor_practice',12,['arrival'],TRAIN),
            ('calibration','hand_uncertainty',4,['arrival'],HAND),
            ('comparison','repair_comparison',8,list(A),METHOD)]:
        ledger=read(k+'-assignments')
        need(not load(cfg)['confirmation'] and ledger['plan' if k!='comparison' else 'method']==sha(cfg),'Plan')
        rng=random.Random(load(cfg)['seed'])
        rows=ledger['rows']
        need(len(rows)==count*7*len(arms),'Budget')
        for j in range(count):
            jitter=[round(rng.uniform(-b,b),4) for b in (2,3,4)]
            group=digest([role,jitter])[:20]
            need(tuple(jitter) not in prior and group not in groups,'Parent reuse')
            prior.add(tuple(jitter))
            groups.add(group)
            block=[row for row in rows if row['draw']==j]
            modes=['free','flat2']
            pairs=[(goal,arm) for goal in goals for arm in arms]
            for ordinal,(r,(goal,arm)) in enumerate(zip(block,rng.sample(pairs,len(pairs)),strict=True)):
                pair=digest([group,goal])[:20]
                slot=digest([pair,arm])[:20]
                expected=dict(slot=slot,role=role,variant=arm,goal=goal,draw=j,match=pair,group=group,
                    jitter=jitter,ordinal=ordinal,mode=modes[j//2%2],gap=(16 if j//2%2 else None),layout=['IO','OI'][j%2])
                need(r==expected and slot not in slots,'Start reuse or changed assignment')
                slots.add(slot)
        out[k]=unique(rows,'slot')
    print('New starts',sum(map(len,out.values())),'new parents',len(groups)-len({r['group'] for r in [*old.values(),*earlier.values()]}))
    return out

def check_raw(role,jobs,records,local):
    need(set(jobs)==set(records),'Missing observations '+role)
    if not local:return
    path=O/role/'slots'
    need({f.name for f in path.iterdir()}==set(jobs) and not (path.parent/'audit_only').exists(),'Unexpected start or score')
    for i,r in records.items():
        f=path/i
        raw(f,r['seal'])
        begin=load(f/'started.json')
        need(begin['authority']==sha(R/(role+'-authority.json')) and begin['slot']==i and
             begin['started_ns']>read(role+'-authority')['registered_ns'],'Late allocation')
        meta=load(f/'outcome.json')
        need(meta['source']=='actor' and meta['assistance']==0 and not meta['engineered_control'] and
             'settled' not in meta['boundaries'] and not (f/'settled-comparison.png').exists(),'Unauthorized control')
        need(meta['actor']==read('practice-authority')['place'] and load(f/'command.json')['goal']==jobs[i]['goal'],'Wrong actor')
        if role=='comparison':
            need(meta['adapter']==(read('fit')['model'] if jobs[i]['variant']=='local' else None),'Adapter identity')
            if 'correction_mm' in meta:
                need(near(meta['correction_mm'],r['shifts'][jobs[i]['variant']]),'Runtime change')
        if role=='calibration':
            need('request' not in meta and 'place_entry' not in meta,'Calibration scope')

def reconstruct(jobs,local):
    f=read('fit')
    bound(f,'practice','practice-authority')
    bound(f,'method','fit-authority')
    bound(read('comparison-assignments'),'fit','fit')
    a=unique(f['rows'],'slot')
    check_raw('practice',jobs['practice'],a,local)
    need(read('fit-authority')['registered_ns']<f['locked_ns']<read('worker-check')['checked_ns']<
         read('comparison-authority')['registered_ns'],'Bad fit timing')
    for i,r in a.items():
        need(r['group']==jobs['practice'][i]['group'] and ('before' not in r or r['request']),'Unsupported target')
    model={}
    for name in f['heads']:
        data=[r for r in a.values() if 'arrival' in r and (name=='arrival' or 'before' in r)]
        xy=[[r['x'][0]*(960/18),r['x'][1]*160] for r in data]
        y=[r['arrival'] if name=='arrival' else r['before']-r['arrival'] for r in data]
        groups=[r['group'] for r in data]
        n,p=(18,9) if name=='arrival' else (8,4)
        need(len(xy)>=n and len(set(groups))>=p and
             len({tuple(jobs['practice'][r['slot']]['goal']) for r in data})>=2,'Insufficient observations')
        scores={}
        for width in load(METHOD)['width_px']:
            residuals=[]
            for j,x in enumerate(xy):
                w=[math.exp(-math.dist(x,v)**2/(2*width**2)) if groups[i]!=groups[j] else 0. for i,v in enumerate(xy)]
                residuals.append(abs(sum(b*t for b,t in zip(w,y))/(1+sum(w))-y[j]))
            scores[width]=mean(residuals)
            need(near(scores[width],f['summary'][name]['cv'][str(width)]),'Bad fold')
        model[name]=dict(h=min(scores,key=scores.get),x=xy,y=y)
    need(digest(model)==f['model']==read('comparison-authority')['model']==read('worker-check')['model'],'Kernel reproduction')
    if local:need(sha(O/'calibration.json')==f['model'],'Model changed')
    replay=read('worker-check')
    need(replay['passed'] and min(replay['counts'])>0 and replay['changed']>0 and
         all(abs(r['observed']-r['offset'])<1.e-4 for r in replay['rows']),'Motor replay')
    print('Independent head reconstruction',{k:(len(h['x']),h['h']) for k,h in model.items()})
    return model

def margins(jobs,local):
    d=read('optical-uncertainty')
    bound(d,'rule','optics-authority')
    need(read('optics-authority')['registered_ns']<d['locked_ns'],'Unregistered calibration')
    samples=unique(d['rows'],'id')
    check_raw('calibration',jobs['calibration'],samples,local)
    for k in ('full','partial'):
        s={}
        for i,r in samples.items():
            need(r['group']==jobs['calibration'][i]['group'],'Reused calibration')
            for e in r['errors'].values():
                if e[k] is not None:s[r['group']]=max(s.get(r['group'],0.),e[k])
        need(d['margin'][k]['parents']==s and d['margin'][k]['radius']==(max(s.values()) if len(s)>=3 else None),'Calibration leakage')

def delta(model,x):
    xy=[x[0]*960/18,x[1]*160]
    ans=0.
    for head in model.values():
        w=[math.exp(-math.dist(xy,v)**2/(2*head['h']**2)) for v in head['x']]
        ans+=sum(b*t for b,t in zip(w,head['y']))/(1+sum(w))
    return ans

def locks(jobs,model,local):
    m=read('motor-locked')
    h=read('optical-predictions')
    bound(m,'authority','score-authority')
    bound(h,'calibration','optical-uncertainty')
    bound(h,'rule','optics-authority')
    need(min(m['locked_ns'],h['locked_ns'])>read('score-authority')['registered_ns'],'Missing forecast lock')
    rows=unique(m['rows'],'id')
    check_raw('comparison',jobs['comparison'],rows,local)
    hold=unique(h['rows'],'id')
    need(set(hold)=={i for i,j in jobs['comparison'].items() if j['variant']=='arrival'},'Changed holdout arm')
    prior=load(ROOT/'reports/revision-v21-20261214/opening-fit.json')['delta_mm']
    for i,r in rows.items():
        if i in hold:
            need(r['seal']==hold[i]['seal'] and bool(hold[i]['cases'])==r['reached'],'Missing optical evidence')
        if 'query' not in r:continue
        x=r['query']
        for k,w in prior.items():
            need(near(sum(t*v for t,v in zip([1.,*x],w,strict=True)),r['shifts'][k]),'Original formula')
        need(near(r['shifts']['arrival']+delta(model,x),r['shifts']['local']),'Different local calibration')
        need((abs(r['shifts'][jobs['comparison'][i]['variant']])>12)==(r['status']=='abstain'),'Guard mismatch')
    print('All-start replay',len(rows),'decisions',sum(r['decisions'] for r in rows.values()),'anchor cases',len(hold))
    return rows,hold

def review(jobs,records,hold,local):
    v=read('references')
    d=read('decision')
    bound(v,'motor','motor-locked')
    bound(v,'optics','optical-predictions')
    bound(d,'source','references')
    bound(d,'authority','score-authority')
    need(not any(d[k] for k in ('deployment','confirmation','router')) and
         max(read(k)['locked_ns'] for k in ('motor-locked','optical-predictions'))<v['closed_ns']<d['closed_ns'],
         'Review chronology')
    ref=unique(v['rows'],'id')
    need(set(ref)=={i for i,r in records.items() if r['reached']} and
         all(r['seal']==records[i]['seal'] for i,r in ref.items()),'Missing arrival or seal')
    if local:
        p=O/'manual/repair_validity'
        need(sha(p/'reference.json')==v['original'] and load(p/'reference.json')['rows']==v['rows'] and
             load(p/'reference.json')['votes']==sha(p/'votes.json') and
             load(p/'votes.json')['panels']==sha(p/'panels.json'),'Visual vote drift')
        for k,h in load(p/'panels.json').items():need('/' not in k and sha(p/k)==h,'Altered panel')
    groups=defaultdict(dict)
    for i,r in jobs['comparison'].items():groups[r['match']][r['variant']]=i
    need(len(groups)==56 and all(set(g)==set(A) for g in groups.values()),'Missing comparator')
    passed=lambda i:ref.get(i,{}).get('valid') is True
    stats=d['motor']['totals']
    for name,z in stats.items():
        def select(j):
            if name=='all':return True
            if name=='center':return j['goal']==[0,13]
            mode,side=name.split('_')
            return j['mode']==mode and side in ('both',j['layout'])
        gs=[g for g in groups.values() if select(jobs['comparison'][g['local']])]
        for k in A:
            ids=[g[k] for g in gs]
            arm=z['arms'][k]
            need(arm['n']==len(ids) and arm['valid']==sum(map(passed,ids)) and
                 arm['invalid']==sum(ref.get(i,{}).get('valid') is False for i in ids) and
                 arm['reached']==sum(i in ref for i in ids) and
                 arm['unknown']==sum(i in ref and ref[i]['valid'] is None for i in ids) and
                 arm['range_stop']==sum(records[i]['status']=='abstain' for i in ids),'Wrong numerator')
        for k in A[:2]:
            pair=z['pairs'][k]
            shared=[g for g in gs if records[g['local']]['matched'] and records[g[k]]['matched']]
            need(pair['paired']==len(shared) and
                 pair['gains']==sum(passed(g['local']) and not passed(g[k]) for g in shared) and
                 pair['losses']==sum(passed(g[k]) and not passed(g['local']) for g in shared) and
                 pair['unmatched_protected']==sum(passed(g[k]) for g in gs if g not in shared),'Changed pairing')
        for point in ('arrival','before'):
            common=[g for g in gs if all(records[i]['matched'] and point in records[i] for i in g.values())]
            block=z['common'][point]
            need(block['n']==len(common) and block['parents']==len({jobs['comparison'][g['local']]['group']
                for g in common}),'Missingness changed')
            for k in A:
                need(near(block['mae'][k],mean(abs(records[g[k]][point]) for g in common) if common else None),
                     'Alignment mismatch')
    tests={'range_recovery':stats['all']['arms']['local']['range_stop']<stats['all']['arms']['conditioned']['range_stop'],
           'all_matched':all(records[i]['matched'] for i in records)}
    for side in ('IO','OI'):
        s=stats['flat2_'+side]
        pair=s['pairs']['conditioned']
        tests['gain_'+side]=pair['gains']>pair['losses']
        tests['pre_coverage_'+side]=s['common']['before']['n']>=2
    for label in ('free_both','center'):
        p=stats[label]['pairs']['conditioned']
        tests['retain_'+label]=p['losses']==p['unmatched_protected']==0
    error=stats['flat2_both']['common']['before']['mae']
    tests['pre_error']=error['local'] is not None and error['local']<=error['conditioned'] and error['local']<error['arrival']
    need(tests==d['motor']['tests'] and all(tests.values())==d['motor']['passed'],'Motor decision drift')
    v=d['hand']['stats']
    for k in ('untouched','cover20','cover35','blackout'):
        cases={i:b['cases'][k] for i,b in hold.items() if k in b['cases']}
        measured={i for i in cases if ref[i]['pose'] is not None}
        need(len(cases)==v[k]['n'] and len(measured)==v[k]['reference'],'Changed panel')
        for name in F:
            emitted=lambda i:cases[i][name]['accepted'] is not None
            accepted=lambda i:cases[i][name]['accepted'] is True
            errors=[math.dist(ref[i]['pose']['centre_mm'],cases[i][name]['centre_mm' if name=='H2' else 'center'])
                    for i in measured if emitted(i)]
            h=v[k][name]
            need(len(errors)==h['known_decisions'] and sum(e<=3 for e in errors)==h['within'] and
                 near(h['median'],median(errors) if errors else None) and sum(map(accepted,cases))==h['accept']
                 and sum(map(emitted,cases))==h['decisions'],'Altered coverage')
            for category,expected in [('false_accept',False),('valid_accept',True),('unverified_accept',None)]:
                need(h[category]==sum(accepted(i) and ref[i]['valid'] is expected for i in cases),'Altered admission')
    tests=dict(no_false=not any(r['partial']['false_accept'] for r in v.values()),
               no_blackout=not v['blackout']['partial']['accept'],
               clean_retention=v['untouched']['partial']['valid_accept']>=v['untouched']['H2']['valid_accept'])
    for mode in ('cover20','cover35'):
        tests[mode]=v[mode]['partial']['within']>max(v[mode][k]['within'] for k in ('full','H2'))
    need(tests==d['hand']['tests'] and all(tests.values())==d['hand']['passed'],'Optical decision drift')
    clips={i for i in hold if i in ref and ref[i]['reason']=='housing_clip'}
    transfer=d['transfer']
    need(set(unique(transfer['rows'],'id'))==clips,'Real occlusions missing')
    for name in ('partial','full'):
        rows=[r[name] for r in transfer['rows'] if name in r]
        z=transfer['summary'][name]
        need(z['total']==len(clips) and z['projected']==len(rows) and
             z['consistent']==sum(x['coverage']>=.32 and x['outside_px']<=4. for x in rows),'Reprojection')
    print('Motor screen',d['motor']['passed'],'optical screen',d['hand']['passed'],'no deployment or M5')

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--local',action='store_true')
    cli.add_argument('--through',choices=['fit','locked','all'],default='all')
    args=cli.parse_args()
    check_sources(args.local)
    jobs=schedules()
    model=reconstruct(jobs,args.local)
    margins(jobs,args.local)
    if args.through=='fit':return
    rows,hold=locks(jobs,model,args.local)
    if args.through=='locked':return
    review(jobs,rows,hold,args.local)

if __name__=='__main__':main()
