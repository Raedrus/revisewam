"""Rebuild the paired visual experiment from sealed evidence. Read-only, never collects data."""
from pathlib import Path
from collections import Counter
import sys
import argparse
import json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from handoff.check_v22_release import verify
from training.revision_v223 import collect as c,readout as stats
from training.revision_v2.contracts import ROOT,check,load,digest,serial
from training.revision_v223.readout import P,PLAN,Z


def audit(skill,meta,sources,seeds):
    data=load(P/(skill+'.json'))
    j=data['skill']
    check(j==('grasp','carry').index(skill) and data['lock']==digest(P/'frozen-vision.json') and
          data['index']==digest(P/'validation-packets.json'),'Detached model')
    r=data['result']
    check(set(r['table'])=={f'{m}-{seed}' for seed in seeds for m in load(PLAN)['variants']}
          and all(meta[k]==r[k] for k in ('screen','episodes','assigned','windows','refresh')),
          'Missing arm or changed result')
    lengths={x['slot']:x['lengths'][j]-8 for x in sources if x['lengths'][j]>=9}
    check(len(lengths)==r['episodes'] and r['assigned']==28 and sum(lengths.values())==r['windows'],
          'Missing windows')
    def arm(name,seed,group):return r['table'][f'{name}-{seed}']['parents'][str(group)]
    for item in r['table'].values():
        check(set(item['slots'])==set(lengths) and
              sum(x['refresh'] for x in item['slots'].values())==r['refresh'],'Missing observations')
        for key,cell in item['slots'].items():
            n=lengths[key]
            f=cell['refresh']
            v=cell['through']
            check(cell['n']==v[0]==n and len(v)==5 and sorted(v,reverse=True)==v and v[-1]>=0
                  and cell['refresh_ok']+cell['cached_ok']==v[1] and 0<=cell['refresh_ok']<=f
                  and 0<=cell['cached_ok']<=n-f and 0<=cell['mae']<=2,'Invalid action match')
    for mode,refs in r['comparisons'].items():
        for ref,x in refs.items():
            diff=[]
            thirds=[]
            for seed in seeds:
                cells=[]
                for group in range(4):
                    a,b=arm(mode,seed,group),arm(ref,seed,group)
                    z=x['rows'][str(seed)][str(group)]
                    n=z['n']
                    u,v=a['refresh_ok'],b['refresh_ok']
                    check(n==a['refresh']==b['refresh'] and z['gained']-z['lost']==u-v
                          and 0<=z['gained']<=min(u,n-v) and 0<=z['lost']<=min(v,n-u)
                          and z['diff']==(u-v)/n,'Different pairs')
                    cells.append((u-v)/n)
                    change=(a['through'][2]-b['through'][2])/a['n']
                    check(abs(change-z['third'])<1e-12,'Changed veto')
                    thirds.append(change)
                diff.append(cells)
            v=np.asarray(diff)
            groups=v.mean(0)
            interval=np.quantile(groups[np.indices((4,4,4,4)).reshape(4,-1)].mean(0),[.025,.975])
            check(np.allclose(interval,x['interval'],atol=1.e-11,rtol=0) and x['parents']==groups.tolist()
                  and x['seeds']==v.mean(1).tolist() and abs(v.mean()-x['mean'])<1e-12
                  and abs(np.mean(thirds)-x['third'])<1e-12 and
                  x['positive']==bool((v.mean(1)>0).all() and (groups>0).sum()>=3),'Different effect')
    for k,passed in r['screen'].items():
        x=r['comparisons'][k]
        check(passed==(x['hold']['positive'] and x['prior' if k=='plain' else 'plain']['positive']
                        and x['hold']['third']>=0),'Different threshold')


def validate(full=False):
    config=load(PLAN)
    a,f,l,h,r,arc,pack,alert=[load(P/(x+'.json')) for x in ('motion-authority','fit-authority',
       'frozen-vision','validation-packets','comparison','archive-authority','archive-manifest','capture-audit')]
    for obj,name in [(a,'sources'),(f,'hashes'),(arc,'sources')]:verify(ROOT,obj[name],full)
    book=c.ledger.authorize(c.CYCLE,c.history(),use='screen')
    rows=load(c.SCHEDULE)['rows']
    allocation=load(c.ledger.signed(c.CYCLE))
    check(all(not config[k] for k in ('promotion','task_fit','external','confirmation'))
          and all(not r[k] for k in ('promotion','external','seating','routing','confirmation'))
          and not l['promotion'] and not h['training'],'New claim or permission')
    check(allocation['plan']==digest(PLAN) and allocation['rows']==digest(serial(rows)) and
          allocation['bundle']==a['actor']==config['actor'] and
          a['created']<min(s.begun for s in book.sources.values()) and
          max(s.finished for s in book.sources.values())<f['created']<l['time']<h['created']<r['created']
          and l['authority']==digest(P/'fit-authority.json') and h['models']==r['lock']==digest(P/'frozen-vision.json')
          and r['index']==digest(P/'validation-packets.json') and h['head']==book.head,'Broken chronology')
    check(len(rows)==len(h['rows'])==len(book.sources)==28 and len(book.parents)==4
          and Counter((x['draw'],tuple(x['goal'])) for x in rows)==Counter(
               (i,tuple(action)) for i in range(4) for action in config['actions']),'Roster changed')
    for x,y in zip(rows,h['rows'],strict=True):
        k=x['slot']
        check(y['slot']==k and y['draw']==x['draw'] and y['role']==x['role']=='A_valid'
              and book.slots[k].parent==x['group'] and y['seal']==book.sources[k].payload
              and book.slots[k].preparation==digest(serial(x['jitter']))
              and y['writes']==sum(y['lengths']) and y['calls'] in (y['writes'],y['writes']+1),
              'Different episode')
    check(sum(x['calls'] for x in h['rows'])==alert['calls'] and sum(x['writes'] for x in h['rows'])==alert['writes']
          and sum(x['frames'] for x in h['rows'])==alert['captures'] and not alert['primary_removed'],'Lost start')
    params=load(ROOT/'plans/revision-v223-visual-fit.json')
    check(len(l['models'])==params['fits']==30 and params['seeds']==config['seeds'],'Fit count')
    for j in (0,1):
        for seed in config['seeds']:
            pair=[l['models'][f'{j}-{seed}-{name}'] for name in params['variants']]
            check(all(len({v[k] for v in pair})==1 for k in ('batches','initial','actor','prior','episodes','examples'))
                  and all(v['trace'][-1]['update']==params['updates']==480 for v in pair),'Unmatched fit')
    for k,meta in r['results'].items():audit(k,meta,h['rows'],config['seeds'])
    for rows_,path in zip(stats.rates(alert),(stats.REPORT,stats.DIFFERENCES),strict=True):
        check(stats.encode(rows_)==path.read_bytes(),'CSV changed')
    check(pack['authority']==digest(P/'archive-authority.json') and not pack['reader_applied']
          and not pack['trained'] and not pack['eligible'] and len(pack['rows'])==len(arc['rows'])==42
          and len({x['parent'] for x in pack['rows']})==3,'Unqualified reuse')
    check(pack['coverage']=={k:sum(k in x['packets'] for x in pack['rows']) for k in ('reset','lift','arrival')},
          'Archive coverage')
    for row,source in zip(pack['rows'],arc['rows'],strict=True):
        x=source['lineage']
        check(row['slot']==x['slot'] and row['parent']==x['parent'] and source['draw'] in (0,2,4)
              and x['role']=='A_fit' and x['slot'] not in book.sources and x['source']==row['seal']
              and row['packets']['reset']['tick']==0,'Mixed source roles')
    if full:
        from training.revision_v223 import archive,packets,evaluate
        check(stats.warning_audit()==alert,'Capture alerts changed')
        packets.run(True)
        evaluate.run('verify')
        archive.build(True)
    summary=dict(fits=len(l['models']),starts=len(h['rows']),calls=alert['calls'],writes=alert['writes'],
           frames=alert['captures'],results=r['results'],staged=pack['coverage'],promoted=False,task_credit=False)
    if (P/'verification.json').exists():
        receipt=load(P/'verification.json')
        verify(ROOT,receipt['artifacts'],full)
        check(receipt['summary']==summary,'Changed verdict')
    return summary


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--full',action='store_true')
    print(json.dumps(validate(cli.parse_args().full),sort_keys=True))
