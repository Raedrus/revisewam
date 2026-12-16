"""Recompute the Phase C development statistics from per-episode receipts. No training."""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from handoff.check_v22_release import verify
from training.revision_v222 import metrics
from training.revision_v2.contracts import ROOT,check,load,digest,serial
from training.revision_v222.metrics import P,PLAN


def audit_windows(meta,key,held,seeds):
    path=P/(key.lower()+'-windows.json')
    report=load(path)
    j={'GRASP':0,'CARRY':1}[key]
    check(report['freeze']==digest(P/'frozen-models.json') and report['held']==digest(P/'held-packets.json')
          and report['skill']==key and digest(path)==meta['evidence'],'Unbound predictions')
    data=report['result']
    raw=data['episodes']
    required={row['meta']['lineage']['slot']:(row['meta']['draw'],row['lengths'][j]-8)
              for row in held if row['lengths'][j]}
    check(meta['assigned']==len(held)==56 and meta['available']==len(raw) and set(raw)==set(required)
          and all(raw[slot]['windows']==n>0 for slot,(_,n) in required.items()),'Missing trajectory')
    cohorts={k:[raw[x] for x in raw if required[x][0]==int(k)] for k in data['parents']}
    cohorts['overall']=list(raw.values())
    arms=set(data['overall']['arms'])
    check(set(data['parents'])=={'8','9','10','11'} and len(arms)==16 and set(data['mask_hashes'])==arms
          and meta['windows']==data['overall']['windows'],'Changed panel')
    for name,units in cohorts.items():
        g=data['overall'] if name=='overall' else data['parents'][name]
        check(g['episodes']==len(units) and set(g['arms'])==arms and
              all(g[k]==sum(u[k] for u in units) for k in ('windows','refreshed')),'Window totals')
        for arm in arms:
            record=g['arms'][arm]
            through=np.array([u['arms'][arm]['through'] for u in units])
            check(through.shape==(len(units),5) and (through>=0).all() and (np.diff(through)<=0).all()
                  and all(u['windows']>=v[0] for u,v in zip(units,through))
                  and through.sum(0).tolist()==record['through'],'Noncausal prefix')
            check(record['cached']+record['on_refresh']==record['through'][1] and
                  all(record[k]==sum(u['arms'][arm][k] for u in units) for k in ('cached','on_refresh'))
                  and 0<=record['on_refresh']<=g['refreshed']
                  and 0<=record['cached']<=g['windows']-g['refreshed'],'Camera split')
            for field in ('arm_mrad','finger_mm'):
                estimate=sum(u['windows']*u['arms'][arm][field] for u in units)/g['windows']
                check(abs(record[field]-estimate)<1e-10 and estimate>=0,'One-step error')
    for name,c in data['contrasts'].items():
        differences=[]
        for seed in seeds:
            results=[]
            for group in ('8','9','10','11'):
                totals=data['parents'][group]
                x=totals['arms'][f'corrected-{seed}']['through'][1]
                y=totals['arms'][name if name in arms else f'{name}-{seed}']['through'][1]
                z=c['rows'][str(seed)][group]
                n=z['windows']
                check(n==totals['windows'] and z['gained']-z['lost']==x-y and z['change']==(x-y)/n
                      and 0<=z['gained']<=min(x,n-y) and 0<=z['lost']<=min(y,n-x),'Unpaired comparison')
                results.append(z['change'])
            differences.append(results)
        a=np.array(differences)
        per_seed=a.mean(1)
        per_parent=a.mean(0)
        samples=np.indices((4,4,4,4)).reshape(4,-1)
        interval=np.quantile(per_parent[samples].mean(0),[.025,.975])
        check(np.allclose(c['interval'],interval,atol=1e-12,rtol=0) and c['per_seed']==per_seed.tolist()
              and c['per_parent']==per_parent.tolist() and abs(c['mean']-a.mean())<1e-12 and
              c['favorable']==bool((per_seed>0).all() and (per_parent>0).sum()>=3 and a.mean()>0),
              'Different parent verdict')
    for field,refs in [('action_signal',('old','masked')),('nonlinear_gain',('tracking','linear_only'))]:
        check(data[field]==meta[field]==all(data['contrasts'][k]['favorable'] for k in refs),'Incorrect claim')


def validate(full=False):
    cfg=load(PLAN)
    a,f,h,v,u,i,c=[load(P/(k+'.json')) for k in ('authority','frozen-models','held-packets','veto-amendment',
                                           'veto-receipt','eligibility','comparison')]
    verify(ROOT,a['sources'],full)
    verify(ROOT,v['sources'],full)
    verify(ROOT,i['hashes'],full)
    check(a['created']<f['time']<v['created']<h['created']<c['created'] and
          digest(PLAN)==a['plan'] and c['authority']==v['authority']==f['authority']==digest(P/'authority.json')
          and c['freeze']==v['models']==h['models']==digest(P/'frozen-models.json')
          and c['index']==digest(P/'held-packets.json') and u['plan']==digest(P/'veto-amendment.json'),
          'Chronology or locks')
    check(not any(c[k] for k in ('live','task_evidence','intervention','promotion','confirmation'))
          and not any(a[k] for k in ('live','external','selection')) and not h['update'] and
          not any(f[k] for k in ('live','external','promotion')),'Privilege or promotion')
    held=h['rows']
    fit=a['fit']
    check({x['draw'] for x in fit}==set(cfg['fit'])==set(range(6)) and
          {x['meta']['draw'] for x in held}==set(cfg['diagnostic'])==set(range(8,12)) and
          len(fit)==84 and len(held)==56 and len(f['models'])==12,'Unbalanced roster')
    rows=[*fit,*(x['meta'] for x in held)]
    check(len({x['lineage']['slot'] for x in rows})==len({x['lineage']['source'] for x in rows})==140 and
          len({x['lineage']['parent'] for x in rows})==len({(x['draw'],x['lineage']['parent']) for x in rows})==10
          and all(x['lineage']['role']=='A_fit' for x in rows),'Duplicate or crossed trajectory')
    for r,reg in zip(held,a['diagnostic'],strict=True):
        unit=r['meta']
        line=unit['lineage']
        check((line['slot'],line['parent'],unit['draw'],unit['goal'],line['source'])==
              (reg['slot'],reg['parent'],reg['draw'],reg['goal'],reg['seal']),'Wrong episode')
    check(u['slot']==v['slot'] and u['applied']==227 and u['proposals']==228 and u['windows']==219 and
          u['final_consecutive']==5 and not u['replacement'] and not u['fit'] and
          any(x['meta']['lineage']['slot']==u['slot'] and x['sha']==u['packet']
              and x['lengths']==[227,0] for x in held),'Veto missing')
    check(i['eligibility']['routing_fit_eligible']==i['eligibility']['old_placement_p1_eligible']==0
          and i['eligibility']['opportunity_for_training']==0 and not i['eligibility']['live'],'Role drift')
    for j,skill in enumerate(cfg['skills']):
        for seed in cfg['seeds']:
            pair=[f['models'][f'{j}-{seed}-{tag}'] for tag in ('corrected','masked')]
            check(all(pair[0][k]==pair[1][k] for k in ('initial','samples','actor','episodes','ticks'))
                  and all(x['trace'][-1]['update']==480 and x['episodes']==[84,80][j] for x in pair),
                  'Unequal budgets')
        audit_windows(c['results'][skill],skill,held,cfg['seeds'])
    for table,items in zip((metrics.TABLE,metrics.PAIRED),metrics.records(),strict=True):
        check(table.read_bytes()==metrics.render(items),'Summary table drift')
    if full:
        from training.revision_v222 import assess,readiness,veto_receipt
        check(readiness.inventory()==i and veto_receipt.normalized()==u,'Local provenance drift')
        assess.run('verify')
    result=dict(results=c['results'],fits=len(f['models']),held=len(held),live=False,promotion=False,
                task_evidence=False,confirmation=False)
    if (P/'verification.json').exists():
        receipt=load(P/'verification.json')
        verify(ROOT,receipt['artifacts'],full)
        check(receipt['summary']==result,'Published result mismatch')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full',action='store_true')
    args=parser.parse_args()
    print(json.dumps(validate(args.full),sort_keys=True))
