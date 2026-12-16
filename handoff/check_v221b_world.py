"""Read-only validation of upstream engineering. Optional full mode reruns CPU inference."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from handoff.check_v22_release import ROOT,check,read,verify,digest

REPORT=ROOT/'reports/revision-v221b-world-20261215'
PLAN=ROOT/'plans/revision-v221b-world.json'
BASE=ROOT/'outputs/revision-v221b-world-20261215'


def verify_summary(records,actual):
    n=sum(x['windows'] for x in records)
    check(n>0 and actual['windows']==n and actual['episodes']==len(records),'Missing windows')
    for i in range(5):
        k=sum(x['survived'][i] for x in records)
        check(actual['prefix_rate'][i]==k/n,'Prefix count changed')
    for field in ('arm_mrad','finger_mm'):
        check(all(0<=r[field]<float('inf') for r in records) and
              abs(actual[field]-sum(r[field]*r['windows'] for r in records)/n)<1.e-10,'Invalid error')


def validate(full):
    cfg=read(PLAN)
    auth,packets,fit,diag,test=[REPORT/(k+'.json') for k in ('motion-authority','motion-packets',
                                      'motion-fit','motion-diagnostic','synthetic-integration')]
    authority,cache,freeze,audit,exercise=map(read,[auth,packets,fit,diag,test])
    verify(ROOT,authority['sources'],full)
    check(not any(x['external'] or x['live'] for x in (authority,freeze,audit,exercise))
         and authority['training_only'] and not (cache['placement'] or audit['selection']
         or audit['confirmation'] or exercise['task_credit'] or exercise['model_promotion']
         or exercise['transfer_claim']),'Claim boundary')
    check(authority['created']<cache['created']<freeze['finished'] and
          cache['archive']==freeze['authority']==digest(auth) and freeze['packets']==digest(packets)
          and audit['lock']==digest(fit) and cfg['diagnostic_draws']==freeze['held_out']==[6,7]
          and cfg['train_draws']==list(range(6)) and cfg['horizons']==audit['horizons']==[1,2,3,6,9],
          'Scope or chronology')
    rows=authority['rows']
    parents={row['lineage']['parent']:row['draw'] for row in rows}
    check(len(rows)==len(cache['rows'])==112 and len(parents)==len(set(parents.values()))==8
          and all(row['lineage']['role']=='A_fit' and parents[row['lineage']['parent']]==row['draw']
                  for row in rows) and Counter(row['draw'] for row in rows)=={i:14 for i in range(8)}
          and set(cache['rows'])=={r['lineage']['slot'] for r in rows}
          and len({r['lineage']['source'] for r in rows})==112,'Repeated or substituted A data')
    check(set(freeze['models'])==set(audit['result'])=={'0-command','0-masked','1-command','1-masked'},
           'Missing comparison')
    sizes={}
    for j in (0,1):
        def units(draws):
            return {r['lineage']['slot']:(r['draw'],cache['rows'][r['lineage']['slot']]['lengths'][j])
                    for r in rows if r['draw'] in draws and cache['rows'][r['lineage']['slot']]['lengths'][j]}
        train=units(cfg['train_draws'])
        held=units(cfg['diagnostic_draws'])
        sizes[cfg['skills'][j]]=[len(train),len(held)]
        check(not set(train)&set(held) and all(n>=9 for _,n in [*train.values(),*held.values()]),
              'Overlap or unavailable window')
        for name in ('command','masked'):
            k=f'{j}-{name}'
            model=freeze['models'][k]
            value=audit['result'][k]
            records=value['records']
            check(model['actor']==freeze['models'][f'{j}-command']['actor'] and
                  model['episodes']==len(train) and model['ticks']==sum(n for _,n in train.values())
                  and model['parents']==6 and len(records)==len(held) and
                  {r['slot']:(r['draw'],r['windows']+8) for r in records}==held,'Unpaired diagnostic')
            for r in records:
                x,y=r['survived'],r['commands']
                check(len(x)==len(y)==5 and sorted(x,reverse=True)==x and sorted(y,reverse=True)==y
                      and all(0<=u<=v<=r['windows'] for u,v in zip(x,y)),'Invalid prefix')
            verify_summary(records,value['overall'])
            for i in cfg['diagnostic_draws']:
                verify_summary([r for r in records if r['draw']==i],value['parents'][str(i)])
    check(exercise['relabels']==exercise['dictionary_hands']+exercise['forecast_hands']==88
          and len(exercise['decisions'])==12 and not exercise['additional_pickups'],'Offline fixture drift')
    diagnosis=read(REPORT/'second-step-diagnostic.json')
    check(diagnosis['post_hoc'] and not any(diagnosis[k] for k in ('training','selection','simulator_truth','live'))
          and diagnosis['primary']==digest(diag)
          and diagnosis['code']==digest(ROOT/'training/revision_v221b/second_step.py')
          and set(diagnosis['rows'])==set(audit['result']),'Changed diagnostic')
    for key,details in diagnosis['rows'].items():
        observations=audit['result'][key]
        check(details['predicted']['full']==sum(r['survived'][1] for r in observations['records'])
              and all(r['n']==observations['overall']['windows'] and r['at_refresh']+r['other']==r['full']
                      and 0<=r['full']<=r['n'] for r in details.values()),'Wrong second-step comparison')
    if full:
        import torch
        from training.revision_v221b import world_train,mechanism,second_step
        from training.revision_v22.contracts import serial
        torch.set_num_threads(1)
        for k,row in cache['rows'].items():
            check(digest(BASE/'packets'/(k+'.npz'))==row['sha'],'Local cache changed')
        check(serial(world_train.assess())==serial(audit),'Different motion predictions')
        check(serial(second_step.run())==serial(diagnosis),'Changed substitution audit')
        check(serial(mechanism.exercise())==serial(exercise),'Different synthetic exercise')
    return dict(upstream_fit=84,upstream_diagnostic=28,available_by_skill=sizes,simulator_starts=0,
                synthetic_only_relabels=88,task_credit=False,promotion=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full',action='store_true')
    args=parser.parse_args()
    summary=validate(args.full)
    receipt=REPORT/'verification.json'
    if receipt.exists():
        record=read(receipt)
        verify(ROOT,record['artifacts'],args.full)
        check(record['summary']==summary,'Changed verification')
    print(json.dumps(summary,sort_keys=True))
