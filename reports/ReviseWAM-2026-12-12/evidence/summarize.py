"""Summarize exported replay records. The standard library suffices."""
from collections import Counter
from pathlib import Path
from statistics import mean
import csv
import sys


def inspect(directory):
    def read(name):
        with (directory/name).open(newline='') as stream:
            return list(csv.DictReader(stream))
    choices, branches, swaps = map(read, ['choices.csv','branches.csv','nest_swap.csv'])
    assert (len(choices),len(branches),len(swaps)) == (888,2664,288)
    print('Model arms share the same outcome records within a scene.')
    print('Agreement figures are paired by scene and checkpoint, not independent samples.')
    for fx,expected in zip('ABC',[24,32,18]):
        print('\nFixture',fx)
        select=[r for r in choices if r['fixture']==fx]
        primary={(r['scene'],r['seed']):r for r in select if r['model']=='rvq-v3'}
        assert len(primary)==expected*3
        assert all(p['seated']==p['oracle'] for p in primary.values())
        assert all(len({p['choice_mm'] for (scene,_),p in primary.items() if scene==key})==1 for key,_ in primary)
        for model in ['original','rvq-v2','vq-v3-frozen-r','rvq-v3']:
            group=[r for r in select if r['model']==model]
            match=sum(r['choice_mm']==primary[r['scene'],r['seed']]['choice_mm'] for r in group)
            print(' ',model,'matched v3',match,'/',len(group))
            for seed in '012':
                g=[r for r in group if r['seed']==seed]
                y=[r for r in branches if r['fixture']==fx and r['seed']==seed and r['model']==model]
                assert len(y)==3*len(g)==3*expected
                assert all(int(v['precommitted_choice'])==(fx=='A' or model!='vq-v3-frozen-r') for v in g)
                weighted_brier=mean((float(v['weighted'])-int(v['status']=='seated'))**2 for v in y)
                print('   ',seed,'seats',sum(int(v['seated']) for v in g),
                      'observed',sum(int(v['observed_seated']) for v in g),
                      'weighted Brier',round(weighted_brier,6))
        z=[v for v in primary.values() if v['seed']=='0']
        print('  number of reset blocks',len(set(v['reset'] for v in z)))
        print('  winning commands',dict(Counter(v['choice_mm'] for v in z)))
        print('  any seat',sum(int(v['oracle']) for v in z),'fixed +12',sum(int(v['fixed12_seated']) for v in z))
        if fx!='A':
            print('  gap rule agreement',sum(v['gap_rule_mm']==v['choice_mm'] for v in z))
            print('  gap rule success',sum(v['gap_rule_mm'] in v['seated_offsets'].split('|') for v in z))
            for col in ['selected_seat','selected_weighted']:
                values=[float(v[col]) for v in primary.values() if v['oracle']=='0']
                print('  all-failed',col,min(values),max(values))
        print('  changed outcomes relative to frozen reader')
        for v in select:
            if v['model']!='vq-v3-frozen-r':continue
            p=primary[v['scene'],v['seed']]
            if p['choice_mm']!=v['choice_mm']:
                print('    ',v['scene'],'seed',v['seed'],'v3',p['choice_mm'],'control',v['choice_mm'],
                      'success change',int(p['seated'])-int(v['seated']))
    for model in sorted({r['model'] for r in swaps}):
        for seed in '012':
            z=[r for r in swaps if r['seed']==seed and r['model']==model]
            assert len(z)==24
            print('Swap',model,seed,{k:sum(int(r[k]) for r in z) for k in
                  ['changes','sham_changes','agrees_with_seated_opposite','own_agrees_with_seated_opposite']})


if __name__ == '__main__':
    inspect(Path(sys.argv[1]))

