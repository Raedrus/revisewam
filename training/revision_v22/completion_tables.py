"""Non-actuating readout of every assigned start. No regrading or data selection."""
from collections import Counter
import csv
from io import StringIO
import sys
from . import completion_live as t
from .contracts import load,digest,publish,check

STARTS=t.REPORT/'starts.csv'
CHANGES=t.REPORT/'discordant.csv'
RECEIPT=t.REPORT/'tables.json'


def encode(fields,rows):
    body=StringIO()
    writer=csv.DictWriter(body,fieldnames=fields,lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return body.getvalue().encode()


def tables(records,schedule):
    lookup={r['slot']:r for r in records}
    check(len(lookup)==len(records)==len(schedule)==126 and
          set(lookup)=={r['slot'] for r in schedule},'Changed denominator')
    values=[]
    pair={}
    for row in schedule:
        r=lookup[row['slot']]
        check(all(r[k]==row[k] for k in ('pair','group','layout','goal','policy')),'Wrong contrast')
        pair.setdefault(r['pair'],{})[r['policy']]=r
        v=r['events']
        data=dict(slot=r['slot'],pair=r['pair'],parent=r['group'],rack=r['layout'],
              offset_mm=r['goal'][0],height_mm=r['goal'][1],policy=r['policy'],exit=r['status'],
              grasp=r['grasp'],carry=r['carry'],place=r['place'],hold=r['hold'],written=r['written'],
              calls=r['calls'],same_input_checks=r['compared'],finish_tick=r['issued_finish'],
              finish_before_mm=r['before_mm'],finish_after_mm=r['after_mm'],settled_mm=r['settled_mm'],
              stopped_closed=r['closed_finish'],valid_finish=r['valid_finish'],
              raw_rgb=r['answer'] if r['packet'] else None,confirmed=int(r['win']),dips=len(v['dips']))
        for k in ('L','C','A','D','O','H','W','S','Y'):
            e=v[k]
            data[k]=('unknown' if e['value'] is None else int(e['value'])) if e['eligible'] else 'outside'
            data[k+'_tick']=e['tick'] if e['eligible'] else None
            data[k+'_reason']=e['reason']
        values.append(data)
    changes=[]
    fields=['pair','parent','rack','offset_mm','height_mm','baseline','comparison','direction',
            'baseline_slot','comparison_slot','baseline_exit','comparison_exit','baseline_rgb','comparison_rgb']
    for k,arms in pair.items():
        for a,b in (('original','finish'),('original','feedback'),('finish','feedback')):
            u,v=arms[a],arms[b]
            if u['win']==v['win']:continue
            changes.append(dict(pair=k,parent=u['group'],rack=u['layout'],offset_mm=u['goal'][0],
                height_mm=u['goal'][1],baseline=a,comparison=b,direction='gain' if v['win'] else 'loss',
                baseline_slot=u['slot'],comparison_slot=v['slot'],baseline_exit=u['status'],
                comparison_exit=v['status'],baseline_rgb=u['answer'] if u['packet'] else None,
                comparison_rgb=v['answer'] if v['packet'] else None))
    return encode(list(values[0]),values),encode(fields,changes),changes


def check_tables(write=False):
    d=load(t.RESULT)
    check(d['blind']==digest(t.BLIND) and d['authority']==digest(t.AUTH)
          and t.summary(d['records'])==d['summary'],'Detached audit')
    starts,discordant,changes=tables(d['records'],load(t.SCHEDULE)['rows'])
    if write:
        publish(STARTS,starts)
        publish(CHANGES,discordant)
    check(STARTS.read_bytes()==starts and CHANGES.read_bytes()==discordant,'Changed CSV')
    for name,contrast in d['summary']['changes'].items():
        base,target=name.split('_to_')
        for key in ('gains','losses'):
            direction='gain' if key=='gains' else 'loss'
            check(sorted(v['pair'] for v in changes if v['baseline']==base and v['comparison']==target
                  and v['direction']==direction)==contrast[key],'Lost changed outcomes')
    proof=dict(starts=digest(STARTS),changes=digest(CHANGES),comparison=digest(t.RESULT),
               n=126,discordant=len(changes),by_direction=dict(Counter(v['direction'] for v in changes)))
    if write:publish(RECEIPT,proof)
    check(proof==load(RECEIPT),'Unverified table')
    return proof


if __name__=='__main__':
    check(sys.argv[1:] in (['write'],['verify']),'Unknown operation')
    print(check_tables(sys.argv[1]=='write'))
