"""Read-only first-attempt breakdown, allowing no later changes to the assessment."""
from collections import Counter,defaultdict
import csv
import io
import math
import numpy as np
from .contracts import REPORT,digest,load,check,publish_once,publish
from .joint import SCHEDULE
from .joint_audit import RESULT as SENSOR,LOCK
from .joint_external import RESULT as GRADES

TABLE=REPORT/'supported-first-attempts.csv'
PUBLIC=REPORT/'supported-contrasts.json'


def contrast(samples):
    groups=defaultdict(list)
    for parent,left,right in samples:
        groups[parent].append(int(right is True)-int(left is True))
    values=[np.mean(z) for z in groups.values()]
    draws=np.random.default_rng(22121527).choice(values,(10000,len(values)))
    return dict(assigned=len(samples),parents=len(groups),gains=sum(x is not True and y is True for _,x,y in samples),
                losses=sum(x is True and y is not True for _,x,y in samples),
                unknown=sum(x is None or y is None for _,x,y in samples),
                parent_deltas=[float(x) for x in values],difference=float(np.mean(values)),
                descriptive_interval=np.quantile(draws.mean(1),[.025,.975]).tolist())


def report():
    check(load(GRADES)['decision']==digest(SENSOR) and load(SENSOR)['lock']==digest(LOCK),
          'No prior freeze')
    pairs=defaultdict(dict)
    table=[]
    for r,z,y in zip(load(SCHEDULE)['rows'],load(SENSOR)['records'],load(GRADES)['rows'],strict=True):
        check(r['slot']==z['slot']==y['slot'] and z['events']['visual']==y['raw'],'Mispaired report')
        rec=dict(slot=r['slot'],group=r['group'],match=r['match'],layout=r['layout'],arm=r['arm'],
                 x_mm=r['goal'][0],z_mm=r['goal'][1],status=z['status'],learned_commands=z['commands'],
                 writes=z['written'],**{k:z['events'][k]['value'] for k in 'LCADOHWSY'},
                 raw_review=y['raw'],physical_scored=y['scored'],physical_seat=y['success'],
                 terminal_reason=y['reason'])
        pairs[r['match']][r['arm']]=rec
        table.append(rec)
    check(len(table)==168 and len(pairs)==84 and all(len(v)==2 for v in pairs.values()),
          'Incomplete first-attempt pairs')
    buf=io.StringIO()
    writer=csv.DictWriter(buf,fieldnames=list(table[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(table)
    if TABLE.exists():check(TABLE.read_text()==buf.getvalue(),'Existing table changed')
    else:publish(TABLE,buf.getvalue().encode())
    comparisons={}
    for rack in ('IO','OI','pooled'):
        people=[m for m in pairs.values() if rack=='pooled' or m['anchor']['layout']==rack]
        comparisons[rack]=contrast([(v['anchor']['group'],v['anchor']['Y'],v['both']['Y']) for v in people])
    cells={}
    for r in table:
        cell=(r['arm'],r['layout'],r['x_mm'],r['z_mm'])
        stats=cells.setdefault(str(cell),Counter())
        stats['n']+=1
        for k in ('L','A','D','O','W','S','Y','physical_seat'):
            stats[k]+=int(r[k] is True)
    parts={}
    for arm in ('anchor','both'):
        these=[r for r in table if r['arm']==arm]
        parts[arm]=dict(assigned=len(these),before_place=sum(r['A'] is not True for r in these),
               withheld=sum(r['A'] is True and r['D'] is False for r in these),
               no_response=sum(r['D'] is True and r['O'] is not True for r in these),
               uncleared=sum(r['O'] is True and r['W'] is not True for r in these),
               clear_miss=sum(r['S'] is False for r in these),
               clear_unknown=sum(r['W'] is True and r['S'] is None for r in these),
               confirmed=sum(r['Y'] is True for r in these))
        check(sum(parts[arm].values())==2*len(these),'Nonexclusive bins')
    publish_once(PUBLIC,dict(sensor=digest(SENSOR),grade=digest(GRADES),table=digest(TABLE),
                analysis_only=True,paired=comparisons,stages=parts,per_intent=cells,
                scope='Confirmed wins per assignment. Unknown calls cannot earn credit. The same six groups span both racks.'))
    print(comparisons,parts)


if __name__=='__main__':report()
