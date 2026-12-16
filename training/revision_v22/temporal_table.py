"""Portable, one-row-per-start index for the sealed motor study. No outcome reassignment."""
import csv
from io import StringIO
from . import temporal_validation as t,temporal_pairs as p,temporal_discordance as d
from . import temporal_film as film,temporal_shadow as shadow
from .contracts import load,check,publish,digest

TABLE=t.REPORT/'validation-attempts.csv'


def make():
    study=load(t.RESULT)
    adjudication=load(p.RESULT)
    shadowed=load(shadow.RESULT)
    check(study['summary']==t.summary(study['records']) and
          adjudication['verdict']==shadowed['verdict']==digest(t.RESULT),'Inconsistent study')
    schedules=load(t.SCHEDULE)['rows']
    info={v['slot']:v for v in study['records']}
    decoder={v['slot']:v['reading'] for v in shadowed['records']}
    clips={}
    for src in (film.RESULT,d.RESULT):
        movie=load(src)
        check(movie['verdict']==digest(t.RESULT),'Detached video')
        for c in movie['chapters']:
            keys=c['slots'] if src==film.RESULT else [v['slot'] for v in c['sides']]
            for k in keys:clips.setdefault(k,[]).append(src.stem+'.mp4@'+format(c['start']/30,'.3f'))
    pairs={v['pair']:v for v in adjudication['records']}
    groups=list(dict.fromkeys(x['group'] for x in schedules))
    seq=list(dict.fromkeys(x['pair'] for x in schedules))
    rows=[]
    for row in sorted(schedules,key=lambda r:(seq.index(r['pair']),t.ARMS.index(r['policy']))):
        k=row['slot']
        a=info[k]
        b=pairs[row['pair']]
        control=a['motion'] or {}
        observed=decoder[k]
        item=dict(group=groups.index(a['group'])+1,rack=a['layout'],offset_mm=a['goal'][0],height_mm=a['goal'][1],
              actor=a['policy'],status=a['status'],lift=a['lift'],entry=a['entry'],
              full_request=a['request'],measured_opening=a['opened'],clear=a['clear'],
              partial=control.get('partial'),widening=control.get('consequential'),
              first_full_command_tick=control.get('first'),
              rgb={'m':'miss','u':'unknown','s':'seat'}[a['answer']] if a['finished'] else 'unavailable',
              seat_eligible=a['known'],credited=a['win'],reason=p.reason(a),
              peak_requested_mm=round(observed[a['policy']]['peak_mm'],5) if observed else None,
              calls=a['calls'],writes=a['written'],holds=a['hold'],similar_hold=b['pose_close'],
              identical_upstream_targets=b['prefix'],pair_change=b['effect'],video=' '.join(clips.get(k,[])),
              pair=row['pair'],slot=k,seal=a['seal'])
        rows.append(item)
    check(len(rows)==84 and len(info)==len(decoder)==len(rows) and len(seq)==42,'Dropped assignment')
    out=StringIO()
    writer=csv.DictWriter(out,list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode()


def main():
    data=make()
    if not TABLE.exists():publish(TABLE,data)
    check(TABLE.read_bytes()==data,'Altered episode index')


if __name__=='__main__':main()
