"""Per-start records and action timing for the completed practice. Read-only inputs."""
from collections import Counter
from io import StringIO
import csv
import numpy as np
from training.revision_v2.sensors import tip_pose
from training.revision_v2.replay import unpack
from . import coord_fit as fit,coord_practice as practice,coord_film as film
from .contracts import check,digest,load,verify,publish,HERE

TABLE=practice.REPORT/'practice-attempts.csv'
RESULT=practice.REPORT/'timing-report.json'


def table():
    data=load(practice.RESULT)
    trained=load(fit.RESULT)
    chapters=load(film.RECEIPT)
    check(chapters['result']==digest(practice.RESULT) and not trained['summary']['allows_refit']
          and data['summary']==practice.summary(data['records']),'Different source policy')
    start={k:item['start']/30 for item in chapters['chapters'] for k in item['slots']}
    samples={v['slot']:v for v in data['records']}
    learned={v['slot']:v for v in trained['records']}
    schedule=load(practice.SCHEDULE)['rows']
    groups=list(dict.fromkeys(v['group'] for v in schedule))
    pairs=list(dict.fromkeys(v['pair'] for v in schedule))
    rows=[]
    for x in sorted(schedule,key=lambda a:(pairs.index(a['pair']),list(practice.CLOCK).index(a['condition']))):
        k=x['slot']
        s=samples[k]
        r=learned[k]
        pred=r.get('paired',{})
        check(s['group']==r['parent']==x['group'] and s['condition']==r['arm']==x['condition'],
              'Fold assignment changed')
        result=dict(group=groups.index(x['group'])+1,pair=pairs.index(x['pair'])+1,
                rack=x['layout'],offset_mm=x['goal'][0],height_mm=x['goal'][1],exercise=s['condition'],
                collection_status=s['status'],place_steps=s['place'],policy_proposes_open=s['proposed'],
                sensor_opportunity=s['opportunity'],training_open_command=s['request'],
                measured_open=s['opened'],early_rise=s['upward'],finished_while_closed=s['closed_finish'],
                paired_abort_example=r['paired_abort'],offline_abort_target=pred.get('rise'),
                offline_abort_choice=pred.get('first_abort'),offline_abort_offset=None,
                offline_early_stop=pred.get('premature'),calls=s['calls'],writes=s['written'],
                video_seconds=round(start[k],3) if k in start else None,slot=k,seal=s['seal'])
        if r['paired_abort']:
            check(s['upward']==pred['rise'],'Wrong abort target')
            if pred['first_abort'] is not None:result['offline_abort_offset']=pred['first_abort']-pred['rise']
        rows.append(result)
    check(len(rows)==64 and len(pairs)==32 and len(groups)==4,'Wrong denominator')
    out=StringIO()
    write=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
    write.writeheader()
    write.writerows(rows)
    return out.getvalue().encode(),rows


def timing(full=True):
    blob,rows=table()
    missed=[r for r in rows if r['exercise']=='prompt' and r['offline_early_stop']]
    check(len(missed)==1,'Different early-stop count')
    r=missed[0]
    count=Counter(str(v['offline_abort_offset']) for v in rows if v['paired_abort_example'])
    detail=dict(slot=r['slot'],tick=r['offline_abort_choice'],command=r['training_open_command'],
                proposed=r['policy_proposes_open'],status=r['collection_status'],opened=r['measured_open'])
    if full:
        f=practice.STORE/r['slot']
        check(digest(f/'seal.json')==r['seal'],'Changed source')
        verify(f,{'motion.npz':load(f/'seal.json')['motion.npz']})
        m=unpack(f/'motion.npz')
        ids=np.flatnonzero(m['stage']==2)
        q=m['q'][ids]
        z=np.array([tip_pose(v)[0][2]*1000. for v in q])
        at=detail['tick']
        low=int(np.argmin(z[:at+1]))
        high=int(np.argmax(z[:detail['command']+1]))
        detail.update(low=low,up_from_min_mm=float(z[at]-z[low]),gap_mm=float(q[at,7:].sum()*1000.),
                      peak_tick=high,rise_before_actual_request_mm=float(z[high]-z[low]))
    return dict(practice=digest(practice.RESULT),fit=digest(fit.RESULT),script=digest(HERE/'coord_table.py'),
                csv=digest(blob),abort_offsets=count,prompt_exception=detail,post_hoc=True,promotion=False)


def main():
    blob,rows=table()
    data=timing()
    if not TABLE.exists():publish(TABLE,blob)
    if not RESULT.exists():publish(RESULT,data)
    check(load(RESULT)==data and TABLE.read_bytes()==blob,'Receipt mismatch')


if __name__=='__main__':main()
