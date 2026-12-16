"""All-assignment audit and paired intervention effects. Read only after both locks."""
from collections import defaultdict,Counter
import csv
import io
from .contracts import REPORT,load,digest,check,publish_once
from .entry import AUTH,SCHEDULE
from .entry_audit import PRED,REF,RESULT,compatible,MATCH
from .entry_replay import RESULT as MOTORS

DATA=REPORT/'entry-attempts.csv'
DIFF=REPORT/'entry-paired-analysis.json'


def records():
    verdict=load(RESULT)
    check(verdict['verification']==digest(REF) and load(REF)['lock']==digest(PRED)
          and load(PRED)['authority']==digest(AUTH) and load(PRED)['ns']<=load(REF)['ns'],
          'Wait for locked predictions and assessment')
    audit={r['slot']:r for r in load(MOTORS)['rows']}
    check(len(audit)==verdict['assigned']==592,'Incomplete motor replay')
    rows=[]
    for x,p,z in zip(load(SCHEDULE)['rows'],load(PRED)['rows'],load(REF)['rows'],strict=True):
        slot=x['slot']
        m=p['motion']
        check(slot==p['slot']==z['slot'] and audit[slot]['seal']==p['seal'] and
              m['n']==audit[slot]['written'],'Unpaired physical evidence')
        r={k:x[k] for k in ('slot','group','role','match','layout','mode','arm')}
        r.update(x_mm=x['goal'][0],height_mm=x['goal'][1],challenge_mm=x['shift_mm'],written=m['n'],
                 status=m['status'],lift=m['lift'],arrival=m['reached'],valid=z['valid'],
                 reference=z.get('reason',z.get('kind')),horizontal_mm=z.get('distance'),
                 signed_x_mm=z.get('x_mm'),pitch_deg=z.get('pitch_deg'))
        for method in ('H2','partial'):
            sensor=p.get('sensors',{}).get(method,{})
            r[method]=sensor.get('admit')
            r[method+'_confirmed']=bool(r[method] and r['valid'])
            for fault in ('blackout','truncate','occlude'):
                r[method+'_'+fault]=sensor.get(fault)
        r['partial_reason']=p.get('sensors',{}).get('partial',{}).get('reason')
        r['correction_mm']=m['correction']
        rows.append(r)
    check(len(rows)==len({r['slot'] for r in rows})==592 and
          sum(r['written'] for r in rows)==load(MOTORS)['written'],'Ledger mismatch')
    return rows


def effects(rows,challenger,reference):
    a,b=challenger
    c,d=reference
    left={r['match']:r for r in rows if r['arm']==a}
    right={r['match']:r for r in rows if r['arm']==c}
    check(left.keys()==right.keys() and len(left)==56,'Missing matched trials')
    def tally(pairs):
        outcomes=Counter((l[b+'_confirmed'],r[d+'_confirmed']) for l,r in pairs)
        return dict(pairs=len(pairs),gains=outcomes[True,False],losses=outcomes[False,True],
                    retained=outcomes[True,True],neither=outcomes[False,False])
    parents=defaultdict(list)
    intents=defaultdict(list)
    pairs=[]
    for k,l in left.items():
        pair=l,right[k]
        pairs.append(pair)
        parents[l['group']].append(pair)
        intents[str((l['x_mm'],l['height_mm']))].append(pair)
    return dict(**tally(pairs),parents={k:tally(v) for k,v in parents.items()},
                intents={k:tally(v) for k,v in intents.items()})


def audit():
    rows=records()
    buf=io.StringIO(newline='')
    writer=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    if not DATA.exists():
        from .contracts import publish
        publish(DATA,buf.getvalue().encode())
    check(DATA.read_bytes()==buf.getvalue().encode(),'Audit changed')
    verdict=load(RESULT)
    details={}
    for mode,stats in verdict['stats'].items():
        select=[r for r in rows if r['role']=='natural' and r['mode']==mode]
        for arm,data in stats['normal'].items():
            current=[r for r in select if r['arm']==arm]
            for sensor in ('partial','H2'):
                m=data['both'][sensor]
                check(len(current)==m['n']==56 and m['valid_admitted']==sum(x[sensor+'_confirmed'] for x in current)
                      and m['invalid_admitted']==sum(x[sensor] is True and x['valid'] is False for x in current)
                      and m['unknown_admitted']==sum(x[sensor] is True and x['valid'] is None for x in current),
                      'Handoff count changed')
        arms={'anchor_H2':('anchor','H2'),'anchor_partial':('anchor','partial'),
              'both_H2':('both','H2'),'both_partial':('both','partial'),
              'x_partial':('x','partial'),'constant_partial':('constant','partial'),
              'previous_partial':('previous','partial')}
        pairs=[('both_partial','anchor_H2'),('both_partial','anchor_partial'),
               ('both_H2','anchor_H2'),('anchor_partial','anchor_H2'),('both_partial','both_H2'),
               ('both_partial','x_partial'),('both_partial','constant_partial'),('both_partial','previous_partial')]
        details[mode]={a+' vs '+b:effects(select,arms[a],arms[b]) for a,b in pairs}
        full=details[mode]['both_partial vs anchor_H2']
        check(all(full[k]==stats['pairs']['both']['anchor'][k] for k in ('gains','losses')),
              'Paired readout changed')
    publish_once(DIFF,dict(data=digest(DATA),readout=digest(RESULT),motor=digest(MOTORS),effects=details,
         scope='Assigned comparisons, four independent parents. Confirmed means admitted and optically valid. No placement or scoring truth.'))
    print('Audited',len(rows),'assigned starts',len(details),'families')


if __name__=='__main__':
    audit()
