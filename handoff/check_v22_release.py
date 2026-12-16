"""Read-only verifier for the 2.2 M2 PLACE training extension. No training or live calls."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'reports/revision-v22-release-20261215'
OUT=ROOT/'outputs/revision-v22-20261215'
OLD=ROOT/'reports/revision-v22-20261215'


def check(ok,msg):
    if not ok:raise ValueError(msg)


def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for buf in iter(lambda:f.read(2**20),b''):h.update(buf)
    return h.hexdigest()


def verify(base,sources,full):
    n=0
    for name,sha in sources.items():
        p=base/name
        check(p.resolve().is_relative_to(base.resolve()),'Outside artifact root')
        if not full and p.is_relative_to(ROOT/'outputs'):continue
        check(digest(p)==sha,'Changed file '+str(p))
        n+=1
    return n


def read(p):return json.loads(p.read_bytes())


def report(stem):return read(REPORT/(stem+'.json'))


def link(record,key,name):
    check(record[key]==digest(REPORT/(name+'.json')),'Detached '+name)


def check_teacher(result,rows):
    check(result['assigned']==112 and result['role']=='demo_fit' and not result['promotion'] and
          not result['policy_eval'] and not result['physical_grade'] and not result['confirmation'],
          'Teacher trial misclassified')
    link(result,'authority','clearance-demo-authority')
    evidence=[]
    for arm in ('yaw','level'):
        stats=result['stats'][arm]
        repeated=[]
        rates=[]
        for layout in ('IO','OI'):
            sub=[r for r in rows if r['layout']==layout and r['teacher']==arm]
            totals=stats['totals'][layout]
            a=sum(r['demonstrated'] for r in sub)
            w=sum(bool(r.get('clear')) for r in sub)
            y=sum(r['positive'] for r in sub)
            check((len(sub),a,w,y)==tuple(totals[k] for k in ('assigned','admitted','clear','wins')),
                  'Different event counts')
            check(all(not r['positive'] or (r.get('clear') and r['review']=='s' and r['release']) for r in sub),
                  'Unverified positive')
            good=w>0 and 5*w>=4*a and 4*y>=3*w
            check(totals['sufficient']==good,'Changed training criterion')
            rates.append(y if good else -1)
            groups=set()
            for k in ((-12,13),(0,13),(12,13),(12,17),(22,13),(32,13),(32,17)):
                examples=[r for r in sub if r['goal']==list(k)]
                check(len(examples)==len(set(r['group'] for r in examples))==4,'Missing cell')
                count=sum(r['positive'] for r in examples)
                check(stats['cells'][layout+' '+str(list(k))]['positive']==count,'Changed cell count')
                if count>=2 and k[0]>=22:groups.add(k)
            repeated.append(groups)
        shared=set.intersection(*repeated)
        check(set(map(tuple,stats['replicated_outer']))==shared,'Unreplicated grip')
        if min(rates)>=0 and shared:evidence.append((min(rates),arm=='yaw',arm))
    check(result['refit_evidence']==(max(evidence)[-1] if evidence else None),'Changed arm selection')


def audit(full):
    old=read(OLD/'verification.json')
    pin=verify(ROOT,old['artifacts'],full)
    for file in REPORT.glob('*-authority.json'):
        auth=read(file)
        check(not any(auth.get(k) for k in ('confirmation','promotion','external')),'Excess authority')
        pin+=verify(ROOT,auth['sources'],full)
    schema=report('clearance-demo-assignments')
    assigned=schema['rows']
    check(len(assigned)==len({r['slot'] for r in assigned})==112 and
          len({r['group'] for r in assigned})==len({tuple(r['jitter']) for r in assigned})==4,
          'Assignment mismatch')
    earlier=set()
    for file in OLD.glob('*-assignments.json'):
        earlier.update(tuple(r['jitter']) for r in read(file)['rows'] if 'jitter' in r)
    check(not earlier.intersection(tuple(r['jitter']) for r in assigned),'Prior parent')
    replay=report('upstream-replay')
    link(replay,'authority','upstream-replay-authority')
    result=report('clearance-demo-result')
    check_teacher(result,result['rows'])
    for a,b,c in zip(assigned,result['rows'],replay['records'],strict=True):
        check(all(a[k]==b[k] for k in ('slot','teacher','group','goal','layout')) and
              a['role']=='demo_fit' and a['slot']==c['slot'] and b['seal']==c['seal'] and
              b.get('teacher_commands',0)==c['teacher'] and c['settlement']==45*int(b['demonstrated']),
              'Changed training start')
        if full:
            f=OUT/'clearance-demo'/'slots'/a['slot']
            check(digest(f/'seal.json')==b['seal'],'Changed raw seal')
            verify(f,read(f/'seal.json'),True)
    counts={k:sum(r[k] for r in replay['records']) for k in replay['counts']}
    check(counts==replay['counts'] and counts['written']==sum(counts[k] for k in
          ('grasp','carry','teacher','settlement')),'Unverified commands')
    chosen=result['refit_evidence']
    film=report('all-22mm-demonstrations')
    check(film['training_only'] and film['file']==digest(REPORT/'all-22mm-demonstrations.mp4')
          and Counter(s for item in film['clips'] for s in item['slots'])==
          Counter(r['slot'] for r in assigned if r['goal']==[22,13]),'Incomplete movie')
    link(film,'result','clearance-demo-result')
    link(film,'replay','upstream-replay')
    out=dict(verified_files=pin,assigned=112,counts=counts,refit_teacher=chosen,
             context=False,actor_qualified=False,confirmation=False)
    if (REPORT/'signed-pose-probe.json').exists():
        import sys
        sys.path.insert(0,str(ROOT))
        from training.revision_v22 import release_ledger as ledger
        book=ledger.authorize('place-demo')
        probe=report('signed-pose-probe')
        link(probe,'authority','signed-demo-authority')
        link(probe,'replay','signed-demo-replay')
        signed=report('signed-demo-replay')
        link(signed,'signed','place-demo-sources')
        check(len(book.sources)==len(signed['records'])==56 and book.head==probe['head']==signed['head']
              and set(book.sources)=={r['slot'] for r in signed['records']},'Missing signed demonstration')
        new=report('signed-demo-assignments')['rows']
        check(not {tuple(r['jitter']) for r in new}.intersection(earlier|{tuple(r['jitter']) for r in assigned})
              and {r['teacher'] for r in new}=={chosen},'Training overlap or selection')
        earlier.update(tuple(r['jitter']) for r in new)
        for item in signed['records']:
            check(item['seal']==book.sources[item['slot']].payload,'Different teacher source')
            if full:
                f=OUT/'signed-teacher'/item['slot']
                check(digest(f/'seal.json')==item['seal'],'Changed raw demonstration')
                verify(f,read(f/'seal.json'),True)
        check((probe['context'] is not None)==bool(probe['scores'][chosen]['passed']),
              'Context qualification mismatch')
        if probe['context']:check(probe['context']['arm']==chosen,'Unauthorized teacher')
        out.update(signed_examples=len(new),context=probe['context'] is not None)
    for kind,folder in (('clone','release-fit'),('correction','release-refit')):
        if not (REPORT/(kind+'-fit.json')).exists():continue
        fit=report(kind+'-fit')
        link(fit,'authority',kind+'-authority')
        check(not fit['actor_qualified'] and not fit['promotion'] and not fit['live'],'Unsupported claim')
        for arm,rec in fit['summary'].items():
            check(len(rec['weights'])==3,'Incomplete ensemble')
            if full:verify(OUT/folder/arm,rec['weights'],True)
        out[kind]=list(fit['summary'])
    if (REPORT/'rollin-replay.json').exists():
        practice=ledger.authorize('place-practice',(book,))
        data=report('rollin-replay')
        check(practice.head==data['head'],'Practice signature mismatch')
        link(data,'authority','rollin-replay-authority')
        schedule=report('rollin-assignments')['rows']
        index={r['slot']:r for r in data['records']}
        check(len(index)==len(schedule)==len(data['records'])==42 and
              not {tuple(r['jitter']) for r in schedule}.intersection(earlier|{tuple(r['jitter']) for r in assigned}),
              'Practice overlap')
        for row in schedule:
            check(row['role']=='actor_rollin_fit' and row['slot'] in index,'Wrong practice role')
            if full:
                f=OUT/'release-rollin'/row['slot']
                check(digest(f/'seal.json')==index[f.name]['seal'],'Changed learner record')
                verify(f,read(f/'seal.json'),True)
        out['practice']=data['counts']
    if (REPORT/'actor-valid-result.json').exists():
        from training.revision_v22 import release_valid as valid
        assessed=ledger.authorize(valid.CYCLE,(book,practice),use='screen')
        record=report('actor-valid-result')
        allocation=report('actor-valid-assignments')['rows']
        lookup={r['slot']:r for r in allocation}
        check(assessed.head==record['head'] and len(lookup)==len(assessed.sources)==84,
              'Validation data mismatch')
        link(record,'authority','actor-valid-authority')
        summary=valid.summarize(record['records'])
        check(all(record[k]==v for k,v in summary.items()),'Development rule changed')
        for r in record['records']:
            k=r['slot']
            check(all(lookup[k][a]==r[a] for a in ('policy','group','layout','pair','goal')) and
                  assessed.sources[k].payload==r['seal'],'Different development trial')
            if full:
                f=OUT/'release-validation'/k
                check(digest(f/'seal.json')==r['seal'],'Changed actor validation record')
                verify(f,read(f/'seal.json'),True)
        movie=report('learned-place-22mm')
        link(movie,'source','actor-valid-result')
        link(movie,'selection','learned-film-selection')
        check(movie['movie']==digest(REPORT/'learned-place-22mm.mp4') and
              not movie['autonomous_routing'] and Counter(x for c in movie['chapters'] for x in c['slots'])==
              Counter(r['slot'] for r in allocation if r['goal']==[22,13]),'Missing learned recording')
        out['development']=dict(candidate=summary['candidate'],assigned=len(allocation),
             wins={a:sum(t['wins'] for t in table.values()) for a,table in summary['stats'].items()})
    if (REPORT/'place-qualification-sensor.json').exists():
        b=ledger.authorize('place-qualification',(book,practice,assessed),use='screen')
        lock=report('place-qualification-blind')
        decision=report('place-qualification-sensor')
        link(lock,'authority','place-qualification-authority')
        link(decision,'lock','place-qualification-blind')
        check(lock['head']==b.head and set(b.sources)==set(decision['records'])==set(lock['sources'])
              and len(b.sources)==168,'Unverified qualification')
        for k,v in decision['records'].items():
            check(v['seal']==b.sources[k].payload and v['blind']==lock['sources'][k],'Unbound recording')
            if full:
                f=OUT/'place-qualification'/k
                check(digest(f/'seal.json')==v['seal'] and
                      digest(OUT/'place-qualification-rgb'/(k+'.json'))==v['blind'],'Changed recording')
                verify(f,read(f/'seal.json'),True)
        check(not decision['promotion'] and not decision['confirmation'],'Excess authority')
        out['sensor_screen']=decision['sensor_screen']
        if (REPORT/'place-qualification-external.json').exists():
            external=report('place-qualification-external')
            link(external,'decision','place-qualification-sensor')
            check(set(r['slot'] for r in external['rows'])==set(b.sources) and
                  len(external['rows'])==168,'Missing independent score')
            out['external_reporting_only']=True
    if (REPORT/'matched-sensors.json').exists():
        from training.revision_v22 import shared_prefix as matched
        diag=matched.signed_screen()
        data=report('matched-sensors')
        link(data,'authority','matched-authority')
        check(diag.head==data['head'] and len(diag.sources)==len(data['records'])==48 and
              not any(data[k] for k in ('training','qualification','promotion','selection','external')),
              'Diagnostic authorization')
        items=report('matched-assignments')['rows']
        table,pairs=matched.summarize(items,data['records'])
        check(table==data['cells'] and pairs==data['pairs'],'Changed pair matching')
        for slot,row in data['records'].items():
            check(diag.sources[slot].payload==row['seal'],'Diagnostic seal mismatch')
            if full:
                f=OUT/'matched-place'/slot
                check(digest(f/'seal.json')==row['seal'],'Changed diagnostic source')
                verify(f,read(f/'seal.json'),True)
        out['matched_prefixes']=sum(p['deltas']['prefix'] for p in pairs)
        out['close_entries']=sum(p['deltas']['comparable'] for p in pairs)
    if (REPORT/'qualification-contrasts.json').exists():
        comparisons=report('qualification-contrasts')
        link(comparisons,'sensor','place-qualification-sensor')
        link(comparisons,'physical','place-qualification-external')
        film=report('gain-and-retention')
        link(film,'report','qualification-contrasts')
        check(comparisons['table']==digest(REPORT/'qualification-attempts.csv') and
              film['film']==digest(REPORT/'gain-and-retention.mp4') and not film['learned_routing'],
              'Reporting artifact drift')
    if (REPORT/'candidate-bank-replay.json').exists():
        proof=report('candidate-bank-replay')
        link(proof,'authority','candidate-bank-isolation')
        expected=sum(r['calls'] for r in record['records'] if r['policy']=='extra_demo')
        check(sum(proof['commands'].values())==expected and proof['starts']==42 and
              not proof['live'] and not proof['routing_evidence'],'Incomplete bank check')
        out['offline_preview']=expected
        out['numerical_pass']=proof['numerical_pass']
    if (REPORT/'verification.json').exists():
        release=report('verification')
        check(not release['confirmation'] and not release['promotion'],'Invalid status')
        out['release_artifacts']=verify(ROOT,release['artifacts'],full)
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full',action='store_true')
    print(json.dumps(audit(parser.parse_args().full),indent=2))
