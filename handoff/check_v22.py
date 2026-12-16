"""Read-only portable evidence verification. No torch, simulator or physical grades."""
from collections import Counter
from pathlib import Path
import argparse
import hashlib
import json

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'reports/revision-v22-20261215'
OUT=ROOT/'outputs/revision-v22-20261215'


def require(ok,message):
    if not ok:raise ValueError(message)


def load(f):return json.loads(f.read_bytes())


def sha(f):
    if isinstance(f,bytes):return hashlib.sha256(f).hexdigest()
    require(f.is_file() and not f.is_symlink(),'Missing or linked file '+str(f))
    with f.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def manifest(root,files,partial=False):
    missing=[]
    for k,h in files.items():
        f=root/k
        require(not Path(k).is_absolute() and '..' not in Path(k).parts and
                f.resolve().is_relative_to(root.resolve()),'Unsafe path')
        if partial and not f.is_file():
            missing.append(k)
            continue
        require(sha(f)==h,'Content mismatch '+k)
    return missing


def receipt(name):return REPORT/(name+'.json')


def wiring(full):
    a=receipt('wiring-authority')
    v=load(receipt('wiring-verification'))
    first=v['first']
    n=v['commands']
    require(load(a)['credits']==1 and v['authority']==sha(a) and v['exact'] and
            v['wiring_verified'] and not v['physical_seating_tested'] and
            n==v['matched_backend_readback']==v['matched_final_setter']==v['matched_original']>0,
            'Broken wiring identity')
    film=load(receipt('wiring-film'))
    require(film['source_seal']==v['seal'] and film['sha256']==sha(REPORT/'wiring-grasp.mp4') and
            film['control_ticks']==n,'Recording detached from evidence')
    ids=[k for k,s in enumerate(first['scores']) if s is not None]
    best=max(ids,key=first['scores'].__getitem__)
    require(first['result']=='GRASP' and first['pick']==best and
            first['intent']==first['panel'][best] and first['rejected'][best] is None,
            'Different choice')
    if full:
        folder=OUT/'wiring'
        require(sha(folder/'seal.json')==v['seal'],'Changed M1 trial')
        manifest(folder,load(folder/'seal.json'))
        head=sha(a)
        lines=(folder/'journal.jsonl').read_bytes().splitlines()
        require(len(lines)==4*n+1,'Missing decisions')
        kinds=('decision','proposal','setter','response')
        last=-1
        for i,line in enumerate(lines):
            row=json.loads(line)
            require(row['seq']==i and row['prev']==head and row['ns']>=last,'Broken journal chain')
            head=sha(line)
            last=row['ns']
            data=row['data']
            if not i:
                require(row['kind']=='entry' and load(a)['model']==data['model'],'Unbound entry')
                continue
            tick,index=divmod(i-1,4)
            require(row['kind']==kinds[index] and row['tick']==tick,'Missing tick')
            if not index:
                require(data['goal']==first['goal'] and data['intent']==first['intent'],'Changed grasp')
                if tick==0:
                    require(data==first and load(folder/'before-motion.json')==dict(chain=head,decision=data),
                            'No pre-motion record')
            if index==1:
                require(data['veto'] is None,'Command after veto')
                expected=data['bounded']
            if index==2:require(expected==data['target'],'Setter mismatch')
            if index==3:require(expected==data['readback'] and data['substeps']==4,'Actuator mismatch')
        require(head==v['head']==load(folder/'outcome.json')['head'],'Wrong final receipt')
    return dict(intent_mm=first['intent'],commands=n,lift=v['sensor_lift'],seating_tested=False)


def cohorts(full,complete):
    groups={tuple(load(receipt('wiring-authority'))['schedule']['jitter'])}
    seen=set()
    totals={}
    for role,area,n in (('carry-response','carry-response',120),('handoff-cal','hand-cal',56),
                        ('entry','entry',592)):
        auth=receipt(role+'-authority')
        assignments=receipt(role+'-assignments')
        book=load(auth)
        bound={**book['sources']}
        if isinstance(book.get('seal'),dict):bound.update(book['seal'])
        require(not book['confirmation'] and sha(assignments)==
                book.get('assignments',bound.get(str(assignments.relative_to(ROOT)))),'Schedule unbound '+role)
        rows=load(assignments)['rows']
        ids={r['slot'] for r in rows}
        keys={tuple(r['jitter']) for r in rows}
        require(len(ids)==len(rows)==n and not ids&seen and not groups&keys,'Repeated assignment')
        groups.update(keys)
        seen.update(ids)
        data=dict(assigned=n,parents=len(keys))
        base=OUT/area
        if full:
            require(base.is_dir() and {f.name for f in base.iterdir() if f.is_dir()}<=ids,
                    'Unregistered trial')
            counter=Counter()
            key=sha(auth)
            for r in rows:
                f=base/r['slot']
                if not f.exists():counter['unstarted']+=1
                elif not (f/'seal.json').is_file():counter['incomplete']+=1
                else:
                    record=load(f/'started.json')
                    require((record['authority'],record['slot'],record['role'])==(key,f.name,r['role']),
                            'Wrong role or authority')
                    manifest(f,load(f/'seal.json'))
                    counter['sealed']+=1
            if complete or role!='entry':require(counter['sealed']==n,'Incomplete '+role)
            data.update(counter)
        totals[role]=data
    return totals


def diagnostics(full):
    demo=load(receipt('teacher-support-result'))
    lip=load(receipt('lip-check-result'))
    require(demo['authority']==sha(receipt('teacher-support-authority')) and demo['role']=='demo_fit'
            and not any(demo[k] for k in ('policy_eval','physical_grade','promotion','confirmation')),
            'Unbound demonstration data')
    require(lip['authority']==sha(receipt('lip-check-authority')) and
            not any(lip[k] for k in ('training','score','qualification')),'Wrong diagnostic use')
    records={r['slot']:r for r in demo['rows']}
    plan=load(receipt('lip-check-assignments'))
    skipped=set(plan['no_prefix'])
    require(len(records)==demo['assigned']==40 and len(skipped)==lip['unavailable']==8 and
            skipped=={k for k,r in records.items() if not r['demonstrated']},'Missing training starts')
    ids={r['slot']:r for r in plan['rows']}
    require(len(ids)==len(plan['rows'])==lip['replays']==64 and
            {r['source'] for r in lip['cases']}==set(records)-skipped and len(lip['cases'])==32,
            'Incomplete counterfactual pairing')
    matched=0
    for x in lip['cases']:
        src=records[x['source']]
        keys=set()
        for role in ('original','removed'):
            trial=x[role]
            row=ids[trial['slot']]
            require(row['source']==x['source'] and row['assembly']==role and src['seal']==row['seal']
                    and src['layout']==x['layout']==row['layout'] and row['goal']==x['goal']==src['goal'],
                    'Mismatched source or arm')
            keys.add(row['commands'])
            if full:
                f=OUT/'diagnosis-only'/'lip'/trial['slot']
                require(sha(f/'seal.json')==trial['seal'],'Changed replay inputs')
                manifest(f,load(f/'seal.json'))
        require(len(keys)==1,'Different targets')
        if x['matched']:
            matched+=1
            require(abs(x['original']['low']-x['removed']['low']-x['delta'])<1e-8,'Height calculation')
    if full:
        for k,r in records.items():
            f=OUT/'teacher-support'/'slots'/k
            require(sha(f/'seal.json')==r['seal'],'Changed teacher record')
            manifest(f,load(f/'seal.json'))
    return dict(training_only=len(records),diagnosis_only=lip['replays'],matched_pairs=matched)


def verify(full=False,complete=False):
    files={}
    for f in REPORT.glob('*.json'):
        value=load(f)
        if not isinstance(value,dict):continue
        for k in ('sources','files','seal'):
            group=value.get(k)
            if not isinstance(group,dict):continue
            for path,key in group.items():
                require(files.setdefault(path,key)==key,'Conflicting source '+path)
    missing=manifest(ROOT,files,partial=not full)
    require(load(receipt('carry-fit-supersession'))['old']==sha(receipt('carry-fit-authorization')),
            'Superseded fit could be mistaken for the real one')
    require(load(receipt('handoff-cal'))['lock']==sha(receipt('handoff-cal-predictions')),
            'Unbound calibration')
    result=dict(mode='full' if full else 'portable',source_files_verified=len(files)-len(missing),
                unavailable=missing,wiring=wiring(full),panels=cohorts(full,complete),
                official_gate='M2 open',confirmation=False)
    motors=load(receipt('entry-replay'))
    require(motors['registered']==sha(receipt('entry-replay-authority')) and
            len(motors['rows'])==motors['assigned']==592 and
            [r['slot'] for r in motors['rows']]==[r['slot'] for r in load(receipt('entry-assignments'))['rows']]
            and all(motors[k]==sum(r[k] for r in motors['rows']) for k in ('grasp','carry','written'))
            and all(0<=r['grasp']+r['carry']-r['written']<=1 for r in motors['rows']),
            'Motor panel counts or allocations differ')
    result['verified_entry_commands']={k:motors[k] for k in ('grasp','carry','written')}
    if full:
        require(all(sha(OUT/'entry'/r['slot']/'seal.json')==r['seal'] for r in motors['rows']),
                'Detached motor verification')
    replay=load(receipt('review-replay'))
    require(replay['authority']==sha(receipt('review-replay-authority')) and replay['replay_only']
            and not replay['qualification'] and not replay['external'] and
            sum(r['exact'] for r in replay['panels'].values())==172 and
            all(r['exact']==len(r['calls'])==r['assigned']-r['unavailable']
                and Counter(x[2] for x in r['calls'])==r['counts'] for r in replay['panels'].values()),
            'Reviewer replay incomplete')
    require(load(receipt('bank-replay'))['authority']==sha(receipt('bank-isolation-authority'))
            and load(receipt('bank-isolation-authority'))['parent']==sha(receipt('bank-replay-authority')),
            'Actor proof detached')
    entry=receipt('entry-verdict')
    if complete or entry.exists():
        ref=receipt('entry-optical-reference')
        pred=receipt('entry-predictions')
        require(entry.exists() and load(entry)['verification']==sha(ref) and load(ref)['lock']==sha(pred)
                and load(pred)['authority']==sha(receipt('entry-authority')) and
                load(pred)['ns']<=load(ref)['ns'],'Missing locked handoff assessment')
        ids=[r['slot'] for r in load(receipt('entry-assignments'))['rows']]
        require(all([r['slot'] for r in load(f)['rows']]==ids for f in (ref,pred)) and
                len(ids)==load(entry)['assigned'],'Detached handoff predictions')
        if full:
            require(all(sha(OUT/'entry'/r['slot']/'seal.json')==r['seal'] for r in load(pred)['rows']),
                    'Changed handoff packets')
        result['entry_screen']=load(entry)['eligible_for_motor_qualification']
        paired=receipt('entry-paired-analysis')
        if paired.exists():
            data=load(paired)
            require(data['data']==sha(REPORT/'entry-attempts.csv') and data['readout']==sha(entry)
                    and data['motor']==sha(receipt('entry-replay')),'Changed assigned panel analysis')
        video=receipt('entry-film')
        if video.exists():
            film=load(video)
            selection=load(receipt('entry-video-selection'))
            require(film['video']==sha(REPORT/'carry-comparison.mp4') and
                    film['selection']==sha(receipt('entry-video-selection')) and
                    selection['authority']==sha(receipt('entry-authority')) and not film['placement']
                    and not film['planner'],'Incorrect video attribution')
            lookup={r['slot']:r['seal'] for r in motors['rows']}
            require([lookup[r['slot']] for r in selection['rows']]==[r['seal'] for r in film['traces']],
                    'Changed video pair')
    if receipt('lip-check-result').exists():
        result['diagnostics']=diagnostics(full)
    if receipt('grasp-height-film').exists():
        ref=load(receipt('grasp-height-film'))
        require(ref['post_hoc'] and not ref['learned_choice'] and
                ref['video']==sha(REPORT/'grasp-height.mp4') and ref['decision']==sha(receipt('supported-motor-sensor'))
                and ref['score']==sha(receipt('supported-motor-external')),'Wrong retrospective video source')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full',action='store_true',help='Require all local inputs and rehash raw trials')
    parser.add_argument('--complete',action='store_true',help='Require the complete entry readout')
    args=parser.parse_args()
    print(json.dumps(verify(args.full,args.complete),indent=2))
