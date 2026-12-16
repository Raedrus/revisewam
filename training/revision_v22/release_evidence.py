"""Report-only qualification contrasts. No model imports this module or its outputs."""
from collections import defaultdict
import csv
from io import StringIO
import subprocess
import sys
import cv2
import numpy as np
from training.revision_v2.replay import unpack
from training.revision_v2.sensors import tip_pose
from .contracts import OUT,ROOT,HERE,check,load,publish,digest,verify
from .film import label,INK,WHITE,MINT,SLATE
from .placement_film import panel

R=ROOT/'reports/revision-v22-release-20261215'
STORE=OUT/'place-qualification'
SENSOR=R/'place-qualification-sensor.json'
PHYSICAL=R/'place-qualification-external.json'
ASSIGN=R/'place-qualification-assignments.json'
TABLE=R/'qualification-attempts.csv'
RESULT=R/'qualification-contrasts.json'
FILM=R/'gain-and-retention.mp4'
ARMS=('original','candidate')


def all_rows():
    decision=load(SENSOR)
    external=load(PHYSICAL)
    grades={x['slot']:x for x in external['rows']}
    check(external['decision']==digest(SENSOR) and len(grades)==len(decision['records'])==168,'Wrong lock')
    rows=[]
    parents=[]
    for r in load(ASSIGN)['rows']:
        k=r['slot']
        rec=decision['records'][k]
        score=grades[k]
        if r['group'] not in parents:parents.append(r['group'])
        check(r['policy']==score['policy']==rec['policy'] and score['sensed']==rec['events']['Y']['value']
              and r['layout']==score['layout'],'Changed comparison')
        rows.append(dict(slot=k,pair=r['pair'],parent=1+parents.index(r['group']),rack=r['layout'],
              offset_mm=r['goal'][0],height_mm=r['goal'][1],policy=r['policy'],status=rec['status'],
              **{a:rec['events'][a]['value'] for a in 'LCADOHWSY'},rgb=score['raw'],
              scored=score['scored'],physical=score['success'],reason=score['reason'],
              calls=rec['calls'],writes=rec['written']))
    check(len(rows)==168 and len(parents)==6,'Missing parents')
    return rows


def summarize():
    rows=all_rows()
    stream=StringIO()
    file=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
    file.writeheader()
    file.writerows(rows)
    pairs=defaultdict(dict)
    for r in rows:pairs[r['pair']][r['policy']]=r
    check(len(pairs)==84 and all(len(t)==2 for t in pairs.values()),'Unpaired')
    stats={}
    for metric in ('Y','physical'):
        delta=[]
        rows_by_group=[]
        for i in range(1,7):
            counts=[sum(r[metric] is True for r in rows if r['policy']==a and r['parent']==i) for a in ARMS]
            rows_by_group.append(counts)
            delta.append((counts[1]-counts[0])/14)
        rng=np.random.default_rng(22121561)
        bootstrap=rng.choice(delta,size=(50000,6)).mean(1)
        stats[metric]=dict(parent_counts=rows_by_group,difference=float(np.mean(delta)),
              exploratory_cluster_interval=np.quantile(bootstrap,[.025,.975]).tolist(),
              gains=sum(p['candidate'][metric] is True and p['original'][metric] is not True for p in pairs.values()),
              losses=sum(p['candidate'][metric] is not True and p['original'][metric] is True for p in pairs.values()))
    # Retrospective examples. The two losses are exhaustive. The gain illustrates
    # the first +22 comparison with opposite sensor results, chosen in schedule order.
    losses=[k for k,p in pairs.items() if p['original']['Y'] and p['candidate']['Y'] is not True]
    gain=next(k for k,p in pairs.items() if p['original']['offset_mm']==22 and
              p['candidate']['Y'] and p['original']['Y'] is False)
    examples=[]
    for k in [gain,*losses]:
        group=pairs[k]
        item=dict(pair=k,label='Observed gain' if k==gain else 'Lost sensor win',slots=[])
        for a in ARMS:
            r=group[a]
            f=STORE/r['slot']
            rec=load(SENSOR)['records'][f.name]
            check(rec['seal']==digest(f/'seal.json'),'Changed record')
            verify(f,load(f/'seal.json'))
            gate=load(f/'admission.json')
            m=unpack(f/'motion.npz')
            t=rec['events']['D']['tick']
            item['slots'].append(dict(slot=f.name,offset=r['offset_mm'],height=r['height_mm'],layout=r['rack'],
                  sensor=r['Y'],physical=r['physical'],review=r['rgb'],arrival=gate['measurement']['parameters'][:6],
                  requested=t,request_tip_mm=(1000*tip_pose(m['q'][t])[0]).tolist() if t is not None else None))
        examples.append(item)
    publish(TABLE,stream.getvalue().encode())
    publish(RESULT,dict(report_only=True,table=digest(TABLE),sensor=digest(SENSOR),physical=digest(PHYSICAL),
            code=digest(HERE/'release_evidence.py'),stats=stats,retrospective_examples=examples))
    print(stats)


def source(slot,grades,records):
    f=STORE/slot
    q=unpack(f/'motion.npz')
    frames=unpack(f/'images.npz')['crops']
    t=grades[slot]
    x=records[slot]
    check(x['seal']==digest(f/'seal.json') and np.array_equal(q['targets'],
          np.fromfile(f/'readback.bin',np.float32).reshape(-1,9)),'Changed commands')
    final=[]
    if t['scored']:
        for cam,(a,b,c,d) in zip(('comparison','workspace'),((344,674,364,890),(190,520,660,1080))):
            final.append(cv2.imread(str(f/('settled-'+cam+'.png')))[a:b,c:d].copy())
    return dict(n=len(q['stage']),q=q['q'],at=q['frames'],v=frames,stages=q['stage'],
                arm=x['policy'],truth=t,detail=x,final=final)


def render():
    cv2.setNumThreads(1)
    evidence=load(RESULT)
    check(evidence['code']==digest(HERE/'release_evidence.py') and evidence['sensor']==digest(SENSOR)
          and evidence['physical']==digest(PHYSICAL) and not FILM.exists(),'Unverified records')
    records=load(SENSOR)['records']
    scores={r['slot']:r for r in load(PHYSICAL)['rows']}
    enc=subprocess.Popen(['ffmpeg','-loglevel','error','-n','-nostdin','-f','rawvideo',
         '-pix_fmt','bgr24','-s','1472x820','-r','10','-i','-','-c:v','libx264','-threads','3',
         '-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(FILM)],stdin=subprocess.PIPE)
    chapters=[]
    count=0
    try:
        for j,pair in enumerate(evidence['retrospective_examples']):
            clips=[source(r['slot'],scores,records) for r in pair['slots']]
            first=pair['slots'][0]
            chapters.append(dict(start=count,pair=pair['pair']))
            last=max(x['n'] for x in clips)
            for t in range(0,last+121,3):
                canvas=np.full((820,1472,3),INK,np.uint8)
                label(canvas,(36,45),'ReviseWAM 2.2    /    '+pair['label'],MINT,.96,2)
                label(canvas,(1170,45),f'Pair   {j+1} / 3',WHITE,.74)
                label(canvas,(36,85),f"{first['layout']} rack    /    Assigned {first['offset']:+d} mm at {first['height']} mm height    /    Same upstream policies, independent executions",SLATE,.6)
                panel(canvas,36,clips[0],t,'Original learned PLACE')
                panel(canvas,770,clips[1],t,'Refitted learned PLACE')
                label(canvas,(36,786),'Retrospective cases. Fixed skill order. Physics scores were opened only after the full blind decision lock.',SLATE,.59)
                enc.stdin.write(canvas.tobytes())
                count+=1
    finally:
        enc.stdin.close()
        check(enc.wait()==0,'Encoding failed')
    publish(FILM.with_suffix('.json'),dict(report=digest(RESULT),frames=count,hz=10,
             chapters=chapters,film=digest(FILM),learned_routing=False))


if __name__=='__main__':
    {'summary':summarize,'film':render}[sys.argv[1]]()
