"""A sensor-only movie of paired PLACE executions. Covers one entire assigned parent."""
import subprocess
import sys
import time
import cv2
import numpy as np
from training.revision_v2.sensors import tip_pose
from training.revision_v2.replay import unpack,camera
from training.revision_v21.executor import FLOATS,LOG
from .contracts import HERE,load,verify,check,digest,publish
from .film import INK,WHITE,MINT,GOLD,SLATE,label
from . import refusal_probe as test

FILE=test.s.REPORT/'withdrawal-feedback.mp4'
AUTH=FILE.with_suffix('.selection.json')
RECEIPT=FILE.with_suffix('.json')


def first():
    rows=test.jobs()
    group=rows[0]['group']
    selected=[r for r in rows if r['group']==group]
    check(len(selected)==8,'Incomplete first parent')
    return [[next(r['slot'] for r in selected if r['layout']==rack and r['goal']==[12,z]
                  and r['condition']==arm) for arm in ('ordinary','refusal')]
            for rack in ('IO','OI') for z in (13,17)]


def register():
    check(not test.RESULT.exists() and not test.ledger.locked(test.CYCLE).exists(),'Late selection')
    publish(AUTH,dict(schedule=digest(test.SCHEDULE),pairs=first(),script=digest(HERE/'refusal_film.py'),
         selection='All four pairs on the first allocated parent irrespective of outcomes.',
         created=time.time_ns(),grade=False,training=False))


def source(row,book):
    f=test.STORE/row['slot']
    check(row['seal']==digest(f/'seal.json')==book.sources[f.name].payload,'Source changed')
    verify(f,load(f/'seal.json'))
    m=unpack(f/'motion.npz')
    c=unpack(f/'images.npz')['crops']
    record=np.fromfile(f/'motor.bin',LOG)
    ids=np.flatnonzero(m['stage']==2)
    original=(record[ids]['raw'] if row['condition']=='ordinary' else
              np.fromfile(f/'learner.bin',np.float32).reshape(-1,FLOATS)[:len(ids)])
    check(len(ids)==row['place']==len(original) and
          np.array_equal(record['target'][ids],m['targets'][ids]),'Wrong source')
    if len(ids):
        q=m['q'][ids[0]:ids[-1]+2]
        tip=np.stack([tip_pose(x)[0] for x in q])[:,2]*1000.
        gap=q[:,7:].sum(1)*1000.
    else:
        tip=gap=[]
    return dict(row=row,m=m,c=c,ids=ids,original=original,tip=tip,gap=gap)


def tile(canvas,source,x,t):
    row,ids=source['row'],source['ids']
    ordinary=row['condition']=='ordinary'
    n=len(ids)
    accent=MINT if ordinary else GOLD
    label(canvas,(x,128),'Ordinary execution' if ordinary else 'Jaw held closed by test',accent,.88,2)
    if not n:
        label(canvas,(x,310),'No PLACE command',WHITE,.88,2)
        label(canvas,(x,360),row['status'],GOLD,.7)
        return
    index=min(n-1,t)
    at=ids[index]
    end=t>=n
    m=source['m']
    frame=int(np.searchsorted(m['frames'],at,side='right'))-1
    shots=source['c'][frame]
    for k,crop in enumerate((3,2)):
        left=x+332*k
        canvas[157:469,left:left+312]=cv2.resize(shots[crop,:,:,::-1],(312,312),interpolation=cv2.INTER_LINEAR)
        label(canvas,(left,495),('Rack camera','Wrist detail')[k],SLATE,.55)
    gap=source['gap'][min(n,t)]
    tip=source['tip'][min(n,t)]
    target=2000.*float(m['targets'][at,7])
    proposal=2000.*float(source['original'][index,7])
    for j,(name,value,col) in enumerate((('Proposed gap',proposal,WHITE),('Applied target',target,accent),
                                          ('Measured gap',gap,WHITE))):
        y=540+37*j
        label(canvas,(x,y),name,SLATE,.59)
        cv2.rectangle(canvas,(x+188,y-11),(x+494,y-3),(79,63,43),-1)
        cv2.rectangle(canvas,(x+188,y-11),(x+188+round(value*306/80),y-3),col,-1)
        label(canvas,(x+521,y),f'{value:5.1f} mm',col,.65,2)
    label(canvas,(x,662),f'Tip height   {tip:5.1f} mm',WHITE,.62)
    label(canvas,(x+336,662),f'PLACE tick   {min(t,n):3d} / {n}',SLATE,.6)
    if end:
        state='Actor issued FINISH' if row['finished'] else row['status'].replace('_',' ')
        label(canvas,(x,712),state,accent,.74,2)
    else:
        label(canvas,(x,712),'New exposure' if at==m['frames'][frame] else 'Repeated exposure',SLATE,.57)


def render():
    cv2.setNumThreads(1)
    cfg=load(AUTH)
    check(cfg['pairs']==first() and cfg['schedule']==digest(test.SCHEDULE) and
          cfg['script']==digest(HERE/'refusal_film.py'),'Changed selection')
    records=load(test.RESULT)
    book=test.signed_screen()
    check(records['head']==book.head and records['summary']==test.summary(records['records']),'Replay missing')
    mapping={r['slot']:r for r in records['records']}
    pipe=subprocess.Popen(['ffmpeg','-nostdin','-n','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24',
        '-s','1440x816','-r','30','-i','-','-c:v','libx264','-threads','3','-crf','17','-pix_fmt',
        'yuv420p','-movflags','+faststart',str(FILE)],stdin=subprocess.PIPE)
    chapters=[]
    n=0
    for i,pair in enumerate(cfg['pairs']):
        sources=[source(mapping[k],book) for k in pair]
        r=sources[0]['row']
        steps=max(len(p['ids']) for p in sources)
        chapters.append(dict(start=n,steps=steps,slots=pair,rack=r['rack'],height=r['goal'][1]))
        for t in range(steps+58):
            canvas=np.full((816,1440,3),INK,np.uint8)
            label(canvas,(34,49),'ReviseWAM 2.2    /    PLACE feedback',WHITE,.96,2)
            label(canvas,(842,48),f"{r['rack']}     +12 mm offset     {r['goal'][1]} mm height     {i+1} / 4",SLATE,.68)
            cv2.line(canvas,(720,104),(720,728),(86,72,55),1)
            for x,src in zip((34,754),sources,strict=True):tile(canvas,src,x,t)
            label(canvas,(34,785),'Assigned skill test    /    30 Hz control, 10 Hz camera crops    /    Last frame held at end    /    No seating grade',SLATE,.6)
            pipe.stdin.write(canvas.tobytes())
            n+=1
    pipe.stdin.close()
    check(pipe.wait()==0,'Encoding failure')
    publish(RECEIPT,dict(selection=digest(AUTH),result=digest(test.RESULT),sha=digest(FILE),
                          frames=n,chapters=chapters,grade=False,routing=False))


if __name__=='__main__':{'register':register,'render':render}[sys.argv[1]]()
