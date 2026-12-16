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
from . import coord_practice as test

FILE=test.REPORT/'release-delay.mp4'
AUTH=FILE.with_suffix('.selection.json')
RECEIPT=FILE.with_suffix('.json')


def first():
    rows=test.jobs()
    group=rows[0]['group']
    selected=[r for r in rows if r['group']==group]
    check(len(selected)==16,'Incomplete first parent')
    return [[next(r['slot'] for r in selected if r['layout']==rack and r['goal']==list(goal)
                  and r['condition']==a) for a in test.CLOCK]
            for rack in ('IO','OI') for goal in test.GOALS]


def register():
    check(not test.RESULT.exists() and not test.ledger.locked(test.CYCLE).exists(),'Late selection')
    publish(AUTH,dict(schedule=digest(test.SCHEDULE),pairs=first(),script=digest(HERE/'coord_film.py'),
         selection='All eight pairs on the first allocated parent irrespective of outcomes.',
         created=time.time_ns(),grade=False,training=False))


def source(row,book):
    f=test.STORE/row['slot']
    check(row['seal']==digest(f/'seal.json')==book.sources[f.name].payload,'Source changed')
    verify(f,load(f/'seal.json'))
    m=unpack(f/'motion.npz')
    c=unpack(f/'images.npz')['crops']
    record=np.fromfile(f/'motor.bin',LOG)
    ids=np.flatnonzero(m['stage']==2)
    original=np.fromfile(f/'learner.bin',np.float32).reshape(-1,FLOATS)[:len(ids)]
    actual=np.fromfile(f/'readback.bin',np.float32).reshape(-1,9)
    check(np.array_equal(actual,m['targets']) and
          np.array_equal(original[:,:7],record[ids]['raw'][:,:7]) and
          np.array_equal(original[:,8:],record[ids]['raw'][:,8:]),'Command mismatch')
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
    ordinary=row['condition']=='prompt'
    n=len(ids)
    accent=MINT if ordinary else GOLD
    label(canvas,(x,128),'Prompt teaching jaw' if ordinary else 'Delayed teaching jaw',accent,.88,2)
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
    for j,(name,value,col) in enumerate((('Policy proposal',proposal,WHITE),('Applied target',target,accent),
                                          ('Measured gap',gap,WHITE))):
        y=540+37*j
        label(canvas,(x,y),name,SLATE,.59)
        cv2.rectangle(canvas,(x+188,y-11),(x+494,y-3),(79,63,43),-1)
        cv2.rectangle(canvas,(x+188,y-11),(x+188+round(value*306/80),y-3),col,-1)
        label(canvas,(x+521,y),f'{value:5.1f} mm',col,.65,2)
    label(canvas,(x,662),f'Tip height   {tip:5.1f} mm',WHITE,.62)
    label(canvas,(x+336,662),f'PLACE tick   {min(t,n):3d} / {n}',SLATE,.6)
    if end:
        if row['closed_finish']:state='FINISH with closed fingers'
        elif row['status']=='withdrawn':state='Policy issued FINISH'
        else:state=row['status'].replace('_',' ')
        label(canvas,(x,712),state,GOLD if row['closed_finish'] else accent,.65,2)
    else:
        def reached(k):return row[k] is not None and row[k]<=index
        if reached('opened'):state='Measured opening'
        elif reached('request'):state='Opening requested'
        elif reached('upward'):state='Rising with closed fingers'
        elif reached('opportunity'):state='Release opportunity'
        else:state='Approach'
        label(canvas,(x,712),state,accent,.59,2)
        label(canvas,(x+411,712),'New RGB' if at==m['frames'][frame] else 'Repeated RGB',SLATE,.55)


def render():
    cv2.setNumThreads(1)
    cfg=load(AUTH)
    check(cfg['pairs']==first() and cfg['schedule']==digest(test.SCHEDULE) and
          cfg['script']==digest(HERE/'coord_film.py'),'Changed selection')
    records=load(test.RESULT)
    book=test.ledger.authorize(test.CYCLE,test.space.previous())
    check(cfg['created']<load(test.ledger.locked(test.CYCLE))['records'][-1]['stamp'],'Late selection')
    check(records['head']==book.head and records['summary']==test.summary(records['records']),'Replay missing')
    mapping={r['slot']:r for r in records['records']}
    pipe=subprocess.Popen(['ffmpeg','-nostdin','-n','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24',
        '-s','1440x816','-r','30','-i','-','-c:v','libx264','-threads','3','-crf','17','-pix_fmt',
        'yuv420p','-movflags','+faststart',str(FILE)],stdin=subprocess.PIPE)
    chapters=[]
    n=0
    for i,pair in enumerate(cfg['pairs']):
        items=[source(mapping[k],book) for k in pair]
        example=items[0]['row']
        dx,z=example['goal']
        chapters.append(dict(slots=pair,start=n,goal=[dx,z],rack=example['rack']))
        for t in range(max(len(item['ids']) for item in items)+60):
            canvas=np.full((816,1440,3),INK,np.uint8)
            label(canvas,(34,54),'ReviseWAM  2.2    /    Release feedback practice',WHITE,.87,2)
            label(canvas,(887,54),f"{example['rack']}    offset {dx:+d} mm    height {z} mm    {i+1}/8",SLATE,.61)
            cv2.line(canvas,(720,97),(720,734),(79,64,43),1)
            for x,item in zip((34,752),items,strict=True):tile(canvas,item,x,t)
            label(canvas,(34,781),'Training only   /   Learned arm and termination   /   Assisted fingers   /   30 Hz control, 10 Hz RGB   /   Final image held   /   No seat grade',SLATE,.56)
            pipe.stdin.write(canvas.tobytes())
            n+=1
    pipe.stdin.close()
    check(pipe.wait()==0,'Encoding failure')
    publish(RECEIPT,dict(selection=digest(AUTH),result=digest(test.RESULT),sha=digest(FILE),
                          frames=n,chapters=chapters,grade=False,routing=False))


if __name__=='__main__':{'register':register,'render':render}[sys.argv[1]]()
