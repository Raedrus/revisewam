"""Four locked pairs. Two independently executed learned policies on the same assignment."""
import time
import sys
import subprocess
import numpy as np
import cv2
from training.revision_v2.replay import unpack
from training.revision_v2.sensors import tip_pose
from training.revision_v21.executor import LOG
from . import temporal_validation as test
from .contracts import HERE,check,publish,load,verify,digest
from .film import label,INK,MINT,SLATE,GOLD,WHITE
from .placement_film import fit

FILE=test.REPORT/'temporal-place.mp4'
AUTH=FILE.with_suffix('.selection.json')
RESULT=FILE.with_suffix('.json')


def first():
    rows=test.jobs()
    group=rows[0]['group']
    return [[next(r['slot'] for r in rows if r['group']==group and r['goal']==[12,z] and
              r['policy']==arm and r['layout']==rack) for arm in test.ARMS]
              for rack in ('IO','OI') for z in (13,17)]


def register():
    check(not test.BLIND.exists() and not test.RESULT.exists(),'Outcomes already available')
    publish(AUTH,dict(pairs=first(),plan=digest(test.PLAN),assignments=digest(test.SCHEDULE),
            script=digest(HERE/'temporal_film.py'),time_ns=time.time_ns(),external=False))


def source(row,book):
    f=test.STORE/row['slot']
    check(digest(f/'seal.json')==book.sources[f.name].payload==row['seal'],'Trial substitution')
    verify(f,load(f/'seal.json'))
    m=unpack(f/'motion.npz')
    shots=unpack(f/'images.npz')['crops']
    raw=np.fromfile(f/'motor.bin',LOG)
    n=len(m['targets'])
    check(n==row['written'] and len(shots)==len(m['frames']) and
          np.array_equal(m['targets'],np.fromfile(f/'readback.bin',np.float32).reshape(-1,9)),
          'Unverified trial')
    actual=np.flatnonzero(m['stage']<3)
    check(np.array_equal(actual,np.arange(len(actual))) and
          np.array_equal(raw['target'][:len(actual)],m['targets'][actual]),'Action alignment')
    place=np.flatnonzero(m['stage']==2)
    anchor=int(place[0]) if len(place) else n
    tip=np.array([tip_pose(q)[0][2] for q in m['q']])*1000
    final=[]
    if row['finished']:
        for key,(a,b,c,d) in zip(('comparison','workspace'),((344,674,364,890),(190,520,660,1080)),strict=True):
            final.append(cv2.imread(str(f/('settled-'+key+'.png')))[a:b,c:d].copy())
    return dict(row=row,n=n,anchor=anchor,m=m,shots=shots,tip=tip,final=final)


def draw(canvas,source,x,index):
    row=source['row']
    parent=row['policy']=='parent'
    accent=SLATE if parent else MINT
    label(canvas,(x,117),'Parent   /   optical P1' if parent else 'Candidate   /   temporal P1',accent,.84,2)
    if index<0:
        label(canvas,(x,347),'Waiting for aligned playback',SLATE,.68)
        return
    m,n=source['m'],source['n']
    t=min(n,index)
    done=t==n
    if not n:
        label(canvas,(x,345),row['status'].upper(),GOLD,.7)
        return
    i=min(t,n-1)
    s=int(m['stage'][i])
    k=int(np.searchsorted(m['frames'],i,side='right'))-1
    stages=['GRASP','CARRY','PLACE','SETTLE']
    if done and source['final']:
        names=('Settled side view','Settled overhead view')
        views=source['final']
    else:
        ids=((0,1),(1,2),(3,2),(3,2))[s]
        names=(('Pickup','Wrist'),('Wrist','Hand detail'),('Rack','Hand detail'),('Rack','Hand detail'))[s]
        views=[source['shots'][k,j,:,:,::-1] for j in ids]
    state=stages[s] if not done else 'END   /   '+row['status'].upper().replace('_',' ')
    label(canvas,(x,161),state,WHITE,.63,2)
    label(canvas,(x+443,161),f'Tick  {t:3d} / {n:3d}',SLATE,.57)
    for v,(frame,name) in enumerate(zip(views,names,strict=True)):
        start=x+333*v
        fit(canvas,frame,start,184,316,310)
        label(canvas,(start,522),name,SLATE,.55)
    for j,(name,val,col) in enumerate((('Applied gap',m['targets'][i,7:].sum()*1000.,WHITE),
                     ('Measured gap',m['q'][t,7:].sum()*1000.,accent))):
        y=567+40*j
        label(canvas,(x,y),name,SLATE,.60)
        cv2.rectangle(canvas,(x+184,y-12),(x+492,y-4),(79,63,43),-1)
        cv2.rectangle(canvas,(x+184,y-12),(x+184+round(np.clip(val/80.,0,1)*308),y-4),col,-1)
        label(canvas,(x+517,y),f'{val:5.1f} mm',col,.64,2)
    label(canvas,(x,649),f"Tip height   {source['tip'][t]:5.1f} mm",WHITE,.59)
    if not done:
        message='New camera exposure' if i==m['frames'][k] else 'Repeated exposure'
        label(canvas,(x+330,649),message,SLATE,.55)
        if s==2:
            at=row['motion']['first']
            signal='Waiting for full request' if at is None or t-source['anchor']<at else 'Full opening requested'
            label(canvas,(x,704),signal,accent,.63,2)
        elif s==3:label(canvas,(x,704),'Holding the final target',accent,.63,2)
    else:
        visual={'s':'seat','m':'miss','u':'unknown'}[row['answer']] if row['finished'] else 'unavailable'
        credit='confirmed' if row['win'] else 'unconfirmed'
        label(canvas,(x,706),'RGB: '+visual+'    /    Task: '+credit,MINT if row['win'] else GOLD,.62,2)


def render():
    cfg=load(AUTH)
    data=load(test.RESULT)
    book=test.ledger.authorize(test.CYCLE,test.previous(),use='screen')
    check(cfg['pairs']==first() and cfg['plan']==digest(test.PLAN) and
          cfg['script']==digest(HERE/'temporal_film.py') and cfg['assignments']==digest(test.SCHEDULE)
          and cfg['time_ns']<load(test.BLIND)['created'] and data['head']==book.head
          and data['blind']==digest(test.BLIND) and test.summary(data['records'])==data['summary'],
          'Selection or result drift')
    mapping={r['slot']:r for r in data['records']}
    pipe=subprocess.Popen(['ffmpeg','-nostdin','-n','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24',
          '-s','1440x816','-r','30','-i','-','-c:v','libx264','-threads','4','-crf','17','-pix_fmt',
          'yuv420p','-movflags','+faststart',str(FILE)],stdin=subprocess.PIPE)
    n=0
    chapters=[]
    for num,pair in enumerate(cfg['pairs']):
        records=[source(mapping[k],book) for k in pair]
        row=records[0]['row']
        lead=max(r['anchor'] for r in records)
        tail=max(r['n']-r['anchor'] for r in records)
        chapters.append(dict(slots=pair,start=n,aligned=n+lead,layout=row['layout'],goal=row['goal']))
        for t in range(-lead,tail+90):
            canvas=np.full((816,1440,3),INK,np.uint8)
            label(canvas,(32,52),'ReviseWAM  2.2    /    Learned motor comparison',WHITE,.86,2)
            label(canvas,(883,51),f"{row['layout']}    offset +12 mm    height {row['goal'][1]} mm    {num+1}/4",SLATE,.63)
            cv2.line(canvas,(720,97),(720,735),(79,64,43),1)
            for x,rec in zip((34,752),records,strict=True):draw(canvas,rec,x,t+rec['anchor'])
            label(canvas,(33,782),'Assigned skills   /   Paired at PLACE entry   /   30 Hz control, 10 Hz RGB   /   Final image held   /   No simulator grade',SLATE,.595)
            pipe.stdin.write(canvas.tobytes())
            n+=1
    pipe.stdin.close()
    check(pipe.wait()==0,'Encoding failed')
    publish(RESULT,dict(sha=digest(FILE),selection=digest(AUTH),verdict=digest(test.RESULT),
          frames=n,chapters=chapters,external=False,autonomous=False))


if __name__=='__main__':{'register':register,'render':render}[sys.argv[1]]()
