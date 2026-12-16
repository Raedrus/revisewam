"""First assigned parent. Preserve failures. Align at proposal or at the end of an earlier exit."""
import subprocess
import sys
import time
import cv2
import numpy as np
from training.revision_v2.sensors import tip_pose
from training.revision_v2.replay import unpack
from training.revision_v21.executor import FLOATS
from .contracts import HERE,PANEL,load,verify,check,digest,publish
from .film import INK,WHITE,MINT,GOLD,SLATE,label
from .placement_film import fit
from . import continuation as study

FILE=study.REPORT/'continuation-pairs.mp4'
AUTH=FILE.with_suffix('.selection.json')
RECEIPT=FILE.with_suffix('.json')


def selected():
    rows=load(study.SCHEDULE)['rows']
    group=rows[0]['group']
    subset=[r for r in rows if r['group']==group]
    check(len(subset)==28,'Missing starts')
    return [[next(r['slot'] for r in subset if r['layout']==rack and r['goal']==[goal.x,goal.z]
                 and r['condition']==arm) for arm in study.CONDITIONS] for rack in ('IO','OI') for goal in PANEL]


def register():
    check(not study.BLIND.exists() and not study.RESULT.exists(),'Late selection')
    publish(AUTH,dict(script=digest(HERE/'continuation_film.py'),pairs=selected(),time_ns=time.time_ns(),
            schedule=digest(study.SCHEDULE),assisted=True,external=False,
            scope='All 14 pairs, first assigned parent. Final 15 ticks before transfer and every tick after. Earlier exits shown.'))


def source(row,book):
    f=study.STORE/row['slot']
    check(row['seal']==digest(f/'seal.json')==book.sources[f.name].payload,'Wrong recording')
    verify(f,load(f/'seal.json'))
    m=unpack(f/'motion.npz')
    actual=np.fromfile(f/'readback.bin',np.float32).reshape(-1,9)
    check(len(actual)==row['written'] and np.array_equal(actual,m['targets']),'Wrong target')
    gate=row['transition']
    first=gate if gate is not None else len(actual)
    labels=np.fromfile(f/'supervision.bin',study.SUPERVISION)
    saved=(f/'trigger.bin').read_bytes()
    ask=None
    if gate is not None:
        check(len(saved)==32+4*FLOATS,'Missing proposal')
        ask=float(np.frombuffer(saved[32:],np.float32)[7])*2000
    end=[]
    if row['hold']:
        for key,(a,b,c,d) in zip(('comparison','workspace'),((344,674,364,890),(190,520,660,1080)),strict=True):
            end.append(cv2.imread(str(f/('settled-'+key+'.png')))[a:b,c:d].copy())
    return dict(row=row,at=first,n=len(actual),log=m,labels=labels,trigger=ask,final=end,
                images=unpack(f/'images.npz')['crops'],tip=np.array([tip_pose(q)[0][2] for q in m['q']])*1000.)


def draw(canvas,src,x,rel):
    r=src['row']
    prompt=r['condition']=='prompt'
    accent=MINT if prompt else GOLD
    label(canvas,(x,117),'Prompt exercise' if prompt else 'Delayed exercise',accent,.8,2)
    if src['trigger'] is None:
        label(canvas,(x,203),'No instructor handover',WHITE,.78,2)
        label(canvas,(x,252),r['status'].replace('_',' '),SLATE,.68)
        return
    t=min(src['at']+rel,src['n'])
    done=t==src['n']
    if t<0:return
    m=src['log']
    i=min(t,src['n']-1)
    k=np.searchsorted(m['frames'],i,side='right')-1
    if done and src['final']:
        frames=src['final']
        names=('Settled side camera','Settled overhead camera')
    else:
        stage=int(m['stage'][i])
        frames=[src['images'][k,a,:,:,::-1] for a in ((0,1),(1,2),(3,2),(3,2))[stage]]
        names=(('Pickup','Wrist'),('Wrist','Hand detail'),('Rack','Hand detail'),('Rack','Hand detail'))[stage]
    for a,(im,name) in enumerate(zip(frames,names,strict=True)):
        col=x+330*a
        fit(canvas,im,col,173,310,295)
        label(canvas,(col,498),name,SLATE,.56)
    if done:
        title='Settled' if r['hold'] else r['status'].replace('_',' ')
    elif rel<0:title='Learned approach'
    elif int(m['stage'][i])==3:title='Settlement hold'
    else:title='Instructor   /   '+src['labels'][rel]['phase'].decode().replace('_',' ')
    label(canvas,(x,153),title,WHITE,.62,2)
    label(canvas,(x+424,153),'Final image' if done else ('New RGB' if i==m['frames'][k] else 'Repeated RGB'),SLATE,.56)
    for y,name,value,col in [(548,'Applied target',2000.*float(m['targets'][i,7]),accent),
                            (590,'Measured gap',1000.*float(m['q'][t,7:].sum()),WHITE)]:
        label(canvas,(x,y),name,SLATE,.59)
        cv2.rectangle(canvas,(x+185,y-12),(x+490,y-4),(79,63,43),-1)
        cv2.rectangle(canvas,(x+185,y-12),(x+185+round(np.clip(value,0,80)*305/80),y-4),col,-1)
        label(canvas,(x+510,y),f'{value:5.1f} mm',col,.65,2)
    label(canvas,(x,642),f"Tip height   {src['tip'][t]:5.1f} mm",WHITE,.6)
    label(canvas,(x+329,642),f'Time from proposal   {(t-src["at"])/30:+.2f} s',SLATE,.55)
    if done:
        name={'u':'unknown','m':'miss','s':'seat'}[r['answer']] if r['hold'] else 'unavailable'
        message='Clear withdrawal' if r['clear'] else 'Clearance unconfirmed'
        label(canvas,(x,702),f'{message}   /   RGB {name}',accent,.61,2)
    elif rel>=0:
        label(canvas,(x,702),f"Initial learner request   {src['trigger']:.1f} mm",WHITE,.62,2)


def render():
    cfg=load(AUTH)
    data=load(study.RESULT)
    book=study.ledger.authorize(study.CYCLE,study.previous())
    check(cfg['pairs']==selected() and cfg['script']==digest(HERE/'continuation_film.py')
          and cfg['time_ns']<load(study.BLIND)['created'] and cfg['schedule']==digest(study.SCHEDULE)
          and data['head']==book.head and data['blind']==digest(study.BLIND)
          and data['summary']==study.summary(data['records']),'Changed selection')
    table={r['slot']:r for r in data['records']}
    output=subprocess.Popen(['ffmpeg','-nostdin','-n','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24',
          '-s','1440x816','-r','30','-i','-','-c:v','libx264','-threads','4','-crf','17','-pix_fmt',
          'yuv420p','-movflags','+faststart',str(FILE)],stdin=subprocess.PIPE)
    frames=0
    chapters=[]
    for idx,pair in enumerate(cfg['pairs'],1):
        items=[source(table[k],book) for k in pair]
        r=items[0]['row']
        dx,z=r['goal']
        chapters.append(dict(start=frames,slots=pair,layout=r['layout'],goal=r['goal']))
        n=max(x['n']-x['at'] for x in items)
        for t in range(-15,n+60):
            image=np.full((816,1440,3),INK,np.uint8)
            label(image,(32,52),'ReviseWAM  2.2    /    Assisted release practice',WHITE,.86,2)
            label(image,(848,51),f"{r['layout']}    offset {dx:+d} mm    height {z} mm    {idx}/14",SLATE,.62)
            cv2.line(image,(720,97),(720,730),(79,64,43),1)
            for x,item in zip((34,752),items,strict=True):draw(image,item,x,t)
            label(image,(34,779),'Training only   /   Instructor takes over at the proposal   /   30 Hz control, 10 Hz RGB   /   Final image held   /   No simulator grade',SLATE,.58)
            output.stdin.write(image.tobytes())
            frames+=1
    output.stdin.close()
    check(output.wait()==0,'Encoding failed')
    publish(RECEIPT,dict(frames=frames,chapters=chapters,sha=digest(FILE),selection=digest(AUTH),
            verdict=digest(study.RESULT),external=False,task_credit=False))


if __name__=='__main__':{'register':register,'render':render}[sys.argv[1]]()
