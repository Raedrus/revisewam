"""Preselected triplets in real time, from robot observations and settled cameras only."""
import sys
import time
import subprocess
import cv2
import numpy as np
from . import completion_live as test,temporal_film as native
from .film import label,INK,WHITE,GOLD,MINT,SLATE
from .placement_film import fit
from .contracts import HERE,ROOT,hashes,digest,verify,load,check,publish

FILE=test.REPORT/'learned-place.mp4'
AUTH=FILE.with_suffix('.selection.json')
RECEIPT=FILE.with_suffix('.json')
NAMES={'original':'Original optical P1','finish':'Learned finish only','feedback':'Learned finish + feedback'}
BLUE=(246,187,99)
COLORS={'original':SLATE,'finish':BLUE,'feedback':MINT}


def register():
    check(not test.BLIND.exists() and not test.RESULT.exists(),'No late selections')
    rows=test.jobs()
    files=[test.SCHEDULE,test.AUTH,test.PLAN,HERE/'completion_film.py',HERE/'temporal_film.py',
           HERE/'film.py',HERE/'placement_film.py']
    publish(AUTH,dict(slots=test.film_slots(rows),sources=hashes(files),created=time.time_ns(),
                 external=False,whole_trajectories=True,rate=30))


def select(records):
    cfg=load(AUTH)
    assignments=load(test.SCHEDULE)
    check(cfg['slots']==assignments['film']==test.film_slots(assignments['rows']) and
          cfg['created']<load(test.BLIND)['created'],'Selection drift')
    table={r['slot']:r for r in records}
    chapters=[]
    count=0
    for ids in cfg['slots']:
        a,b,c=[table[k] for k in ids]
        check(tuple(r['policy'] for r in (a,b,c))==test.ARMS and
              len({r['pair'] for r in (a,b,c)})==1,'Wrong arm or reset')
        lead=max(r['grasp']+r['carry'] for r in (a,b,c))
        tail=max(r['place']+r['hold'] for r in (a,b,c))
        chapters.append(dict(slots=ids,start=count,aligned=count+lead,length=lead+tail+90,
                      goal=a['goal'],layout=a['layout']))
        count+=lead+tail+90
    return chapters,count


def trace(canvas,x,y,values,lo,hi,color):
    vals=np.asarray(values)[-180:]
    if not len(vals):return
    yy=y+np.rint(90*(1-np.clip((vals-lo)/(hi-lo),0,1))).astype(np.int32)
    xx=x+537-np.arange(len(vals)-1,-1,-1,dtype=np.int32)*3
    cv2.polylines(canvas,[np.stack((xx,yy),-1)],False,color,2,cv2.LINE_AA)
    cv2.circle(canvas,(int(xx[-1]),int(yy[-1])),4,color,-1,cv2.LINE_AA)


def draw(canvas,item,x,index):
    r=item['row']
    c=COLORS[r['policy']]
    label(canvas,(x,133),NAMES[r['policy']],c,.92,2)
    m,n=item['m'],item['n']
    if index<0:
        label(canvas,(x,342),'Aligned at PLACE entry',SLATE,.69)
        return
    if not n:
        label(canvas,(x,342),r['status'].replace('_',' '),GOLD,.67)
        return
    t=min(index,n)
    i=min(t,n-1)
    done=t==n
    s=int(m['stage'][i])
    frame=int(np.searchsorted(m['frames'],i,side='right'))-1
    if done and item['final']:
        names=('Settled side','Settled overhead')
        views=item['final']
    else:
        views=[item['shots'][frame,j,:,:,::-1] for j in ((0,1),(1,2),(3,2),(3,2))[s]]
        names=(('Pickup','Wrist'),('Wrist','Hand detail'),('Rack','Hand detail'),('Rack','Hand detail'))[s]
    state=('GRASP','CARRY','PLACE','SETTLE')[s] if not done else r['status'].upper().replace('_',' ')
    exposure='End of trial' if done else 'New RGB' if i==m['frames'][frame] else 'Repeated RGB'
    label(canvas,(x,174),state,WHITE,.62,2)
    label(canvas,(x+235,174),exposure,SLATE,.55)
    label(canvas,(x+464,174),f'{t/30:5.2f} s',WHITE,.58)
    for j,im in enumerate(views):
        u=x+j*292
        fit(canvas,im,u,198,275,275)
        label(canvas,(u,502),names[j],SLATE,.58)
    gap=1000*m['q'][:t+1,7:].sum(1)
    command=1000*m['targets'][:i+1,7:].sum(1)
    tip=item['tip'][:t+1]
    label(canvas,(x,562),f'Applied gap   {command[-1]:4.1f} mm',GOLD,.64,2)
    label(canvas,(x+288,562),f'Measured   {gap[-1]:4.1f} mm',c,.64,2)
    cv2.rectangle(canvas,(x,582),(x+564,688),(58,43,30),-1)
    trace(canvas,x+10,590,command,0,81,GOLD)
    trace(canvas,x+10,590,gap,0,81,c)
    label(canvas,(x,725),f'Tip height   {tip[-1]:5.1f} mm',WHITE,.65,2)
    if r['issued_finish'] is not None and t>=r['issued_finish']:
        label(canvas,(x+289,725),f"At finish   {r['before_mm']:5.1f} mm",c,.62)
    if done:
        seen={'m':'miss','s':'seat','u':'unknown'}[r['answer']] if r['finished'] else 'unavailable'
        credit='confirmed' if r['win'] else 'unconfirmed'
        label(canvas,(x,791),f'RGB {seen}   /   Task {credit}',MINT if r['win'] else GOLD,.68,2)
    elif s==2:
        if r['issued_finish']==t:message='Policy issued FINISH'
        elif r['opened'] and t>=r['events']['O']['tick']:message='Measured opening'
        elif r['request'] and t>=r['events']['D']['tick']:message='Opening requested'
        else:message='Approach'
        label(canvas,(x,791),message,c,.70,2)
    elif s==3:
        label(canvas,(x,791),'Holding the last accepted target',c,.63,2)


def render():
    verify(ROOT,load(AUTH)['sources'])
    data=load(test.RESULT)
    book=test.ledger.authorize(test.CYCLE,test.previous(),use='screen')
    check(data['head']==book.head and data['authority']==digest(test.AUTH) and
          data['blind']==digest(test.BLIND) and test.summary(data['records'])==data['summary'],
          'Wrong result')
    chapters,count=select(data['records'])
    lookup={r['slot']:r for r in data['records']}
    pipe=subprocess.Popen(['ffmpeg','-nostdin','-n','-v','error','-f','rawvideo','-pix_fmt','bgr24',
            '-s','1920x910','-r','30','-i','-','-c:v','libx264','-threads','4','-crf','17',
            '-pix_fmt','yuv420p','-movflags','+faststart',str(FILE)],stdin=subprocess.PIPE)
    emitted=0
    for i,ch in enumerate(chapters):
        items=[native.source(lookup[k],book) for k in ch['slots']]
        check(emitted==ch['start'] and max(v['anchor'] for v in items)==ch['aligned']-emitted,
              'Wrong action alignment')
        dx,z=ch['goal']
        static=np.full((910,1920,3),INK,np.uint8)
        label(static,(39,58),'ReviseWAM  2.2     /     Learned PLACE comparison',WHITE,.94,2)
        label(static,(1155,56),f"{ch['layout']}     Offset {dx:+d} mm     Height {z} mm     {i+1} / 6",SLATE,.77,2)
        for x in (637,1273):cv2.line(static,(x,100),(x,815),(82,65,48),1)
        label(static,(38,870),'Assigned skills and grasp    /    Aligned at PLACE entry    /    30 Hz control, 10 Hz RGB    /    6 s gap history    /    Final image held    /    No simulator grade',SLATE,.645)
        for _ in range(ch['length']):
            frame=static.copy()
            for x,item in zip((36,674,1310),items,strict=True):
                draw(frame,item,x,emitted-ch['aligned']+item['anchor'])
            pipe.stdin.write(frame.tobytes())
            emitted+=1
    pipe.stdin.close()
    check(pipe.wait()==0 and count==emitted,'Incomplete movie')
    publish(RECEIPT,dict(frames=count,chapters=chapters,sha=digest(FILE),selection=digest(AUTH),
            data=digest(test.RESULT),external=False,routing=False))


if __name__=='__main__':{'register':register,'render':render}[sys.argv[1]]()
