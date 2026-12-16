"""Render the first matched setup and disclose the first additional failure from recorded data."""
import csv,io
from pathlib import Path
import numpy as np
import cv2
import subprocess
from training.revision_v2.rgb import read_native
from training.revision_v2.replay import unpack,camera
from training.revision_v221b.media import WIDTH,HEIGHT,INK,CARD,DIM,BRIGHT,LEFT,RIGHT,WARN,color,write,picture
from .common import *
from . import readout

VIDEO=REPORT/'matched-grasps.mp4'
MANIFEST=REPORT/'film.json'
TABLE=REPORT/'executions.csv'


def cases():
    grades=load(SCORE)
    proof=load(readout.PROOF)
    check(grades['sensor']==digest(RESULT) and load(RESULT)['proof']==digest(readout.PROOF),'Unsealed result')
    items=[]
    for x,y in zip(proof['records'],grades['rows'],strict=True):
        check(x['slot']==y['slot'],'Mismatched physical result')
        items.append((x,y))
    return items


def table(items):
    text=io.StringIO()
    w=csv.writer(text,lineterminator='\n')
    w.writerow(['setup','fixture','controller','offset_mm','height_mm','status','skills','actor_calls',
        'applied_targets','confirmed_clear','reviewer','independent_score_available','seated','slot'])
    for x,y in items:
        w.writerow([x['draw']+1,x['layout'],x['arm'],*(x['choice'] or [None,None]),x['status'],
                ' '.join(('GRASP','CARRY','PLACE')[j] for n,j,g in x['entries']),x['calls'],x['writes'],
                x['release'],x['rgb'],y['scored'],y['seated'],x['slot']])
    return text.getvalue().encode()


def selected(items):
    picked=[(x,y) for x,y in items if x['draw']==0 and x['arm']=='matched']
    check(len(picked)==2 and [x['layout'] for x,y in picked]==['IO','OI'],'Missing fixed recordings')
    extra=next(((x,y) for x,y in items if x['arm']=='matched' and not y['seated']),None)
    if extra and extra[0]['draw']!=0:picked.append(extra)
    return picked


def template(x,i,tone):
    img=np.empty((HEIGHT,WIDTH,3),np.uint8)
    img[:]=color(INK)
    write(img,44,26,'REVISEWAM   /   2.2.5B      •      LEARNED SKILLS',20,True,tone)
    write(img,1234,26,'LIVE SIMULATION',20,True,DIM)
    name='First setup' if i<2 else 'First additional miss'
    write(img,43,71,f'{name}   /   Fixture '+x['layout'],36,True)
    label='No grasp' if x['choice'] is None else 'Offset {:+} mm     Height {} mm'.format(*x['choice'])
    write(img,1047,79,label,25,True,tone)
    img[143:751,42:1004]=color(CARD)
    img[143:751,1030:1558]=color(CARD)
    write(img,45,843,'Native RGB recordings   /   30 control ticks per simulated second   /   Images every 3 ticks and at handoffs   /   2× playback',19,False,DIM)
    return img


def chapter(pipe,x,y,i):
    f=STORE/x['slot']
    check(x['seal']==digest(f/'seal.json'),'Detached movie')
    verify(f,load(f/'seal.json'))
    m=unpack(f/'motion.npz')
    ticks=set(m['frames'])
    stream=read_native(f,m['frames'])
    n=len(m['targets'])
    tone=LEFT if i!=1 else RIGHT
    base=template(x,i,tone)
    count=0
    def send(img,repeat=1):
        nonlocal count
        data=img.tobytes()
        for _ in range(repeat):
            pipe.write(data)
            count+=1
    for t in range(n+1):
        if t in ticks:
            k,ws,wr=next(stream)
            check(k==t,'Recording order')
        if t%2!=0 and t<n:continue
        img=base.copy()
        picture(img,ws[48:685,100:1170],42,143,962,608)
        if t==0:
            intro=img.copy()
            write(intro,1056,174,'Choose a grasp',27,True,tone)
            write(intro,1056,225,'Predicted release and clearance',20,False,DIM)
            write(intro,1056,278,'Offset     Height                     Prediction',17,True,DIM)
            if x['predictions']:
                for j,(action,value) in enumerate(zip(PANEL,x['predictions']['matched'])):
                    line=315+50*j
                    chosen=x['first']['selected']==j
                    fg=tone if chosen else DIM
                    write(intro,1054,line,f'{action.x:+4}',19,True,fg)
                    write(intro,1153,line,str(action.z),19,True,fg)
                    intro[line+7:line+19,1222:1425]=color('#425870')
                    intro[line+7:line+19,1222:1222+round(203*value)]=color(fg)
                    write(intro,1441,line,f'{value:.3f}',20,True,fg)
            write(intro,1055,688,'Offset and height in mm',19,False,DIM)
            write(intro,43,782,'The model locks its choice before sending a motor command.',26,True)
            send(intro,86)
        if t==n:break
        stage=('GRASP','CARRY','PLACE','SETTLE')[m['stage'][t]]
        write(img,1056,170,'Wrist camera',25,True,tone)
        picture(img,wr,1044,232,500,375)
        write(img,1056,631,f'Camera tick   {k}',20,False,DIM)
        write(img,1056,680,f'Jaw gap   {float(m["q"][t,7:].sum())*1000:.1f} mm',24,True)
        label='Settling after withdrawal' if stage=='SETTLE' else 'Selected skill     '+stage
        write(img,44,783,label,26,True)
        write(img,1272,783,f'{t/30:.2f} s',25,True,tone)
        img[761:767,44:1556]=color('#425870')
        img[761:767,44:44+round(1512*t/max(n,1))]=color(tone)
        send(img)
    check(next(stream,None) is None,'Trailing frames')
    write(img,1055,171,'Independent result',25,True,tone)
    if y['scored']:
        pic=camera(f/'settled-comparison.png')
        picture(img,pic[235:720,335:900],1046,230,498,393)
    else:write(img,1055,362,'No settled sample',24,True,WARN)
    verdict='SEATED' if y['seated'] else ('MISSED' if y['scored'] else 'UNSCORED')
    write(img,1055,648,verdict,29,True,LEFT if y['seated'] else WARN)
    verdicts={'s':'Seat','m':'Miss','u':'Unknown'}
    cleared='Confirmed' if x['release'] else 'Unconfirmed'
    write(img,45,783,'Open and clear     '+cleared+'       /       RGB call     '+verdicts[x['rgb']],26,True)
    send(img,94)
    return count


def make():
    cv2.setNumThreads(1)
    records=cases()
    raw=table(records)
    if not TABLE.exists():publish(TABLE,raw)
    else:check(raw==TABLE.read_bytes(),'Different comparison table')
    check(not VIDEO.exists() and not MANIFEST.exists(),'Movie already finished')
    tmp=VIDEO.with_suffix('.tmp.mp4')
    count=0
    chapters=[]
    with subprocess.Popen(['ffmpeg','-nostdin','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24',
           '-s',f'{WIDTH}x{HEIGHT}','-r','30','-i','-','-c:v','libx264','-threads','3','-crf','17',
           '-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],stdin=subprocess.PIPE) as proc:
        for i,(x,y) in enumerate(selected(records)):
            n=chapter(proc.stdin,x,y,i)
            chapters.append(dict(slot=x['slot'],layout=x['layout'],start=count,frames=n,seated=y['seated']))
            count+=n
    check(proc.returncode==0,'Encoding error')
    cap=cv2.VideoCapture(str(tmp))
    decoded=0
    while cap.grab():decoded+=1
    cap.release()
    check(count==decoded,'Missing frames')
    tmp.rename(VIDEO)
    publish(MANIFEST,dict(chapters=chapters,frames=count,sha=digest(VIDEO),fps=30,speed=2,
           independent=digest(SCORE),proof=digest(readout.PROOF),protocol=digest(PLAN)))


if __name__=='__main__':make()
