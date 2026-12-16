"""Prespecified primary and cold-start movies from sealed exposures. No scene reconstruction."""
from pathlib import Path
import subprocess
import cv2
import numpy as np
from training.revision_v2.replay import unpack,camera
from training.revision_v2.rgb import read_native
from training.revision_v221b.media import WIDTH,HEIGHT,INK,CARD,DIM,BRIGHT,LEFT,RIGHT,WARN,color,write,picture
from .common import *
from . import live as t,audit

VIDEO=REPORT/'live-wam.mp4'
MANIFEST=REPORT/'live-wam.json'
GRAY='#577286'


def shade(i):
    return LEFT if i%2==0 else RIGHT


def backdrop(i,row):
    img=np.empty((HEIGHT,WIDTH,3),np.uint8)
    img[:]=color(INK)
    tone=shade(i)
    write(img,48,26,'REVISEWAM   /   2.2.5      •      SENSOR-ONLY DECISIONS',21,True,tone)
    write(img,1328,27,f'RUN   {i+1}   /   4',21,True,DIM)
    kind='Continuous memory' if row['arm']=='world' else 'Memory reset at handoffs'
    write(img,46,67,f'Fixture {row["layout"]}    /    {kind}',36,True)
    choice=row['choice']
    text='No grasp selected' if not choice else f'Offset {choice[0]:+} mm     Height {choice[1]} mm'
    write(img,1053,78,text,25,True,tone)
    img[150:751,42:1003]=color(CARD)
    img[150:751,1027:1558]=color(CARD)
    write(img,47,847,'Recorded at 30 control ticks/s, with camera updates every 3 ticks and at handoffs. Playback at 2× speed.',19,False,DIM)
    return img


def scores(img,row,tone):
    write(img,1055,177,'Before motion',26,True,tone)
    write(img,1055,223,'Predicted release and clearance',20,False,DIM)
    write(img,1055,271,'Offset      Height',17,True,DIM)
    write(img,1454,271,'Score',17,True,DIM)
    if not row['predictions']:return
    for j,(action,val) in enumerate(zip(PANEL,row['predictions']['world'])):
        y=315+j*51
        fg=tone if j==row['first']['selected'] else DIM
        write(img,1054,y,f'{action.x:+4}',19,True,fg)
        write(img,1158,y,str(action.z),19,True,fg)
        img[y+7:y+19,1228:1432]=color('#364d5d')
        img[y+7:y+19,1228:1228+round(204*val)]=color(fg)
        write(img,1450,y,f'{val:.3f}',19,True,fg)
    write(img,1055,695,'Millimeters   /   7 candidates',19,False,DIM)


def draw(img,row,grade,ws,wr,stage,tick,current,mode,tone,comparison):
    x1,y1=110,48
    picture(img,ws[y1:678,x1:1160],42,150,961,601)
    if mode=='initial':
        scores(img,row,tone)
        line='WAM prediction committed before the first motor command'
    elif mode=='motion':
        write(img,1055,176,'Wrist camera',23,True,tone)
        picture(img,wr,1042,236,500,375)
        write(img,1055,642,f'Camera tick   {current}',19,False,DIM)
        write(img,1055,684,f'Jaw gap   {stage[1]:.1f} mm',23,True)
        name=stage[0]
        if any(0<=tick-k<22 for k in row['cuts']):
            line=f'Memory cleared   /   New choice    {name}'
        else:line=f'Active skill     {name}'
    else:
        write(img,1055,176,'Independent check',24,True,tone)
        if comparison is not None:
            picture(img,comparison[245:720,342:895],1040,230,505,385)
        else:write(img,1055,353,'No settled observation',22,True,WARN)
        physical=('SEATED' if grade['seated'] else 'MISSED') if grade['scored'] else 'UNSCORED'
        write(img,1055,649,physical,29,True,LEFT if grade['seated'] else WARN)
        raw={'u':'Unknown','s':'Seat','m':'Miss'}[row['rgb']]
        release='Confirmed' if row['release'] else 'Unconfirmed'
        line=f'Open and clear    {release}       /       RGB call    {raw}'
    write(img,46,781,line,26,True)
    write(img,1314,781,f'{tick/30:.2f} s',25,True,tone)
    img[762:767,44:1557]=color(GRAY)
    img[762:767,44:44+round(1513*tick/max(1,row['writes']))]=color(tone)
    return img


def chapter(sink,i,row,grade):
    folder=t.RECORDS/row['slot']
    check(row['seal']==digest(folder/'seal.json') and row['slot']==grade['slot'],'Mismatched film')
    verify(folder,load(folder/'seal.json'))
    data=unpack(folder/'motion.npz')
    steps=row['writes']
    states=('GRASP','CARRY','PLACE','SETTLE')
    current=-1
    end=None
    if grade['scored']:end=camera(folder/'settled-comparison.png')
    stream=read_native(folder,data['frames'])
    ticks=set(data['frames'].tolist())
    plate=backdrop(i,row)
    count=0
    for k in range(steps+1):
        if k in ticks:
            current,ws,wr=next(stream)
            check(current==k,'Lost frame')
        if k==0:
            frame=draw(plate.copy(),row,grade,ws,wr,None,0,current,'initial',shade(i),end)
            for _ in range(75):
                sink.write(frame.tobytes())
                count+=1
        if k%2==0 and k<steps:
            stage=(states[int(data['stage'][k])],float(data['q'][k,7:].sum())*1000.)
            frame=draw(plate.copy(),row,grade,ws,wr,stage,k,current,'motion',shade(i),end)
            sink.write(frame.tobytes())
            count+=1
    check(next(stream,None) is None,'Unused camera')
    frame=draw(plate.copy(),row,grade,ws,wr,None,steps,current,'end',shade(i),end)
    for _ in range(85):
        sink.write(frame.tobytes())
        count+=1
    return count


def make():
    cv2.setNumThreads(1)
    check(not VIDEO.exists() and not MANIFEST.exists(),'Already released')
    readings=load(audit.PROOF)
    scores_=load(t.SCORE)
    check(scores_['sensor']==digest(t.RESULT) and load(t.RESULT)['proof']==digest(audit.PROOF),'Unsealed movie')
    rows={(r['arm'],r['layout']):r for r in readings['records'] if r['draw']==0}
    grades={x['slot']:x for x in scores_['rows']}
    tmp=VIDEO.with_suffix('.tmp.mp4')
    begin=0
    chapters=[]
    with subprocess.Popen(['ffmpeg','-nostdin','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24',
           '-s',f'{WIDTH}x{HEIGHT}','-r','30','-i','-','-c:v','libx264','-threads','4','-crf','17',
           '-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],stdin=subprocess.PIPE) as proc:
        for n,(arm,side) in enumerate((('world','IO'),('world','OI'),('cold','IO'),('cold','OI'))):
            x=rows[arm,side]
            y=grades[x['slot']]
            length=chapter(proc.stdin,n,x,y)
            chapters.append(dict(arm=arm,layout=side,slot=x['slot'],start=begin,frames=length,seated=y['seated']))
            begin+=length
            print('CHAPTER',n+1,flush=True)
    check(proc.returncode==0,'Encoding failed')
    cap=cv2.VideoCapture(str(tmp))
    decoded=0
    while cap.grab():decoded+=1
    cap.release()
    check(decoded==begin,'Truncated movie')
    tmp.rename(VIDEO)
    publish(MANIFEST,dict(chapters=chapters,frames=begin,sha=digest(VIDEO),proof=digest(audit.PROOF),
                         score=digest(t.SCORE),design=digest(t.PROTOCOL),fps=30,speed=2))


if __name__=='__main__':make()
