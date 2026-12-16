"""Show only the prespecified recording pairs. No simulator access or new rollouts."""
import subprocess
import cv2
import numpy as np
from training.revision_v2.replay import unpack,camera
from training.revision_v221b.media import (HEIGHT,WIDTH,write,picture,color,LEFT,RIGHT,INK,CARD,BRIGHT,DIM,WARN)
from .common import REPORT,RESULT,STORE,SCHEDULE,cfg,load,check,digest,verify,publish

VIDEO=REPORT/'assigned-grasps.mp4'
RECEIPT=REPORT/'assigned-grasps.json'
SELECTION=REPORT/'film-selection.json'
FPS=30


def capture(record):
    folder=STORE/record['slot']
    check(digest(folder/'seal.json')==record['seal'],'Stale recording')
    verify(folder,load(folder/'seal.json'))
    if not record['writes']:return dict(row=record,n=0)
    m=unpack(folder/'motion.npz')
    crops=unpack(folder/'images.npz')['crops']
    check(np.array_equal(np.fromfile(folder/'readback.bin',np.float32).reshape(-1,9),m['targets'])
          and record['writes']==len(m['targets']) and len(m['frames'])==len(crops),'Missing frames or commands')
    measured=record['stages']['0']['measurement']
    pic=camera(folder/'lift-wrist.png') if measured['boundary'] else None
    return dict(row=record,crops=crops,times=m['frames'],phase=m['stage'],n=record['writes'],
                wrist=pic,obs=measured,gap=m['q'][:,7:].sum(1)*1000)


def background(ch,items):
    img=np.empty((HEIGHT,WIDTH,3),np.uint8)
    img[:]=color(INK)
    write(img,50,27,'REVISEWAM   /   2.2.4      •      RACK-FREE TEST     /     SCENE 02',19,True,LEFT)
    write(img,1355,26,f'PAIR   {ch+1}  /  4',21,True,DIM)
    what='offset' if ch<2 else 'height'
    write(img,48,67,f'What changes when we vary grasp {what}?',38,True)
    for i,(card,item,tone) in enumerate(zip((34,814),items,(LEFT,RIGHT))):
        img[147:708,card:card+752]=color(CARD)
        dx,h=item['row']['goal']
        write(img,card+20,164,f'{"AB"[i]}     Offset {dx:+} mm     Height {h} mm',25,True,tone)
    write(img,50,837,'Assigned grasps   /   Frozen learned actors   /   Predictions logged before movement   /   No placement',22,False,DIM)
    return img


def show(img,item,left,tone,tick,review):
    n=item['n']
    if not n:
        write(img,left,350,'No motion recorded',24,True,WARN)
        return
    phase=item['phase']
    t=min(n,max(0,tick))
    idx=np.searchsorted(item['times'],t,side='right')-1
    if review:
        write(img,left+519,166,'Lift replay',23,True,DIM)
        pic=item['wrist']
        ob=item['obs']
        if pic is not None:
            picture(img,pic,left+60,217,592,444)
        if ob['visible']:
            mid=ob['midpoint_px']
            y=217+round(mid*444/960)
            img[y-1:y+2,left+42:left+115]=color(tone)
            img[y-1:y+2,left+597:left+670]=color(tone)
            write(img,left+100,663,f'Tab midpoint     {mid:.1f} pixels from top',22,True,tone)
        else:write(img,left+87,662,'No usable lift midpoint',23,True,WARN)
        return
    st=int(phase[min(t,n-1)])
    stage='Reset' if tick<0 else 'End' if tick>=n else ('GRASP','CARRY')[st]
    write(img,left+556,166,stage,23,True,DIM)
    for j,tag in enumerate((('Pickup','Wrist'),('Wrist','Fingers'))[st]):
        x=left+364*j
        picture(img,item['crops'][idx,st+j],x,227,346,346)
        write(img,x,580,tag,19,False,DIM)
    img[625:630,left:left+710]=color('#44586b')
    img[624:631,left:left+round(t/n*710)]=color(tone)
    write(img,left,648,f'{t/FPS:4.2f} s     /     Jaw gap   {item["gap"][t]:.1f} mm',23,True)


def make():
    sel=load(SELECTION)
    rows=load(REPORT/'evidence.json')
    verdict=load(RESULT)
    check(sel['schedule']==digest(SCHEDULE) and sel['pairs']==cfg()['pairs'] and sel['draw']==1
          and verdict['sensor_source']==digest(REPORT/'evidence.json'),'Unbound selection')
    by_key={r['slot']:r for r in rows['rows'] if r['draw']==sel['draw']}
    records=[r for r in verdict['effects']['lift']['contrasts'] if r['draw']==sel['draw']]
    check([r['indices'] for r in records]==sel['pairs'],'Wrong movie')
    tmp=VIDEO.with_suffix('.tmp.mp4')
    check(not VIDEO.exists() and not RECEIPT.exists(),'No overwrites')
    frames=0
    chapters=[]
    cv2.setNumThreads(1)
    with subprocess.Popen(['ffmpeg','-nostdin','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24',
             '-s',f'{WIDTH}x{HEIGHT}','-r',str(FPS),'-i','-','-c:v','libx264','-threads','3','-crf','17',
             '-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],stdin=subprocess.PIPE) as pipe:
        for i,r in enumerate(records):
            keys=[r['first'],r['second']]
            data=[capture(by_key[k]) for k in keys]
            template=background(i,data)
            n=max(x['n'] for x in data)
            begin=frames
            avg=float(np.mean(r['forecasts']['combined']))
            # One display frame per two control ticks, keeping the actual camera cadence.
            for tick in range(-72,n+148,2):
                img=template.copy()
                review=tick>=n
                for x,item,tone in zip((54,834),data,(LEFT,RIGHT)):
                    show(img,item,x,tone,tick,review)
                write(img,50,731,f'Predicted shift at lift   {avg:+.1f} px',27,True,LEFT)
                if review:
                    label='Unavailable' if r['actual'] is None else f'{r["actual"]:+.1f} px'
                    write(img,767,731,'Measured shift   '+label,27,True,RIGHT)
                    if not r['matched']:write(img,1290,734,'Unmatched resets',20,True,WARN)
                else:
                    write(img,767,731,'Synchronized recordings    /    2× speed',25,True,RIGHT)
                write(img,50,783,'B minus A in the wrist image. Positive means lower in the frame. The prediction averages three seeds.',21,False,DIM)
                pipe.stdin.write(img.tobytes())
                frames+=1
            chapters.append(dict(pair=i,slots=keys,begin=begin,frames=frames-begin))
    check(pipe.returncode==0,'Encoder failed')
    cap=cv2.VideoCapture(str(tmp))
    total=0
    while cap.grab():total+=1
    cap.release()
    check(total==frames,'Frame count changed')
    tmp.rename(VIDEO)
    publish(RECEIPT,dict(frames=frames,chapters=chapters,sha=digest(VIDEO),sensor=digest(RESULT),
                         selection=digest(SELECTION),fps=FPS,speed=2))


if __name__=='__main__':make()
