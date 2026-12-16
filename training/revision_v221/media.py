"""Post-decision visualization of the exact 14 preselected recordings."""
from functools import lru_cache
from pathlib import Path
import subprocess
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from training.revision_v2.replay import unpack
from training.revision_v2.sensors import tip_pose
from training.revision_v22.contracts import check,load,digest,publish,verify
from . import screen as t

VIDEO=t.REPORT/'seven-grasps.mp4'
RECEIPT=t.REPORT/'seven-grasps.json'
WIDTH,HEIGHT=1600,900
INK='#101c29'
CARD='#192c3b'
DIM='#afc5d5'
BRIGHT='#f2f6f7'
LEFT='#72d9c0'
RIGHT='#86c7ff'
WARN='#ffb18c'
FG={'s':'Seat','m':'Miss','u':'Uncertain'}
STAGES=('GRASP','CARRY','PLACE','SETTLE')


def color(hexcode):
    return tuple(bytes.fromhex(hexcode[1:]))


@lru_cache(maxsize=16)
def font(size,bold):
    return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans'+('-Bold' if bold else '')+'.ttf',size)


@lru_cache(maxsize=1800)
def glyph(text,size,bold,shade):
    ft=font(size,bold)
    w=round(ft.getlength(text))+7
    canvas=Image.new('RGBA',(w,size+12))
    ImageDraw.Draw(canvas).text((1,1),text,font=ft,fill=shade)
    return np.asarray(canvas)


def write(img,x,y,text,size=20,bold=False,shade=BRIGHT):
    b=glyph(text,size,bold,shade)
    h,w=b.shape[:2]
    check(x+w<=WIDTH and y+h<=HEIGHT,'Text overflow')
    target=img[y:y+h,x:x+w]
    alpha=b[...,3:4].astype(np.float32)/255.
    target[:]=target*(1-alpha)+b[...,:3]*alpha


def picture(img,source,x,y,w,h):
    f=min(w/source.shape[1],h/source.shape[0])
    a,b=round(f*source.shape[1]),round(f*source.shape[0])
    u=x+(w-a)//2
    v=y+(h-b)//2
    img[v:v+b,u:u+a]=cv2.resize(source,(a,b),interpolation=cv2.INTER_AREA if f<1 else cv2.INTER_LINEAR)


def source(record,score,book):
    k=record['slot']
    f=t.STORE/k
    check(score['slot']==k and book.sources[k].payload==record['seal']==digest(f/'seal.json'),'Movie seal')
    verify(f,load(f/'seal.json'))
    m=unpack(f/'motion.npz')
    crops=unpack(f/'images.npz')['crops']
    n=len(m['targets'])
    check(n==record['written'] and len(m['frames'])==len(crops)
          and np.array_equal(np.fromfile(f/'readback.bin',np.float32).reshape(-1,9),m['targets']),
          'Motion evidence')
    photos={}
    for name in (['start','settled'] if score['scored'] else ['start']):
        photos[name]=[cv2.imread(str(f/(name+'-'+tag+'.png')))[y:y+h,x:x+w,::-1].copy()
            for tag,x,y,w,h in (('workspace',650,155,425,425),('comparison',345,277,545,465))]
    return dict(record=record,score=score,crops=crops,photos=photos,frames=m['frames'],stage=m['stage'],
        gap=m['q'][:,7:].sum(1)*1000,tip=[1000*tip_pose(q)[0][2] for q in m['q']],n=n)


def timeline(records,selection):
    index={r['slot']:r for r in records}
    chapters=[]
    start=0
    for k,pair in enumerate(selection):
        a,b=[index[x] for x in pair]
        check(a['group']==b['group'] and a['ordinal']==b['ordinal']==0 and
            a['repeat']==b['repeat']==0 and a['layout']=='IO' and b['layout']=='OI'
            and a['goal']==b['goal']==list(t.opportunity.SEVEN[k]),'Wrong film assignment')
        frames=40+(max(a['written'],b['written'])+1)//2+77
        chapters.append(dict(goal=a['goal'],slots=pair,frames=frames,start=start))
        start+=frames
    check(len(chapters)==7,'Missing chapter')
    return chapters,start


def panel(img,x,item,now):
    r=item['record']
    score=item['score']
    l=r['layout']
    accent=LEFT if l=='IO' else RIGHT
    n=item['n']
    tick=min(n,max(now,0))
    i=int(np.searchsorted(item['frames'],tick,side='right'))-1
    j=int(item['stage'][min(tick,n-1)]) if n else 0
    stop=now>=n
    name='Reset' if now<0 else 'Final observation' if stop else STAGES[j]
    write(img,x,152,l+'  /  '+('−X bar' if l=='IO' else '+X bar'),26,True,accent)
    write(img,x+475,155,name,22,True)
    if now<0 or (stop and score['scored']):
        frames=item['photos']['start' if now<0 else 'settled']
        labels=('Workspace','Inspection view')
    else:
        idx=((0,1),(1,2),(3,2),(3,2))[j]
        frames=[item['crops'][i,k] for k in idx]
        labels=(('Pickup','Wrist'),('Wrist','Fingers'),('Rack','Fingers'),('Rack','Fingers'))[j]
    for col,pic in enumerate(frames):
        at=x+col*365
        picture(img,pic,at,214,350,350)
        write(img,at,577,labels[col],18,False,DIM)
    img[636:640,x:x+715]=color('#40586b')
    img[635:642,x:x+round(tick/max(1,n)*715)]=color(accent)
    if not stop:
        for i,(k,v) in enumerate([('Finger gap',f"{item['gap'][tick]:.1f} mm"),
                         ('Tip height',f"{item['tip'][tick]:.1f} mm"),('Applied targets',str(tick))]):
            write(img,x+240*i,667,k,18,False,DIM)
            write(img,x+240*i,703,v,26,True)
        write(img,x,766,'Observation before motion' if now<0 else f'{tick/30:.2f} s simulated',18,False,accent)
        return
    write(img,x,667,'Blind RGB review',18,False,DIM)
    write(img,x+363,667,'Independent score',18,False,DIM)
    write(img,x,703,FG[r['rgb']] if score['scored'] else 'No withdrawal',25,True,LEFT if r['rgb']=='s' else WARN)
    verdict=('Seated' if score['success'] else 'Miss') if score['scored'] else 'No task credit'
    write(img,x+363,703,verdict,25,True,LEFT if score['success'] else WARN)
    final=r['status'].replace('_',' ').capitalize()
    write(img,x,766,f'{final}   ·   {n} applied targets',18,False,DIM)


def backdrop(i,goal):
    img=np.empty((HEIGHT,WIDTH,3),np.uint8)
    img[:]=color(INK)
    write(img,43,22,'ReviseWAM 2.2.1',31,True)
    write(img,43,71,'Candidate A   /   Assigned grasp comparison',19,False,DIM)
    x,z=goal
    write(img,642,27,f'{x:+d} mm offset    ·    {z} mm height',31,True)
    write(img,643,72,'Frozen learned skills     /     Independent resets',18,False,DIM)
    write(img,1420,32,f'{i+1:02d} / 07',25,True,DIM)
    for h in (31,817):cv2.rectangle(img,(h,127),(h+752,811),color(CARD),-1)
    write(img,45,842,'2× playback   ·   Recorded RGB and joint readings   ·   First reset group, first repeat of all seven grasps',19,False,DIM)
    return img


def decoded():
    cap=cv2.VideoCapture(str(VIDEO))
    count=0
    while True:
        ok,im=cap.read()
        if not ok:break
        check(im.shape==(HEIGHT,WIDTH,3),'Video drift')
        count+=1
    cap.release()
    return count


def make():
    cv2.setNumThreads(1)
    rows=t.jobs()
    book=t.authorized()
    s=load(t.RESULT)
    g=load(t.SCORE)
    check(s['head']==book.head and s['authority']==digest(t.AUTH) and g['sensor']==digest(t.RESULT),
          'Results not fixed')
    records={r['slot']:r for r in s['records']}
    grades={r['slot']:r for r in g['rows']}
    chapters,n=timeline(s['records'],t.film(rows))
    p=subprocess.Popen(['ffmpeg','-nostdin','-n','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24',
           '-s',f'{WIDTH}x{HEIGHT}','-r','30','-i','-','-c:v','libx264','-threads','4','-crf','17',
           '-pix_fmt','yuv420p','-movflags','+faststart',str(VIDEO)],stdin=subprocess.PIPE)
    for i,ch in enumerate(chapters):
        data=[source(records[k],grades[k],book) for k in ch['slots']]
        template=backdrop(i,ch['goal'])
        for k in range(ch['frames']):
            frame=template.copy()
            for x,item in zip((50,836),data):panel(frame,x,item,2*(k-40))
            p.stdin.write(frame.tobytes())
        print('CHAPTER',i+1,flush=True)
    p.stdin.close()
    check(p.wait()==0 and decoded()==n,'Video integrity')
    publish(RECEIPT,dict(frames=n,chapters=chapters,sha=digest(VIDEO),sensor=digest(t.RESULT),
                         independent=digest(t.SCORE),selection=digest(t.SCHEDULE),fps=30,speed=2))


if __name__=='__main__':make()
