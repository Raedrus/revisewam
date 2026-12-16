"""Render the selected pair after the independent report exists. No reruns."""
from pathlib import Path
import subprocess
import numpy as np
import cv2
from training.revision_v2.sensors import tip_pose
from .contracts import REPORT,OUT,load,check,verify,digest,publish
from .film import label,INK,MINT,SLATE,GOLD,WHITE

FILM=REPORT/'supported-placement.mp4'
SELECT=REPORT/'placement-film-selection.json'
LEDGER=REPORT/'supported-motor-lock.json'
DECISION=REPORT/'supported-motor-sensor.json'
PHYSICAL=REPORT/'supported-motor-external.json'
STOP=(122,151,247)
NAMES=('GRASP','CARRY','PLACE','SETTLE')


def source(slot,chosen,*,intent=(12,13)):
    f=OUT/'supported-motor'/'slots'/slot
    check(load(f/'started.json')['started_ns']>chosen['created'],'Late video selection')
    verify(f,load(f/'seal.json'))
    def find(path,k):
        return next(x for x in load(path)[k] if x['slot']==slot)
    detail=find(DECISION,'records')
    truth=find(PHYSICAL,'rows')
    assigned=find(REPORT/'supported-motor-assignments.json','rows')
    check(detail['seal']==digest(f/'seal.json')==find(LEDGER,'cases')['seal'] and
          assigned['goal']==list(intent) and assigned['layout']=='OI','Detached example')
    with np.load(f/'motion.npz',allow_pickle=False) as seq:
        at,q,stages=seq['frames'],seq['q'],seq['stage']
        applied=seq['targets']
    with np.load(f/'images.npz',allow_pickle=False) as frames:
        v=frames['crops']
    n=len(stages)
    check(n==detail['written'] and n==len(q)-1 and len(at)==len(v) and
          np.array_equal(applied,np.fromfile(f/'readback.bin',np.float32).reshape(-1,9)),
          'Missing source data')
    final=[]
    if truth['scored']:
        for name,(a,b,c,d) in zip(('comparison','workspace'),((344,674,364,890),(190,520,660,1080))):
            image=cv2.imread(str(f/('settled-'+name+'.png')))
            final.append(image[a:b,c:d].copy())
    return dict(n=n,at=at,q=q,applied=applied,stages=stages,v=v,detail=detail,final=final,
                truth=truth,arm=assigned['arm'],match=assigned['match'],slot=f.name)


def fit(frame,image,x,y,w,h):
    scale=min(w/image.shape[1],h/image.shape[0])
    ww,hh=int(image.shape[1]*scale),int(image.shape[0]*scale)
    top=y+(h-hh)//2
    left=x+(w-ww)//2
    frame[top:top+hh,left:left+ww]=cv2.resize(image,(ww,hh),interpolation=cv2.INTER_LINEAR)


def panel(frame,x,run,t,caption=None):
    end=run['n']
    now=min(end,t)
    complete=t>=end
    data=run['detail']
    truth=run['truth']
    stage=int(run['stages'][min(now,end-1)]) if end else -1
    original=run['arm']=='anchor'
    label(frame,(x,132),caption or ('Original CARRY' if original else 'Learned X and pitch'),WHITE,.82,2)
    status=data['status'].upper().replace('_',' ') if complete else NAMES[stage]
    label(frame,(x,174),status,GOLD if complete else MINT,.62,2)
    label(frame,(x+455,174),f'{now:3d} / {end} ticks',SLATE,.60)
    j=int(np.searchsorted(run['at'],now,side='right'))-1
    if complete and run['final']:
        images=run['final']
        names=('Settled side view','Settled top view')
    else:
        i,k=((0,1),(1,2),(3,2),(3,2))[max(0,stage)]
        images=[run['v'][j,row][:,:,::-1] for row in (i,k)]
        names=(('Pickup','Wrist'),('Wrist','Hand'),('Rack','Hand'),('Rack','Hand'))[max(0,stage)]
    for k,(img,name) in enumerate(zip(images,names,strict=True)):
        left=x+344*k
        fit(frame,img,left,195,330,320)
        label(frame,(left,550),name,SLATE,.58)
    q=run['q'][now]
    label(frame,(x,598),f'Tip height   {1000*tip_pose(q)[0][2]:.1f} mm',WHITE,.64)
    label(frame,(x+344,598),f'Jaw gap   {q[7:].sum()*1000:.1f} mm',WHITE,.64)
    cv2.line(frame,(x,624),(x+666,624),SLATE,2)
    cv2.line(frame,(x,624),(x+round(666*now/max(1,end)),624),MINT,4)
    if complete:
        v={'s':'SEAT','m':'MISS','u':'UNKNOWN'}[truth['raw']] if run['final'] else 'NO REVIEW'
        y=('SEATED' if truth['success'] else 'FAILED') if truth['scored'] else 'NO WITHDRAWAL'
        label(frame,(x,674),'Blind RGB call',SLATE,.54)
        label(frame,(x+344,674),'Physical score',SLATE,.54)
        label(frame,(x,712),v,MINT if v=='SEAT' else GOLD,.75,2)
        label(frame,(x+344,712),y,MINT if truth['success'] else STOP,.75,2)
    else:
        label(frame,(x,674),'Recorded sensor views    /    10 Hz plus boundary frames',SLATE,.56)
        label(frame,(x,712),'No outcome available during motion',WHITE,.58)


def make():
    check(load(PHYSICAL)['decision']==digest(DECISION) and load(DECISION)['lock']==digest(LEDGER)
          and load(LEDGER)['authority']==load(SELECT)['authority'],'Unverified outcome')
    choice=load(SELECT)
    views=sorted([source(k,choice) for k in choice['selected']],key=lambda r:r['arm'])
    check([r['arm'] for r in views]==['anchor','both'] and views[0]['match']==views[1]['match'],
          'Changed pair')
    n=max(y['n'] for y in views)+120
    process=subprocess.Popen(['ffmpeg','-loglevel','error','-n','-nostdin','-f','rawvideo',
         '-pix_fmt','bgr24','-s','1472x820','-r','30','-i','-','-c:v','libx264','-threads','3',
         '-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(FILM)],stdin=subprocess.PIPE)
    for tick in range(n):
        a=np.full((820,1472,3),INK,np.uint8)
        label(a,(36,45),'ReviseWAM 2.2    /    First-attempt placement',MINT,.95,2)
        label(a,(36,85),'OI rack    /    Supported pickup    /    Assigned +12 mm at 13 mm height    /    Same learned GRASP and PLACE',SLATE,.61)
        for x,r in zip((36,772),views,strict=True):panel(a,x,r,tick)
        label(a,(36,766),'Prescribed skill order. All motor commands replayed. The 45-tick settlement holds the last learned target.',WHITE,.58)
        label(a,(36,798),'30 Hz simulation. Active camera crops are enlarged. Terminal images are held. Physical scores opened after the sensor verdicts.',SLATE,.52)
        process.stdin.write(a.tobytes())
    process.stdin.close()
    check(process.wait()==0,'Encoding failed')
    publish(REPORT/'supported-placement-film.json',dict(auth=digest(SELECT),movie=digest(FILM),frames=n,hz=30,
              selection=[r['slot'] for r in views],physical=digest(PHYSICAL),model_routed=False))


if __name__=='__main__':
    cv2.setNumThreads(1)
    make()
