"""A predetermined pair of real sensor recordings, including all early exits."""
import sys
import subprocess
import time
import numpy as np
import cv2
from training.revision_v2.sensors import tip_pose
from .contracts import REPORT,ROOT,HERE,OUT,load,check,digest,publish,verify
from .entry import AUTH,SCHEDULE,STORE
from .entry_audit import RESULT,PRED,REF
from .film import label,INK,MINT,SLATE,GOLD,WHITE

LOCK=REPORT/'entry-video-selection.json'
MOVIE=REPORT/'carry-comparison.mp4'
LOG=REPORT/'entry-film.json'


def choose():
    audit=load(AUTH)
    verify(ROOT,audit['sources'])
    rows=load(SCHEDULE)['rows']
    parent=rows[0]['group']
    candidates=[r for r in rows if r['role']=='natural' and r['group']==parent and
        r['layout']=='OI' and r['mode']=='flat2' and r['goal']==[12,13]]
    pair=[next(r for r in candidates if r['arm']==k) for k in ('anchor','both')]
    check(pair[0]['match']==pair[1]['match'] and
          not any((STORE/r['slot']).exists() for r in rows if r['layout']=='OI'),'Preselection required')
    publish(LOCK,dict(registered_ns=time.time_ns(),authority=digest(AUTH),rows=pair,
                     rule='First OI parent, flat2, +12 mm and 13 mm, anchor and joint candidate. No substitutions.'))


def read(row,p,z):
    f=STORE/row['slot']
    check(p['slot']==z['slot']==f.name and p['seal']==digest(f/'seal.json'),'Mismatched film source')
    verify(f,load(f/'seal.json'))
    check(load(f/'started.json')['started_ns']>load(LOCK)['registered_ns'],'Late selection')
    with np.load(f/'motion.npz',allow_pickle=False) as m:
        q,at,u=m['q'],m['frames'],m['targets']
    with np.load(f/'images.npz',allow_pickle=False) as a:frames=a['crops']
    n=len(q)-1
    check(n==p['motion']['n']==len(u) and len(frames)==len(at) and at[0]==0 and
          np.array_equal(u,np.array(load(f/'readback.json'),np.float32).reshape(-1,9)),
          'Mismatch between film and writes')
    return dict(row=row,path=f,q=q,at=at,n=n,frames=frames,ref=z,p=p,info=load(f/'outcome.json'))


def view(image,source,t,x):
    end=source['n']
    i=min(t,end)
    stop=t>=end
    b=source['info']['boundaries']
    lifted='lift' in b and i>=b['lift']
    scheduled=source['row']['arm']=='anchor'
    caption='Original CARRY' if scheduled else 'Learned X and pitch correction'
    state=source['p']['motion']['status'].replace('_',' ').upper() if stop else ('CARRY' if lifted else 'GRASP')
    label(image,(x,121),caption,WHITE,.76,2)
    label(image,(x,156),state,GOLD if stop else MINT,.59,2)
    key=np.searchsorted(source['at'],i,side='right')-1
    crops=source['frames'][key]
    for k,j in enumerate((0,1,2)):
        pos=x+k*222
        image[175:385,pos:pos+210]=cv2.resize(crops[j][:,:,::-1],(210,210),interpolation=cv2.INTER_LINEAR)
        label(image,(pos,413),('Pickup view','Wrist view','Hand detail')[k],SLATE,.52)
    q=source['q'][i]
    fields=(f'Tick  {i} / {end}',f'Tip height  {1000*tip_pose(q)[0][2]:.1f} mm',
            f'Jaw gap  {1000*sum(q[7:]):.1f} mm')
    for j,item in enumerate(fields):
        label(image,(x+(0,188,446)[j],458),item,WHITE,.55)
    if lifted and 'requested_extra' in source['info']:
        a,angle=source['info']['requested_extra']
        label(image,(x,505),f'Extra motor goal     X {a:+.2f} mm     Pitch {angle:+.2f} deg',MINT,.62)
    if stop:
        z=source['ref']
        if 'sensors' in source['p']:
            decisions=source['p']['sensors']
            fmt={True:'admit',False:'reject',None:'unknown'}
            label(image,(x,554),'Handoff     H2 '+fmt[decisions['H2']['admit']]+
                  '     New reader '+fmt[decisions['partial']['admit']],WHITE,.58)
        else:label(image,(x,554),'Stopped before arrival',GOLD,.60)
        if z['valid'] is not None:
            label(image,(x,599),f"Optical check     X {z['x_mm']:+.2f} mm     Pitch {z['pitch_deg']:+.2f} deg",SLATE,.58)
        else:label(image,(x,599),'Optical check unavailable',SLATE,.58)
    cv2.line(image,(x,632),(x+650,632),SLATE,2)
    cv2.line(image,(x,632),(x+round(650*i/max(1,end)),632),MINT,4)


def render():
    lock=load(LOCK)
    check(RESULT.exists() and load(RESULT)['verification']==digest(REF) and
          load(REF)['lock']==digest(PRED) and lock['authority']==digest(AUTH),'No final assessment')
    def index(path):return {r['slot']:r for r in load(path)['rows']}
    px,ref=index(PRED),index(REF)
    sources=[read(r,px[r['slot']],ref[r['slot']]) for r in lock['rows']]
    pipe=subprocess.Popen(['ffmpeg','-n','-nostdin','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24',
               '-s','1440x730','-r','30','-i','-','-c:v','libx264','-threads','3','-crf','16',
               '-pix_fmt','yuv420p','-movflags','+faststart',str(MOVIE)],stdin=subprocess.PIPE)
    duration=max(s['n'] for s in sources)+90
    for t in range(duration):
        frame=np.full((730,1440,3),INK,np.uint8)
        label(frame,(36,43),'ReviseWAM 2.2     /     Two learned transports',MINT,.88,2)
        label(frame,(36,79),'Assigned grasp     +12 mm at 13 mm height       /       OI rack       /       Supported pickup       /       No PLACE',SLATE,.64)
        for x,s in zip((36,750),sources):view(frame,s,t,x)
        label(frame,(36,680),'Recorded RGB crops at 10 Hz with boundary refreshes. Controls at 30 Hz in simulation.',WHITE,.58)
        label(frame,(36,710),'Each side holds its final image when motion stops. Handoff admission is a sensor decision only.',SLATE,.55)
        pipe.stdin.write(frame.tobytes())
    pipe.stdin.close()
    check(pipe.wait()==0,'Video assembly failed')
    publish(LOG,dict(selection=digest(LOCK),video=digest(MOVIE),frames=duration,hz=30,
                   traces=[dict(seal=s['p']['seal'],ticks=s['n'],status=s['p']['motion']['status'])
                           for s in sources],placement=False,planner=False))


if __name__=='__main__':
    cv2.setNumThreads(1)
    {'choose':choose,'render':render}[sys.argv[1]]()
