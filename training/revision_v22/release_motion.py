"""Matched recorded learned executions. The first clip starts at reset, all failures are kept."""
import subprocess
import sys
import time
import cv2
import numpy as np
from training.revision_v2.replay import unpack
from training.revision_v2.sensors import tip_pose
from . import release_valid as valid,release_ledger as ledger
from .contracts import HERE,check,verify,load,digest,publish
from .film import INK,MINT,WHITE,GOLD,SLATE,label
from .placement_film import fit

REPORT=valid.REPORT
SELECTION=REPORT/'learned-film-selection.json'
FILM=REPORT/'learned-place-22mm.mp4'
INDEX=FILM.with_suffix('.json')
PHASE=('GRASP','CARRY','PLACE','SETTLE')
NAMES={'corrected':'Learner corrections','extra_demo':'Extra demonstrations'}


def choose():
    check(not valid.VERDICT.exists() and not ledger.locked(valid.CYCLE).exists(),'Selection after outcomes')
    rows=valid.jobs()
    selected=[r['slot'] for r in rows if r['goal']==[22,13]]
    check(len(selected)==12,'Incomplete matched set')
    publish(SELECTION,dict(criterion='Every assigned +22 mm offset and 13 mm height. Both racks and policies.',
        slots=selected,created=time.time_ns(),plan=digest(valid.AUTH),code=digest(HERE/'release_motion.py')))


def source(r,by_id,book):
    f=valid.STORE/r['slot']
    record=by_id[f.name]
    check(record['seal']==book.sources[f.name].payload==digest(f/'seal.json'),'Invalid source')
    verify(f,load(f/'seal.json'))
    m=unpack(f/'motion.npz')
    views=unpack(f/'images.npz')['crops']
    n=len(m['targets'])
    check(n==record['written'] and len(m['q'])==n+1 and len(views)==len(m['frames']) and
          np.array_equal(m['targets'],np.fromfile(f/'readback.bin',np.float32).reshape(-1,9)),
          'Unverified movie')
    final=None
    if record['finished']:
        final=cv2.imread(str(f/'settled-comparison.png'))[344:674,364:890]
    return r,record,n,m,views,final


def tile(canvas,x,y,run,t):
    r,result,n,m,views,final=run
    done=t>=n
    now=min(t,n)
    label(canvas,(x,y),r['layout']+'   /   '+NAMES[r['policy']],WHITE,.68,2)
    stage=int(m['stage'][min(now,n-1)]) if n else 0
    state=m['q'][now]
    if done and final is not None:
        fit(canvas,final,x,y+12,450,244)
        color=MINT if result['win'] else GOLD
        word='RGB '+{'s':'SEAT','m':'MISS','u':'UNCERTAIN'}[result['answer']]
    else:
        i=np.searchsorted(m['frames'],now,side='right')-1
        a,b=((0,1),(1,2),(3,2),(3,2))[stage]
        for j,k in enumerate((a,b)):fit(canvas,views[i,k,:,:,::-1],x+j*230,y+10,220,244)
        word='STOP' if done else PHASE[stage]
        color=GOLD if done or stage==3 else MINT
    label(canvas,(x+477,y+62),word,color,.72,2)
    label(canvas,(x+477,y+114),f'Tip   {tip_pose(state)[0][2]*1000:.1f} mm',WHITE,.59)
    label(canvas,(x+477,y+153),f'Gap  {state[7:].sum()*1000:.1f} mm',WHITE,.59)
    label(canvas,(x+477,y+206),f'Writes   {now} / {n}',SLATE,.56)
    if done:
        note=('Clear withdrawal' if result['clear'] else 'No clear withdrawal') if final is not None else result['status']
        footer=note+'    /    '+('Sensor win' if result['win'] else 'No confirmed win')
    else:
        footer=('Pickup + wrist','Wrist + hand','Rack + hand','Settlement, last exposure')[stage]
    label(canvas,(x,y+286),footer,SLATE,.55)
    cv2.line(canvas,(x,y+309),(x+710,y+309),SLATE,1)
    cv2.line(canvas,(x,y+309),(x+round(710*now/max(n,1)),y+309),color,3)


def render():
    cv2.setNumThreads(1)
    result=load(valid.VERDICT)
    film=load(SELECTION)
    book=ledger.authorize(valid.CYCLE,valid.previous(),use='screen')
    check(result['head']==book.head and film['plan']==digest(valid.AUTH) and
          film['code']==digest(HERE/'release_motion.py') and not FILM.exists(),'Changed plan')
    rows=[r for r in valid.jobs() if r['slot'] in film['slots']]
    groups=list(dict.fromkeys(r['group'] for r in rows))
    check(len(rows)==12 and len(groups)==3,'Incomplete recording')
    by_id={r['slot']:r for r in result['records']}
    output=subprocess.Popen(['ffmpeg','-nostdin','-n','-loglevel','error','-f','rawvideo',
        '-pix_fmt','bgr24','-s','1536x894','-r','10','-i','-','-c:v','libx264','-threads','3',
        '-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(FILM)],stdin=subprocess.PIPE)
    chapters=[]
    count=0
    try:
        for i,g in enumerate(groups):
            runs=[source(next(r for r in rows if (r['group'],r['layout'],r['policy'])==(g,k,p)),by_id,book)
                  for k in ('IO','OI') for p in valid.ARMS]
            n=max(x[2] for x in runs)
            chapters.append(dict(parent=g,start_frame=count,slots=[run[0]['slot'] for run in runs]))
            for t in range(0,n+91,3):
                image=np.full((894,1536,3),INK,np.uint8)
                label(image,(26,42),'ReviseWAM 2.2    /    Learned motor policies',WHITE,.98,2)
                label(image,(1063,42),f'Parent  {i+1} / 3      {min(t,n)/30:.1f} s',MINT,.74,2)
                label(image,(26,83),'Assigned +22 mm, height 13 mm. Fixed skill order. Learned arm, jaw and finish commands.',SLATE,.68)
                for j,run in enumerate(runs):tile(image,26+(j%2)*760,140+(j//2)*359,run,t)
                label(image,(26,865),'Development only   /   Recorded sensor views at 10 Hz   /   Blind RGB review   /   No simulator score',GOLD,.63)
                output.stdin.write(image.tobytes())
                count+=1
    finally:
        output.stdin.close()
        check(output.wait()==0,'Encoding error')
    publish(INDEX,dict(selection=digest(SELECTION),source=digest(valid.VERDICT),movie=digest(FILM),
            chapters=chapters,frames=count,fps=10,autonomous_routing=False,qualification=False))


if __name__=='__main__':
    {'choose':choose,'render':render}[sys.argv[1]]()
