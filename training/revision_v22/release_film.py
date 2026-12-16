"""Show all sixteen +22 mm training starts from saved camera crops. No simulation or interpolation."""
from pathlib import Path
import subprocess
import cv2
import numpy as np
from training.revision_v2.sensors import tip_pose
from training.revision_v2.replay import unpack
from .contracts import check,digest,load,verify,publish,HERE
from .film import INK,MINT,WHITE,SLATE,GOLD,label
from .placement_film import fit
from . import clearance_demo as study,clearance_replay as replay

FILM=study.DESTINATION/'all-22mm-demonstrations.mp4'
INDEX=FILM.with_suffix('.json')


def source(row):
    f=study.BASE/'slots'/row['slot']
    check(digest(f/'seal.json')==row['seal'],'Changed recording')
    verify(f,load(f/'seal.json'))
    q=unpack(f/'motion.npz')
    shots=unpack(f/'images.npz')['crops']
    b=load(f/'outcome.json')['boundaries']
    n=len(q['targets'])
    finished=row['demonstrated']
    end=cv2.imread(str(f/'settled-comparison.png'))[344:674,364:890] if finished else None
    check(len(q['frames'])==len(shots) and n+1==len(q['q']),'Invalid recording')
    return row,q,shots,b,n,end


def tile(canvas,x,y,data,t,k):
    row,m,shots,b,n,end=data
    tick=min(n,b.get('arrival',n)+t)
    done=tick==n
    ix=np.searchsorted(m['frames'],tick,side='right')-1
    state=m['q'][tick]
    label(canvas,(x,y),row['layout']+'    /    Parent '+str(k+1),WHITE,.6,1)
    if done and end is not None:
        fit(canvas,end,x,y+16,362,202)
    else:
        for i,channel in enumerate((3,2)):
            fit(canvas,shots[ix,channel,:,:,::-1],x+184*i,y+16,178,202)
    label(canvas,(x,y+244),f'Tip {tip_pose(state)[0][2]*1000:.1f} mm',SLATE,.52)
    label(canvas,(x+184,y+244),f'Gap {state[7:].sum()*1000:.1f} mm',SLATE,.52)
    if done and end is not None:
        tag={'s':'SEAT','m':'MISS','u':'UNCERTAIN'}[row['review']]
        word='RGB  '+tag+'     /     '+('CLEAR' if row['clear'] else 'UNCLEARED')
        color=MINT if row['positive'] else GOLD
    elif done:
        word='STOP    /    '+row['status'].replace('_',' ').upper()
        color=GOLD
    elif tick>=b['withdrawal']:
        word='SETTLEMENT   /   LAST EXPOSURE'
        color=SLATE
    else:
        word='TEACHER   /   RACK + HAND'
        color=WHITE
    label(canvas,(x,y+280),word,color,.55,1)


def render():
    cv2.setNumThreads(1)
    result=load(study.RESULT)
    check(result['authority']==digest(study.AUTH) and load(replay.RESULT)['assigned']==112 and
          result['role']=='demo_fit' and not result['physical_grade'],'Incomplete fit records')
    chosen=[r for r in result['rows'] if r['goal']==[22,13]]
    groups=list(dict.fromkeys(r['group'] for r in chosen))
    check(len(chosen)==16 and len(groups)==4 and not FILM.exists(),'Wrong clip set')
    clips=[]
    frames=0
    pipe=subprocess.Popen(['ffmpeg','-nostdin','-n','-loglevel','error','-f','rawvideo','-pix_fmt',
        'bgr24','-s','1600x848','-r','10','-i','-','-c:v','libx264','-threads','3','-crf','17',
        '-pix_fmt','yuv420p','-movflags','+faststart',str(FILM)],stdin=subprocess.PIPE)
    try:
        for arm in ('yaw','level'):
            data=[source(next(r for r in chosen if r['group']==g and r['layout']==rack and
                         r['teacher']==arm)) for rack in ('IO','OI') for g in groups]
            duration=max(n-b.get('arrival',n) for _,_,_,b,n,_ in data)
            clips.append(dict(arm=arm,start_frame=frames,slots=[r['slot'] for r,*_ in data]))
            for t in range(0,duration+91,3):
                image=np.full((848,1600,3),INK,np.uint8)
                label(image,(24,43),'ReviseWAM 2.2    /    Training demonstrations',WHITE,.92,2)
                label(image,(1028,40),'Heading only' if arm=='yaw' else 'Heading + tilt',GOLD,.72,2)
                label(image,(1380,40),f'{min(t,duration)/30:.1f} s',WHITE,.74)
                label(image,(24,86),'Assigned +22 mm at 13 mm height. Learned GRASP and CARRY precede the scripted PLACE shown here.',SLATE,.67)
                for i,record in enumerate(data):
                    tile(image,26+(i%4)*394,143+(i//4)*335,record,t,i%4)
                label(image,(24,821),'Recorded views from handoff, then the settled camera. RGB calls only. No simulator grading or learned PLACE credit.',GOLD,.61)
                pipe.stdin.write(image.tobytes())
                frames+=1
    finally:
        pipe.stdin.close()
        check(pipe.wait()==0,'Encoder failure')
    publish(INDEX,dict(result=digest(study.RESULT),replay=digest(replay.RESULT),file=digest(FILM),
            code=digest(HERE/'release_film.py'),clips=clips,frames=frames,rate=10,training_only=True))
    print(frames,'recorded display frames')


if __name__=='__main__':render()
