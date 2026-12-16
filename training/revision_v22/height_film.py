"""Post hoc illustration from one fixed reset group. No model decision or rerendered physics."""
import subprocess
import cv2
import numpy as np
from .contracts import REPORT,check,digest,load,publish
from .placement_film import source,panel,SELECT,DECISION,PHYSICAL,LEDGER,INK,label,SLATE,MINT,WHITE

MOVIE=REPORT/'grasp-height.mp4'
NOTE=REPORT/'grasp-height-film.json'


def make():
    choice=load(SELECT)
    check(load(PHYSICAL)['decision']==digest(DECISION) and load(DECISION)['lock']==digest(LEDGER),
          'Unverified physical result')
    rows=load(REPORT/'supported-motor-assignments.json')['rows']
    arm=next(r for r in rows if r['slot'] in choice['selected'] and r['arm']=='both')
    pair=[next(r for r in rows if r['layout']==arm['layout'] and r['group']==arm['group']
               and r['arm']==arm['arm'] and r['goal']==[12,h]) for h in (13,17)]
    check(pair[0]==arm,'Wrong paired parent')
    videos=[source(r['slot'],choice,intent=tuple(r['goal'])) for r in pair]
    n=max(s['n'] for s in videos)+150
    pipe=subprocess.Popen(['ffmpeg','-loglevel','error','-n','-nostdin','-f','rawvideo','-pix_fmt','bgr24',
                '-s','1472x820','-r','30','-i','-','-c:v','libx264','-threads','3','-crf','16',
                '-pix_fmt','yuv420p','-movflags','+faststart',str(MOVIE)],stdin=subprocess.PIPE)
    for t in range(n):
        a=np.full((820,1472,3),INK,np.uint8)
        label(a,(36,45),'ReviseWAM 2.2     /     Same offset, different grasp heights',MINT,.94,2)
        label(a,(36,84),'Retrospective comparison    /    Same OI reset group    /    Identical learned policies    /    X and pitch correction',SLATE,.61)
        for x,h,v in zip((36,772),(13,17),videos,strict=True):
            panel(a,x,v,t,f'Assigned grasp     +12 mm at {h} mm height')
        label(a,(36,766),'First attempts. The experiment assigned each grasp and the skill order. The learned actors produced the motion.',WHITE,.57)
        label(a,(36,798),'30 Hz simulation    /    Recorded camera crops    /    45 settlement ticks    /    Final views held    /    Independent post-lock scores',SLATE,.50)
        pipe.stdin.write(a.tobytes())
    pipe.stdin.close()
    check(pipe.wait()==0,'Encoding error')
    publish(NOTE,dict(post_hoc=True,learned_choice=False,original_pair=digest(SELECT),
           scope='Same reset group and joint CARRY as the original OI comparison, after observing both height totals.',
           shots=[dict(slot=v['slot'],ticks=v['n'],seal=v['detail']['seal'],score=v['truth']['reason'])
                   for v in videos],decision=digest(DECISION),score=digest(PHYSICAL),frames=n,video=digest(MOVIE)))


if __name__=='__main__':
    cv2.setNumThreads(1)
    make()
