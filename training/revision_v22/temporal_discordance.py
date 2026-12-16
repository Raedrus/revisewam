"""Post-lock diagnostic film of every change in sensor credit, including upstream failures."""
import subprocess
import cv2
import numpy as np
from . import temporal_pairs as audit,temporal_film as video
from .temporal_film import test,INK,MINT,GOLD,WHITE,SLATE,label
from .contracts import HERE,digest,load,check,publish

FILE=test.REPORT/'all-discordant.mp4'
RESULT=FILE.with_suffix('.json')


def selection():
    report=load(audit.RESULT)
    check(report==audit.evaluate(),'Unverified pairing')
    rows=[r for r in report['records'] if r['effect']]
    return sorted(rows,key=lambda r:(r['effect'],r['reason'][1 if r['effect']<0 else 0]!='opening',
                                     r['layout'],r['goal'],r['pair']))


def explain(rec):
    r=rec['row']
    i=np.flatnonzero(rec['m']['stage']==2)
    if not i.size:return dict(slot=r['slot'],calls=0,reason=audit.reason(r))
    cmds=rec['m']['targets'][i,7:].sum(1,dtype=np.float64)*1000
    actual=rec['m']['q'][i+1,7:].sum(1,dtype=np.float64)*1000
    return dict(slot=r['slot'],calls=len(i),reason=audit.reason(r),max_request=float(cmds.max()),
                max_measured=float(actual.max()),final_gap=float(rec['m']['q'][-1,7:].sum(dtype=np.float64)*1000),
                final_tip=float(rec['tip'][-1]))


def render():
    pairs=selection()
    book=test.ledger.authorize(test.CYCLE,test.previous(),use='screen')
    data=load(test.RESULT)
    mapping={r['slot']:r for r in data['records']}
    pipe=subprocess.Popen(['ffmpeg','-nostdin','-n','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24',
          '-s','1440x816','-r','30','-i','-','-c:v','libx264','-threads','4','-crf','17','-pix_fmt',
          'yuv420p','-movflags','+faststart',str(FILE)],stdin=subprocess.PIPE)
    n=0
    chapters=[]
    for num,pair in enumerate(pairs,1):
        records=[video.source(mapping[k],book) for k in pair['slots']]
        x,z=pair['goal']
        lost=pair['effect']==-1
        check(lost==records[0]['row']['win'] and lost!=records[1]['row']['win'],'Invalid discordance')
        lead=max(r['anchor'] for r in records)
        tail=max(r['n']-r['anchor'] for r in records)
        chapters.append(dict(start=n,aligned=n+lead,pair=pair['pair'],layout=pair['layout'],goal=pair['goal'],
                             effect=pair['effect'],sides=[explain(r) for r in records]))
        for t in range(-lead,tail+90):
            canvas=np.full((816,1440,3),INK,np.uint8)
            title='Lost sensor win' if lost else 'Gained sensor win'
            label(canvas,(32,52),f'ReviseWAM  2.2    /    {title}',GOLD if lost else MINT,.86,2)
            label(canvas,(856,51),f"{pair['layout']}    offset {x:+d} mm    height {z} mm    {num}/{len(pairs)}",WHITE,.62)
            cv2.line(canvas,(720,97),(720,735),(79,64,43),1)
            for col,rec in zip((34,752),records,strict=True):video.draw(canvas,rec,col,t+rec['anchor'])
            label(canvas,(33,782),'All changed outcomes   /   Assigned skills   /   Aligned at PLACE or earlier exit   /   30 Hz control, 10 Hz RGB   /   No simulator grade',SLATE,.555)
            pipe.stdin.write(canvas.tobytes())
            n+=1
    pipe.stdin.close()
    check(pipe.wait()==0,'Encoding failed')
    publish(RESULT,dict(sha=digest(FILE),selection=digest(audit.RESULT),verdict=digest(test.RESULT),
          script=digest(HERE/'temporal_discordance.py'),retrospective=True,
          frames=n,chapters=chapters,external=False,autonomous=False))


if __name__=='__main__':render()
