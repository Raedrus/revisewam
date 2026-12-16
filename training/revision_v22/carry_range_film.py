"""Real recorded CARRY practice. All four interventions for every preselected intent."""
import subprocess
import numpy as np
import cv2
from training.revision_v2.replay import unpack
from training.revision_v2.sensors import tip_pose,TOP_DOWN
from . import carry_range as t,carry_range_audit as audit
from .contracts import check,publish,verify,digest,load
from .film import label,INK,WHITE,MINT,SLATE,GOLD
from .placement_film import fit

VIDEO=t.REPORT/'carry-response.mp4'
RECEIPT=VIDEO.with_suffix('.json')
NAMES={'anchor':'Reference','x':'Horizontal only','pitch':'Pitch only','both':'Horizontal and pitch'}


def source(r,book):
    f=t.STORE/r['slot']
    check(r['seal']==book.sources[f.name].payload==digest(f/'seal.json'),'Unsealed movie input')
    verify(f,load(f/'seal.json'))
    m=unpack(f/'motion.npz')
    audit.clearance_replay.written(f,m)
    crops=unpack(f/'images.npz')['crops']
    intro=load(f/'outcome.json')['boundaries'].get('lift',len(m['targets']))
    poses=[]
    for q in m['q']:
        pos,rot,_=tip_pose(q)
        poses.append([pos[0]*1000,pos[2]*1000,audit.response_score.angle((rot@TOP_DOWN)[:,0])])
    return dict(row=r,m=m,images=crops,start=intro,poses=poses)


def timeline(records,groups):
    chapters=[]
    time=0
    for i,keys in enumerate(groups):
        rows=[records[k] for k in keys]
        check(tuple(r['arm'] for r in rows)==t.ARMS and len({r['match'] for r in rows})==1,'Movie group')
        length=max(r['carry'] for r in rows)+75
        chapters.append(dict(slots=keys,rack=rows[0]['layout'],goal=rows[0]['goal'],match=rows[0]['match'],
                       start=time,frames=length))
        time+=length
    return chapters,time


def panel(canvas,x,y,item,offset):
    r=item['row']
    m=item['m']
    tick=max(0,min(r['written'],item['start']+offset))
    end=tick==r['written']
    i=int(np.searchsorted(m['frames'],tick,side='right'))-1
    color=MINT if r['arm']=='both' else WHITE
    label(canvas,(x,y),NAMES[r['arm']],color,.79,2)
    if r['extra'] is not None:
        dx,deg=r['extra']
        label(canvas,(x+356,y),f'Goal change    {dx:+.2f} mm     {deg:+.1f} deg',SLATE,.61)
    for j,k in enumerate((1,2)):
        fit(canvas,item['images'][i,k,:,:,::-1],x+240*j,y+20,228,228)
        label(canvas,(x+240*j,y+276),('Wrist RGB','Finger crop')[j],SLATE,.58)
    px,h,angle=item['poses'][tick]
    for j,(name,v) in enumerate((('Hand X',f'{px:6.1f} mm'),('Height',f'{h:6.1f} mm'),
            ('Pitch',f'{angle:+6.2f} deg'),('Gap',f"{1000*m['q'][tick,7:].sum():6.2f} mm"))):
        label(canvas,(x+500,y+54+j*51),name,SLATE,.62)
        label(canvas,(x+619,y+54+j*51),v,WHITE,.68,2)
    label(canvas,(x+503,y+273),f"Carry writes   {max(0,tick-item['start']):3d} / {r['carry']}",SLATE,.58)
    if end:
        d=r['decision']
        if d is None:
            label(canvas,(x,y+324),r['status'].replace('_',' '),GOLD,.63,2)
        else:
            msg='Admitted' if d['admit'] is True else ('Refused' if d['admit'] is False else 'Unresolved')
            label(canvas,(x,y+324),msg+'   /   '+d['reason'].replace('_',' '),MINT if d['admit'] is True else GOLD,.64,2)
            if 'distance' in d:
                label(canvas,(x+500,y+324),f"Tab error   {d['distance']:.2f} mm",WHITE,.62)
    else:
        label(canvas,(x,y+324),'Before CARRY' if offset<0 else 'Learned CARRY in progress',SLATE,.59)


def render():
    result=load(t.RESULT)
    book=t.ledger.authorize(t.CYCLE,t.previous())
    check(result['head']==book.head and result['authority']==digest(t.AUTH) and
          result['summary']==audit.summarize(result['records']),'Different result')
    by={r['slot']:r for r in result['records']}
    chapters,n=timeline(by,t.film(t.jobs()))
    proc=subprocess.Popen(['ffmpeg','-nostdin','-n','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24',
              '-s','1728x904','-r','30','-i','-','-c:v','libx264','-threads','4','-crf','17',
              '-pix_fmt','yuv420p','-movflags','+faststart',str(VIDEO)],stdin=subprocess.PIPE)
    for i,ch in enumerate(chapters):
        clips=[source(by[k],book) for k in ch['slots']]
        base=np.full((904,1728,3),INK,np.uint8)
        label(base,(32,47),'ReviseWAM 2.2     /     CARRY practice',WHITE,.9,2)
        x,z=ch['goal']
        label(base,(695,46),f"Rack {ch['rack']}      Grasp {x:+d} mm at {z} mm",MINT,.78,2)
        label(base,(1575,46),f"{i+1:02d} / 08",SLATE,.68)
        label(base,(32,870),'Assigned practice   /   10 Hz RGB and 30 Hz encoder readings   /   Stops at handoff before PLACE',SLATE,.66)
        for k in range(ch['frames']):
            frame=base.copy()
            for j,clip in enumerate(clips):
                panel(frame,32+857*(j%2),103+378*(j//2),clip,k-15)
            proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    check(proc.wait()==0,'Encoder failure')
    check(decode()==n,'Movie truncated')
    publish(RECEIPT,dict(frames=n,chapters=chapters,sha=digest(VIDEO),study=digest(t.RESULT),
            selection=digest(t.SCHEDULE),task_credit=False,external=False))


def decode():
    cap=cv2.VideoCapture(str(VIDEO))
    n=0
    while True:
        ok,frame=cap.read()
        if not ok:break
        check(frame.shape==(904,1728,3),'Resolution changed')
        n+=1
    cap.release()
    return n


if __name__=='__main__':render()
