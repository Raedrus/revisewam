"""Prespecified side-by-side recordings and complete sensor-only motor readout."""
import subprocess
import cv2
import numpy as np
from training.revision_v2.replay import unpack
from training.revision_v2.sensors import tip_pose,TOP_DOWN
from . import carry_choice_live as t,carry_choice_audit as audit
from .contracts import check,publish,verify,digest,load
from .film import label,INK,WHITE,MINT,SLATE,GOLD
from .placement_film import fit
from .completion_tables import encode

VIDEO=t.REPORT/'learned-carry.mp4'
CSV=t.REPORT/'starts.csv'
RECEIPT=VIDEO.with_suffix('.json')
NAMES={'previous':'Old model, original limits','prior_same_support':'Old model, joint support','both':'Refit, joint support'}


def table(result):
    paired={k['slot']:k for k in result['residual']['pairs']}
    parents={}
    rows=[]
    for r in result['records']:
        d=r['decision'] or {}
        tab=(r['arrival'] or {}).get('tab')
        u=r['extra'] or [None,None]
        error=paired.get(r['slot'],{})
        rows.append(dict(parent=parents.setdefault(r['group'],len(parents)+1),rack=r['layout'],
            offset_mm=r['goal'][0],height_mm=r['goal'][1],policy=r['arm'],status=r['status'],
            lift_ok=r['lift_ok'],commitment=r['commitment'],carry_writes=r['carry'],total_writes=r['written'],
            calls=r['calls'],clamps=r['clamps'],x_mm=u[0],pitch_deg=u[1],total_dx_mm=r.get('total'),
            first_change_rad=r['command'],arrival_error_mm=d.get('distance'),
            tab_x_error_mm=tab[0]-340. if tab else None,tab_pitch_deg=tab[1] if tab else None,
            old_residual_mm=error.get('prior',[None])[0],new_residual_mm=error.get('candidate',[None])[0],
            admission=d.get('admit'),reason=d.get('reason',r['status']),match=r['match'],slot=r['slot'],seal=r['seal']))
    check(len(rows)==144 and len(parents)==6,'Unexpected panel')
    return encode(list(rows[0]),rows)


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
    for keys in groups:
        rows=[records[k] for k in keys]
        check(tuple(r['arm'] for r in rows)==tuple(NAMES) and len({r['match'] for r in rows})==1,'Movie group')
        length=max(r['carry'] for r in rows)+90
        chapters.append(dict(slots=keys,rack=rows[0]['layout'],goal=rows[0]['goal'],match=rows[0]['match'],
                       start=time,frames=length))
        time+=length
    return chapters,time


def panel(canvas,x,item,offset):
    r=item['row']
    m=item['m']
    tick=max(0,min(r['written'],item['start']+offset))
    end=tick==r['written']
    i=int(np.searchsorted(m['frames'],tick,side='right'))-1
    color=MINT if r['arm']=='both' else WHITE
    label(canvas,(x,127),NAMES[r['arm']],color,.79,2)
    if offset>=0:
        if r['extra'] is not None:
            dx,deg=r['extra']
            label(canvas,(x,175),f'Chosen     {dx:+.2f} mm     {deg:+.2f} deg',WHITE,.67)
        else:label(canvas,(x,175),'No CARRY command',GOLD,.64)
    else:label(canvas,(x,175),'GRASP in progress',SLATE,.64)
    for j,k in enumerate((1,2)):
        fit(canvas,item['images'][i,k,:,:,::-1],x+254*j,197,242,242)
        label(canvas,(x+254*j,467),('Wrist RGB','Finger crop')[j],SLATE,.58)
    px,h,angle=item['poses'][tick]
    for j,(name,v) in enumerate((('Hand X',f'{px:6.1f} mm'),('Hand pitch',f'{angle:+6.2f} deg'),
            ('CARRY writes',f"{max(0,tick-item['start']):3d} / {r['carry']}"))):
        label(canvas,(x,528+j*46),name,SLATE,.66)
        label(canvas,(x+267,528+j*46),v,WHITE,.72,2)
    if end:
        d=r['decision']
        if d is None:label(canvas,(x,692),r['status'].replace('_',' '),GOLD,.68,2)
        else:
            msg='Admitted' if d['admit'] is True else ('Refused' if d['admit'] is False else 'Unresolved')
            label(canvas,(x,692),msg,MINT if d['admit'] is True else GOLD,.76,2)
            if 'distance' in d:label(canvas,(x+211,692),f"Error   {d['distance']:.2f} mm",WHITE,.62)
            label(canvas,(x,734),d['reason'].replace('_',' '),SLATE,.58)
    elif offset>=0:label(canvas,(x,692),'Learned CARRY active',color,.68)


def decode():
    cap=cv2.VideoCapture(str(VIDEO))
    n=0
    while True:
        ok,frame=cap.read()
        if not ok:break
        check(frame.shape==(850,1650,3),'Resolution changed')
        n+=1
    cap.release()
    return n


def render():
    result=load(t.RESULT)
    book=t.ledger.authorize(t.CYCLE,t.previous(),use='screen')
    check(result['head']==book.head and result['authority']==digest(t.AUTH) and
          result['summary']==audit.summarize(result['records']),'Different result')
    by={r['slot']:r for r in result['records']}
    chapters,n=timeline(by,t.film(t.jobs()))
    proc=subprocess.Popen(['ffmpeg','-nostdin','-n','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24',
              '-s','1650x850','-r','30','-i','-','-c:v','libx264','-threads','4','-crf','17',
              '-pix_fmt','yuv420p','-movflags','+faststart',str(VIDEO)],stdin=subprocess.PIPE)
    for i,ch in enumerate(chapters):
        clips=[source(by[k],book) for k in ch['slots']]
        base=np.full((850,1650,3),INK,np.uint8)
        label(base,(32,53),'ReviseWAM 2.2     /     Learned CARRY',WHITE,.93,2)
        x,z=ch['goal']
        label(base,(749,52),f"Rack {ch['rack']}      Grasp {x:+d} mm at {z} mm",MINT,.79,2)
        label(base,(1501,52),f"{i+1:02d} / 04",SLATE,.68)
        label(base,(32,807),'Independent resets   /   Goal chosen at lift   /   10 Hz RGB and 30 Hz encoders   /   Stops before PLACE',SLATE,.66)
        for x in (552,1098):cv2.line(base,(x,101),(x,744),(81,63,41),1)
        for k in range(ch['frames']):
            frame=base.copy()
            for j,clip in enumerate(clips):panel(frame,32+546*j,clip,k-30)
            proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    check(proc.wait()==0 and decode()==n,'Movie incomplete')
    publish(RECEIPT,dict(frames=n,chapters=chapters,sha=digest(VIDEO),study=digest(t.RESULT),
            selection=digest(t.SCHEDULE),task_credit=False,external=False))


if __name__=='__main__':
    publish(CSV,table(load(t.RESULT)))
    render()
