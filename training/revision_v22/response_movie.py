"""All registered comparisons aligned at the learner's opening proposal, with no seat labels."""
import subprocess
import sys
import time
import numpy as np
import cv2
from . import completion_response as test
from .contracts import HERE,verify,digest,check,load,publish,hashes,ROOT
from .film import label,INK,MINT,WHITE,SLATE,GOLD
from .placement_film import fit

FILE=test.REPORT/'opening-response.mp4'
AUTH=FILE.with_suffix('.selection.json')
RECEIPT=FILE.with_suffix('.json')
BLUE=(247,188,103)


def selected(rows):
    order=list(dict.fromkeys(r['group'] for r in rows))
    return [[next(r['slot'] for r in rows if r['group']==group and r['layout']==layout
               and r['goal']==[12,z] and r['policy']==a and r['condition']==c)
             for a in test.POLICIES for c in test.MODES]
            for group in order for layout in ('IO','OI') for z in (13,17)]


def register():
    check(not test.RESULT.exists() and not test.ledger.locked(test.CYCLE).exists(),'Already observed')
    rows=test.jobs()
    slots=selected(rows)
    check(len(slots)==12 and len({k for group in slots for k in group})==48,'Missing interval')
    files=[test.AUTH,test.SCHEDULE,test.PLAN,HERE/'response_movie.py',HERE/'film.py',HERE/'placement_film.py']
    publish(AUTH,dict(slots=slots,sources=hashes(files),time_ns=time.time_ns(),external=False,
             selection='All 48 trials in 12 matched sets. Final second before proposal and all subsequent commands. Earlier exits as status.'))


def segments(lookup):
    groups=load(AUTH)['slots']
    check(selected(load(test.SCHEDULE)['rows'])==groups,'Changed selection')
    chapters=[]
    total=0
    for i,keys in enumerate(groups):
        items=[lookup[k] for k in keys]
        check(len({r['pair'] for r in items})==1,'Mixed comparison')
        duration=max(0 if r['trigger'] is None else r['written']-r['trigger'] for r in items)+90
        r=items[0]
        chapters.append(dict(index=i+1,slots=keys,start=total,rack=r['layout'],height=r['goal'][1],
                  group=r['group'],frames=duration))
        total+=duration
    return chapters,total


def source(r,book):
    f=test.STORE/r['slot']
    check(digest(f/'seal.json')==r['seal']==book.sources[f.name].payload,'Changed trace')
    verify(f,load(f/'seal.json'))
    item=dict(row=r)
    if r['trigger'] is None:return item
    m=test.unpack(f/'motion.npz')
    actual=test.prefix.written(f,m)
    ix=np.flatnonzero(m['stage']==2)
    teacher_free=np.fromfile(f/'learner.bin','<f4').reshape(-1,test.executor.FLOATS)
    check(len(actual)==r['written'] and len(ix)==r['place'] and
          len(teacher_free)==r['proposed'] and len(ix)>0,'Missing motion')
    z=np.array([test.tip_pose(q)[0][2] for q in m['q']])*1000
    return dict(item,m=m,z=z,start=int(ix[0]),requests=teacher_free[:,7]*2000.,
                shots=test.unpack(f/'images.npz')['crops'])


def draw(img,item,x,y,offset):
    r=item['row']
    color=MINT if r['policy']=='feedback' else BLUE
    title='Finish + feedback' if r['policy']=='feedback' else 'Finish only'
    condition='36-command delay' if r['condition']=='delay' else 'Normal'
    label(img,(x,y),title+'     /     '+condition,color,.81,2)
    at=r['trigger']
    if at is None:
        label(img,(x,y+134),'No eligible proposal',WHITE,.75,2)
        label(img,(x,y+182),r['status'].replace('_',' '),SLATE,.62)
        return
    m=item['m']
    t=min(r['written'],at+offset)
    if t<0:return
    i=min(t,r['written']-1)
    k=int(np.searchsorted(m['frames'],i,side='right'))-1
    done=t==r['written']
    ids=((0,1),(1,2),(3,2),(3,2))[int(m['stage'][i])]
    names=(('Pickup','Wrist'),('Wrist','Hand detail'),('Rack','Hand detail'),('Rack','Hand detail'))[int(m['stage'][i])]
    for j,crop in enumerate(ids):
        fit(img,item['shots'][k,crop,:,:,::-1],x+248*j,y+33,235,235)
        label(img,(x+248*j,y+300),names[j],SLATE,.58)
    label(img,(x+721,y),f'{(t-at)/30:+.2f} s',SLATE,.64)
    requested=None
    if not done and m['stage'][i]==2:requested=float(item['requests'][i-item['start']])
    values=(('Proposed gap',requested,WHITE),('Applied gap',float(m['targets'][i,7:].sum())*1000,GOLD),
            ('Measured gap',float(m['q'][t,7:].sum())*1000,color),('Tip height',item['z'][t],WHITE))
    for j,(name,value,shade) in enumerate(values):
        line=y+70+57*j
        label(img,(x+512,line),name,SLATE,.61)
        label(img,(x+711,line),'   --' if value is None else f'{value:5.1f} mm',shade,.68,2)
        if value is not None:
            end=int(np.clip(value/(120 if j==3 else 80),0,1)*304)
            cv2.line(img,(x+514,line+16),(x+818,line+16),(84,65,46),5)
            cv2.line(img,(x+514,line+16),(x+514+end,line+16),shade,5)
    label(img,(x+512,y+300),'Last observed RGB' if done else
          'New RGB' if m['frames'][k]==i else 'Repeated RGB',SLATE,.55)
    if done:
        status='Response passed' if r['response'] else 'Response failed   /   '+r['reason'].replace('_',' ')
        label(img,(x,y+358),status,MINT if r['response'] else GOLD,.65,2)
        label(img,(x+622,y+358),f"Rise {r['rise_mm']:.2f} mm",WHITE,.56)
    else:
        if t<at:message='Approach'
        elif t-at<r['assisted']:message='Intervention withholding the opening'
        elif r['finish']==t:message='Learned finish'
        elif m['stage'][i]==3:message='Final target held'
        elif r['opened'] is not None and t>=r['opened']:message='Measured opening'
        else:message='Awaiting measured opening'
        label(img,(x,y+358),message,color,.65,2)


def render():
    verify(ROOT,load(AUTH)['sources'])
    book=test.signed_screen()
    result=load(test.RESULT)
    check(result['authority']==digest(test.AUTH) and result['head']==book.head and
          test.summary(result['records'])==result['summary'] and not result['task_credit'],'Wrong study')
    lookup={r['slot']:r for r in result['records']}
    timeline,total=segments(lookup)
    pipe=subprocess.Popen(['ffmpeg','-nostdin','-n','-v','error','-f','rawvideo','-pix_fmt','bgr24',
        '-s','1824x1010','-r','30','-i','-','-c:v','libx264','-threads','4','-crf','17',
        '-pix_fmt','yuv420p','-movflags','+faststart',str(FILE)],stdin=subprocess.PIPE)
    count=0
    for chapter in timeline:
        panels=[source(lookup[k],book) for k in chapter['slots']]
        base=np.full((1010,1824,3),INK,np.uint8)
        label(base,(36,53),'ReviseWAM 2.2      /      Response to delayed opening',WHITE,.9,2)
        label(base,(1030,53),f"{chapter['rack']}     +12 mm     Height {chapter['height']} mm     Set {chapter['index']}/12",SLATE,.76)
        cv2.line(base,(912,96),(912,915),(80,65,46),1)
        cv2.line(base,(36,510),(1788,510),(80,65,46),1)
        label(base,(36,977),'Intervention study    /    Aligned at the opening proposal    /    30 Hz control, 10 Hz RGB    /    Rise measured before opening    /    No seat score',SLATE,.64)
        check(chapter['start']==count,'Changed chapter')
        for t in range(chapter['frames']):
            frame=base.copy()
            for k,item in enumerate(panels):
                draw(frame,item,36+908*(k%2),121+429*(k//2),t-30)
            pipe.stdin.write(frame.tobytes())
            count+=1
    pipe.stdin.close()
    check(pipe.wait()==0 and count==total,'Incomplete video')
    publish(RECEIPT,dict(sha=digest(FILE),frames=count,chapters=timeline,selection=digest(AUTH),
            study=digest(test.RESULT),external=False,task_credit=False))


if __name__=='__main__':{'register':register,'render':render}[sys.argv[1]]()
