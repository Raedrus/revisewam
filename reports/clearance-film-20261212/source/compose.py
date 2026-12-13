"""Build a 30 fps film from verified, synchronous Isaac Sim replays and original frames."""
import json,sys,subprocess
from pathlib import Path
from functools import lru_cache
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
from training.rack_skills import tip_pose
from training.revision_study.receipts import digest
ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parents[1]
BASE=ROOT/'outputs/clearance-film-20261212'
W,H=1920,1080
FPS=30
BG='#0c1924'; PALE='#eaf1f5'; MUTED='#aebfcc'; LINE='#2c4352'; MINT='#74ddcc'
ACC=['#ffba84','#72dfca']
SANS='/usr/share/fonts/truetype/dejavu/DejaVuSans'
MONO=SANS+'Mono'
@lru_cache(None)
def font(size,style):
    return ImageFont.truetype((MONO if 'm' in style else SANS)+('-Bold' if 'b' in style else '')+'.ttf',size)
def label(x,y,txt,size=26,color=PALE,style='',anchor='lm'):
    dr.text((x,y),txt,font=font(size,style),fill=color,anchor=anchor)
def line(a,b,col=LINE,w=2):dr.line([a,b],fill=col,width=w)
def width(txt,size,style=''):return font(size,style).getlength(txt)
def box(x,y,w,h,color):dr.rectangle((x,y,x+w-1,y+h-1),fill=color)
def read(p):return json.loads(p.read_bytes())
def ease(x):
    u=max(0,min(1,x))
    return u*u*(3-2*u)
def require(cond):
    if not cond: raise ValueError('Replay provenance or layout check failed')
cv2.setNumThreads(1)
class Clip:
    def __init__(self,name):
        self.base=BASE/name
        self.meta=m=read(self.base/'comparison.json')
        require(all(m[k] for k in ('terminal_identical','place_identical')) and m['events']==m['source_events'])
        require(not any(m['delta_place'].values()) and not any(m['delta_enc'].values()))
        self.study='guide' if name in ('long','short') else 'coverage'
        self.src=ROOT/f'outputs/revision-study-{self.study}-dev-20261212-v1'
        self.tid=m['trial']
        self.trial=self.src/'trials'/self.tid
        self.audit=self.src/'audit/instrumentation'/self.tid
        self.log=read(self.audit/'trace.json')
        self.start,self.lift,self.arrival,self.end=np.array(m['source_events'])-30
        self.frames=np.load(self.base/'poses.npy')
        require(len(self.frames)==self.end+1 and np.array_equal(self.frames[:,0],np.arange(self.end+1)))
        self.height=[float(tip_pose(q)[0][2]*1000) for q in self.frames[:,1:10]]
        self.correct=m['old_status']=='seated'
        require(m['new_status']==m['old_status'])
        self.offset=read(self.src/'audit/trials'/self.tid/'outcomes.json')['held_offset']
        self.stop=self.log['place']['min_tip_z_m']*1000
        self.decision=self.arrival+(180 if self.correct else len(np.load(self.audit/'sensors.npz')['targets'])-105)
        if self.study=='guide':
            require(m['pickup_samples_identical'])
            trace=read(self.src/'interventions'/f'grasp-{self.tid}.json')
            a=trace['markers']['light_close']; b=trace['markers']['stroke_end']
            axis=np.array(trace['axis_rgb']); axis/=np.linalg.norm(axis)
            pts=np.array([r['pose'][:2] for r in trace['frames']])
            self.slide=(pts[a]-pts[np.clip(np.arange(self.end+1),a,b)])@axis*1000
            require(abs(self.slide[-1]-m['original_stroke']['tab_slide_mm'])<1e-6)
    def shot(self,t,mode,chapter):
        # All moving shots come from the native cameras. Holds use captured stills.
        t=min(t,self.end)
        if mode=='wrist':
            p=self.trial/'arrival-wrist.png'
            crop=(640,476,918)
        elif mode=='outcome':
            p=self.src/'scoring'/self.tid/'settled-outcome.png'
            crop=(640,476,1280)
        else:
            cam='workspace' if t<56 else 'comparison'
            p=self.base/'frames'/f'{cam}-{t:04d}.jpg'
            if t<56:
                crop=(640,492,1280)
            else:
                # Close-up on the slide and a second push-in on release.
                z=ease((t-82)/42)*(1-ease((t-211)/37))
                k=ease((t-330)/55)
                crop=(640+161*z-158*k,480+106*z+20*k,1280-525*z-302*k)
        return shot_image(str(p),*map(round,crop))
@lru_cache(maxsize=16)
def shot_image(p,cx,cy,cw):
    frame=cv2.imread(p)
    if frame is None:raise FileNotFoundError(p)
    ch=round(cw*592/890)
    x=max(0,min(1280-cw,cx-cw//2));y=max(0,min(960-ch,cy-ch//2))
    a=cv2.resize(frame[y:y+ch,x:x+cw],(890,592),interpolation=cv2.INTER_AREA if cw>=890 else cv2.INTER_CUBIC)
    return Image.fromarray(cv2.cvtColor(a,cv2.COLOR_BGR2RGB))

cases=[[Clip(n) for n in names] for names in [('long','short'),('chosen','alternative')]]
timeline=[]
for chapter,(left,right) in enumerate(cases):
    def add(t,mode,count=1):
        timeline.extend([(chapter,t,mode)]*count)
    add(0,'intro',78 if chapter==0 else 86)
    for tick in range(right.end+1):
        slow=chapter==0 and 134<=tick<218
        add(tick,'slow' if slow else 'motion',2 if slow else 1)
        if tick==left.arrival:add(tick,'wrist',109 if chapter==0 else 87)
    add(right.end,'outcome',119 if chapter==0 else 132)
ch2=next(i for i,e in enumerate(timeline) if e[0]==1)
def caption(ch,t,mode):
    if mode=='intro':
        return ['Before pickup, v3 scored both grasps at about 0.987 for seating.','A separate test kept the rack fixed and tried each grasp from the same start.'][ch]
    if mode=='wrist':
        return ['The wrist camera shows where the tab ended up between the fingers.','The two grasps delivered the tab at different positions in the hand.'][ch]
    if mode=='outcome':
        return ['Across three matched starts, +12 mm seated 0/3 times on the standard rack and 3/3 on the short rack.',
                'Only +32 mm seated the tab on this start. All three v3 seeds chose +12 mm.'][ch]
    if t<94:return ['The shorter base moves the pickup-side edge back by 19 mm.','The model chose +12 mm. The test also executed −12 mm and +32 mm.'][ch]
    if t<148:return ['Watch the gap between the orange tab and the blue rack.','The fingers close at different points along the tab.'][ch]
    if t<217:return ['The standard rack limits how far the tab can slide.','The controller commands the same 28 mm slide.'][ch]
    if t<277:return 'The fingers clamp the tab and lift it off the table.'
    if t<355:return 'The robot carries the tab to the rack and lines it up above the seat.'
    if t<420:return 'The gripper must descend to 24 mm or lower before it can open.'
    if t<525:return 'On the left, the gripper stalls too high and withdraws with the tab.'
    return 'On the right, the fingers open and the tab stays in the seat.'

def frame(i):
    global dr
    ch,t,mode=timeline[i]
    pic=Image.new('RGB',(W,H),BG)
    dr=ImageDraw.Draw(pic)
    pair=cases[ch]
    label(58,44,'ReviseWAM',29,MINT,'b')
    line((267,29),(267,59),LINE,2)
    label(293,45,['01   /   PICKUP CLEARANCE','02   /   GRASP SELECTION'][ch],23,MUTED,'mb')
    source='RECORDED WRIST IMAGES' if mode=='wrist' else 'RECORDED OUTCOMES' if mode=='outcome' else 'ISAAC SIM   /   REPLAY'
    label(1862,45,source,22,MUTED,'mb','rm')
    title=['Same grasp, different rack lengths','Same rack, different grasps'][ch]
    if mode=='wrist':title='The grip at arrival'
    if mode=='outcome':title=['Moving the rack edge changed the outcome','A different grasp worked on the same rack'][ch]
    label(56,115,title,49,PALE,'b')
    if mode in ('motion','slow'):
        clock=f'{t/30:05.2f} s'
        label(1862,116,clock,31,PALE,'m','rm')
        label(1673,117,'0.5× SPEED' if mode=='slow' else '1× SPEED',21,MINT if mode=='slow' else MUTED,'mb','rm')
    else:
        label(1860,117,('LEFT LANE    /    BLOCK 1' if mode=='intro' else 'ORIGINAL STILL FRAMES'),21,MUTED,'m','rm')
    for j,clip in enumerate(pair):
        x=[57,973][j];c=ACC[j]
        v=min(t,clip.end)
        txt=[['Standard rack   ·   142 mm','Short rack   ·   104 mm'],['v3 choice   ·   +12 mm','Alternative   ·   +32 mm']][ch][j]
        box(x,177,5,30,c)
        label(x+20,192,txt,29,PALE,'b')
        if mode=='wrist':phase='ARRIVAL'
        elif mode=='outcome':phase='SEATED' if clip.correct else 'FAILED'
        elif mode=='intro':phase='+12 mm GRASP' if not ch else 'FIXED RACK'
        elif t>clip.end:phase='END FRAME'
        elif t<clip.lift:phase='GRASP'
        elif t<clip.arrival:phase='CARRY'
        elif t<clip.end-45:phase='PLACE'
        else:phase='SETTLE'
        label(x+888,192,phase,23,c,'mb','rm')
        pic.paste(clip.shot(v,mode,ch),(x,225))
        if mode=='wrist':
            key='ARRIVAL OFFSET'; value=f'{clip.offset:+.1f} mm'
        elif mode=='outcome':
            key='FINAL STATE'; value='Seated' if j else 'Still held'
        elif mode=='intro' or t<100:
            key='GRASP OFFSET' if not ch else 'RACK LENGTH'
            value='+12 mm' if not ch else '142 mm'
        elif not ch and t<275:
            key='TAB TRAVEL';value=f'{max(0,clip.slide[v]):.1f} mm'
        elif t<355:
            key='TIP HEIGHT';value=f'{clip.height[v]:.1f} mm'
        elif v>=clip.decision:
            key='HEIGHT AT RELEASE CHECK';value=f'{clip.stop:.1f} mm'
        else:
            key='TIP HEIGHT';value=f'{clip.height[v]:.1f} mm'
        label(x+1,871,key,22,MUTED,'mb')
        label(x+890,869,value,37,c,'b','rm')
        line((x,914),(x+889,914),LINE,3)
        if key=='TAB TRAVEL':
            line((x,914),(x+round(889*max(0,clip.slide[v])/28),914),c,6)
        if key=='HEIGHT AT RELEASE CHECK':
            label(x+396,871,'RELEASE' if j else 'NO RELEASE',21,c,'mb')
    msg=caption(ch,t,mode)
    size=33
    while width(msg,size)>1798:size-=1
    label(960,984,msg,size,PALE,'','mm')
    for a,b in [(0,ch2),(ch2,len(timeline))]:
        start=57+round(1806*a/len(timeline)); end=57+round(1806*b/len(timeline))-6
        box(start,1046,end-start,5,LINE)
        if a<=i:box(start,1046,max(1,int((end-start)*min(1,(i-a+1)/(b-a)))),5,MINT)
    return pic

if __name__=='__main__':
    print('Total frames, chapter 2, duration',len(timeline),ch2,len(timeline)/FPS,flush=True)
    if 'preview' in sys.argv:
        for n in [0,115,270,407,550,585,705,845,1000,ch2+100,ch2+410,ch2+638,len(timeline)-1]:
            frame(n).resize((960,540),Image.Resampling.LANCZOS).save(BASE/f'proof-{n}.png')
    else:
        ff=subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080',
            '-r','30','-i','-','-an','-c:v','libx264','-preset','fast','-threads','6','-crf','16',
            '-vf','scale=out_color_matrix=bt709,format=yuv420p','-colorspace','bt709','-color_primaries','bt709',
            '-color_trc','bt709','-movflags','+faststart','-metadata','title=ReviseWAM | Pickup clearance and grasp selection',
            str(OUT/'ReviseWAM-clearance.mp4')],stdin=subprocess.PIPE)
        prev=None
        for i,item in enumerate(timeline):
            if prev!=item:
                buf=frame(i).tobytes()
            ff.stdin.write(buf)
            prev=item
        ff.stdin.close()
        require(ff.wait()==0)
