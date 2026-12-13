"""Uncut per-tick camera comparison at 30 fps. Ended runs hold the terminal frame."""
import subprocess, json
from pathlib import Path
import numpy as np
from PIL import Image,ImageFont,ImageDraw
import cv2
cv2.setNumThreads(1)
out=Path(__file__).resolve().parents[1]
src=out.parents[1]/'outputs/clearance-film-20261212'
font='/usr/share/fonts/truetype/dejavu/DejaVuSans'
f=ImageFont.truetype(font+'-Bold.ttf',30)
fm=ImageFont.truetype(font+'Mono.ttf',25)
small=ImageFont.truetype(font+'-Bold.ttf',21)
base=Image.new('RGB',(1920,1080),'#0c1924')
fg='#f2f4f5';dim='#adbecd';c=['#ffba84','#72dfca']
names=[['long','short'],['chosen','alternative']]
texts=[['142 mm rack   /   +12 mm grasp','104 mm rack   /   +12 mm grasp'],['v3 choice   /   +12 mm grasp','Alternative   /   +32 mm grasp']]
proc=subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','30','-i','-',
                 '-an','-c:v','libx264','-preset','fast','-threads','5','-crf','16','-vf','scale=out_color_matrix=bt709,format=yuv420p',
                 '-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-movflags','+faststart',
                 '-metadata','title=ReviseWAM | Continuous three-camera replay',str(out/'ReviseWAM-three-views.mp4')],stdin=subprocess.PIPE)
for ci,pair in enumerate(names):
    data=[json.loads((src/n/'comparison.json').read_text()) for n in pair]
    for m in data:
        assert m['terminal_identical'] and m['place_identical'] and m['source_events']==m['events']
    for t in range(max(m['frame_count'] for m in data)):
        pic=base.copy()
        d=ImageDraw.Draw(pic)
        d.text((29,34),['01    Pickup clearance','02    Grasp selection'][ci],font=f,anchor='lm',fill=fg)
        d.text((1890,34),f'REVISEWAM   /   ISAAC SIM REPLAY     1×     {t/30:05.2f} s',font=fm,anchor='rm',fill=dim)
        for k,view in enumerate(('ARM','GRIPPER','WRIST')):
            d.text((332+k*628,90),view,font=small,anchor='mm',fill=dim)
        for r,(n,m) in enumerate(zip(pair,data)):
            end=m['frame_count']-1
            tick=min(end,t)
            y=119+r*482
            for col,cam in enumerate(('workspace','comparison','wrist')):
                p=src/n/'frames'/f'{cam}-{tick:04d}.jpg'
                # Keep the full width and height in all three views.
                v=cv2.resize(cv2.imread(str(p)),(572,429),interpolation=cv2.INTER_AREA)
                pic.paste(Image.fromarray(cv2.cvtColor(v,cv2.COLOR_BGR2RGB)),(46+col*628,y))
            label='END FRAME HELD' if t>end else 'SETTLE' if t>=end-45 else 'PLACE' if t>=m['events'][2]-30 else 'CARRY' if t>=m['events'][1]-30 else 'GRASP'
            d.text((46,y+25+429),texts[ci][r],font=small,anchor='lm',fill=c[r])
            d.text((1874,y+25+429),label,font=small,anchor='rm',fill=c[r])
        proc.stdin.write(pic.tobytes())
proc.stdin.close()
assert proc.wait()==0
