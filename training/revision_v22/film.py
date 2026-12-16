"""An audit movie of recorded RGB and measured commands. No synthetic frames."""
import subprocess
import cv2
import numpy as np
from training.revision_v2.sensors import tip_pose
from .contracts import OUT, REPORT, load, digest, verify, check, publish
from .journal import read

INK=(43,30,20)
WHITE=(243,245,243)
MINT=(188,227,116)
SLATE=(201,181,151)
GOLD=(118,190,254)


def label(image,xy,value,color=WHITE,size=.60,width=1):
    cv2.putText(image,value,xy,cv2.FONT_HERSHEY_SIMPLEX,size,color,width,cv2.LINE_AA)


def film():
    folder=OUT/'wiring'
    meta=load(REPORT/'wiring-verification.json')
    verify(folder,load(folder/'seal.json'))
    check(meta['wiring_verified'] and meta['seal']==digest(folder/'seal.json'),'Not verified')
    rows=read(folder/'journal.jsonl',meta['authority'],meta['head'])
    ack=[r['data'] for r in rows if r['kind']=='response']
    first=meta['first']
    total=meta['commands']
    x,z=first['intent']
    file=REPORT/'wiring-grasp.mp4'
    pipe=subprocess.Popen(['ffmpeg','-nostdin','-n','-loglevel','error','-f','rawvideo',
          '-pix_fmt','bgr24','-s','1440x836','-r','30','-i','-','-c:v','libx264',
          '-threads','3','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(file)],stdin=subprocess.PIPE)
    for k in range(total+60):
        t=min(k,total)
        frame=np.full((836,1440,3),INK,np.uint8)
        label(frame,(25,43),'ReviseWAM  2.2',WHITE,.94,2)
        label(frame,(340,41),'M1    /    Live learned GRASP    /    One attempt',SLATE,.66)
        label(frame,(1161,41),f'{t/30:05.2f} s   simulated',MINT,.64)
        end=t==total
        name='end' if end else f'{t-t%3:04d}'
        if t%3==0 or end:
            imgs=[cv2.resize(cv2.imread(str(folder/f'{name}-{cam}.png')),(700,525),
                interpolation=cv2.INTER_AREA) for cam in ('workspace','wrist')]
        for i,(image,text) in enumerate(zip(imgs,['Workspace','Wrist'])):
            left=14+i*712
            frame[92:617,left:left+700]=image
            label(frame,(left+8,79),text,WHITE,.6)
        label(frame,(1226,79),'RGB    /    10 Hz',SLATE,.54)
        cv2.rectangle(frame,(14,640),(1426,644),(79,67,51),-1)
        cv2.rectangle(frame,(14,640),(14+int(1412*t/total),644),MINT,-1)
        label(frame,(25,679),'CHOICE LOCKED BEFORE MOTION',SLATE,.52)
        label(frame,(25,720),f'{x:+d} mm offset     {z} mm height',WHITE,.8,2)
        label(frame,(25,760),'Seven candidates   /   Lift forecast',WHITE,.58)
        label(frame,(530,679),'ACTUATOR TARGETS',SLATE,.52)
        label(frame,(530,720),f'{t:03d} / {total} verified',MINT,.8,2)
        if t:
            q=np.asarray(ack[t-1]['q'])
            tip=1000*tip_pose(q)[0][2]
            gap=sum(q[7:])*1000
            req=sum(ack[t-1]['readback'][7:])*1000
            label(frame,(530,760),f'Tip    {tip:.1f} mm',WHITE,.58)
            label(frame,(952,679),'GRIPPER GAP    /    mm',SLATE,.52)
            label(frame,(952,720),f'{gap:.1f} measured',WHITE,.8,2)
            label(frame,(952,760),f'{req:.1f} commanded',WHITE,.58)
        status=meta['status'].upper().replace('_',' ') if end else 'GRASP'
        label(frame,(25,812),status,GOLD,.64,2)
        label(frame,(452,812),'30 Hz control    /    No carry or placement    /    Final view held for 2 s',SLATE,.58)
        pipe.stdin.write(frame.tobytes())
    pipe.stdin.close()
    check(pipe.wait()==0,'Video assembly failed')
    publish(REPORT/'wiring-film.json',dict(sha256=digest(file),source_seal=meta['seal'],
             control_ticks=total,video_frames=total+60,held_final_frames=60,control_hz=30,camera_hz=10))


if __name__=='__main__':
    film()
