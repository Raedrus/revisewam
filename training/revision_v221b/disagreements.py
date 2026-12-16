"""After scoring only. Show every raw RGB discrepancy, including all abstained seats."""
import sys
from io import BytesIO
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from training.revision_v2.sensors import tip_pose,finger_gap_m
from training.revision_v2.replay import camera
from training.revision_v22.contracts import load,digest,publish,check,verify,serial
from . import screen as t,tables

REPORT=t.REPORT/'disagreements.json'
PLOT=t.REPORT/'disagreements.png'


def render():
    s,g=tables.data()
    rows=[]
    for r,score in zip(s['records'],g['rows'],strict=True):
        check(r['slot']==score['slot'],'Misaligned observations')
        if (r['rgb']=='s')==score['success']:continue
        f=t.STORE/r['slot']
        check(score['scored'] and digest(f/'seal.json')==r['seal'],'Missing settled evidence')
        verify(f,load(f/'seal.json'))
        with np.load(f/'motion.npz',allow_pickle=False) as z:q=z['q'][-1]
        rows.append(dict(slot=r['slot'],parent=r['ordinal']+1,layout=r['layout'],repeat=r['repeat']+1,
            goal=r['goal'],tip_mm=1000*float(tip_pose(q)[0][2]),gap_mm=1000*float(finger_gap_m(q)),
            opening=r['events']['O']['value'],raw_rgb=r['rgb'],sensor=r['win'],physical=score['success'],
            failed_checks=[k for k,v in score['checks'].items() if not v]))
    n=len(rows)
    check(n>0,'No discrepancy gallery required')
    fig=plt.figure(figsize=(14,2.1+2.8*n),facecolor='white')
    navy,muted='#112d46','#51677b'
    fig.text(.048,.935,'When the RGB verdict and the task score differ',color=navy,size=23,weight='bold')
    fig.text(.048,.892,'All disagreements in positive credit   /   Settled camera frames and final joint readings   /   Scoring only',
             color=muted,size=13)
    for i,r in enumerate(rows):
        h=.79/n
        y=.067+(n-1-i)*h
        for j,name in enumerate(['workspace','comparison']):
            ax=fig.add_axes([.04+j*.26,y,.25,h*.91])
            ax.imshow(camera(t.STORE/r['slot']/('settled-'+name+'.png')))
            ax.axis('off')
            if i==0:ax.set_title(name.capitalize()+' RGB',loc='left',color=muted,fontsize=11)
        x=.578
        fig.text(x,y+.738*h,f"{r['layout']}    /    Group {r['parent']}    /    {r['goal'][0]:+d} mm at {r['goal'][1]} mm",fontsize=15,
                 weight='bold',color=navy)
        text=['Miss','Seat','Unknown'][['m','s','u'].index(r['raw_rgb'])]
        fig.text(x,y+.557*h,'Raw RGB     '+text+'           Task credit     '+('Yes' if r['sensor'] else 'No'),
                 fontsize=12.5,color=navy)
        fig.text(x,y+.39*h,f"Gap   {r['gap_mm']:.2f} mm         Tip height   {r['tip_mm']:.1f} mm",
                 fontsize=12.5,color=muted)
        msg='Physical seat   ·   Reviewer abstained' if r['physical'] else 'Physical failure   ·   Gripper clearance' if r['failed_checks']==['gripper_clear'] else 'Physical failure'
        fig.text(x,y+.19*h,msg,fontsize=13,weight='bold',color='#147463' if r['physical'] else '#a44310')
    fig.text(.048,.027,'The independent task score requires a final finger gap of at least 45 mm and a tip height of at least 90 mm.',size=11.5,color=muted)
    buf=BytesIO()
    fig.savefig(buf,dpi=124,format='png')
    plt.close(fig)
    return dict(sensor=digest(t.RESULT),independent=digest(t.SCORE),post_hoc=True,rows=rows),buf.getvalue()


if __name__=='__main__':
    record,image=render()
    if sys.argv[1:]==['record']:
        publish(PLOT,image)
        publish(REPORT,dict(record,plot=digest(PLOT)))
    elif sys.argv[1:]==['verify']:
        check(serial(dict(record,plot=digest(PLOT)))==serial(load(REPORT)),'Changed disagreements')
    else:raise ValueError('Unknown operation')
