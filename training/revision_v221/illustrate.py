"""Post-lock diagnostic exhibits only. Never imported by the experiment."""
from collections import Counter
from pathlib import Path
import io
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from training.revision_v21 import face
from training.revision_v2.replay import camera
from training.revision_v22.contracts import check,digest,load,publish
from . import screen as t,analysis,diagnosis,tables

NAVY='#122f44'
MUTED='#4d6576'
PHYSICAL=t.REPORT/'physical-repeats.png'
CHECK=t.REPORT/'inspection.png'
NOTE=t.REPORT/'inspection.json'


def save(fig,path):
    buf=io.BytesIO()
    fig.savefig(buf,format='png',dpi=155)
    plt.close(fig)
    publish(path,buf.getvalue())


def repeats(s,g):
    xy={(r['ordinal'],r['layout'],tuple(r['goal']),r['repeat']):y['success']
        for r,y in zip(s['records'],g['rows'],strict=True)}
    check(len(xy)==112,'Missing attempt')
    fig=plt.figure(figsize=(13.8,7.9),facecolor='white')
    fig.text(.049,.918,'Different grasps worked on opposite layouts',fontsize=23,weight='bold',color=NAVY)
    fig.text(.049,.860,'Independent physical scores    /    Each cell counts seats in two attempts on one reset group',fontsize=13,color=MUTED)
    colors=['#edf1f4','#97dbcc','#057569']
    for i,l in enumerate(('IO','OI')):
        ax=fig.add_axes([.04+.474*i,.215,.449,.578])
        ax.set_xlim(-2.35,5.15)
        ax.set_ylim(-.1,8.75)
        ax.axis('off')
        ax.text(-2.26,8.22,'IO    /    Bar on −X' if l=='IO' else 'OI    /    Bar on +X',size=15,color=NAVY,weight='bold')
        ax.text(-2.26,7.42,'Offset  /  height',color=MUTED,size=11)
        for j in range(4):ax.text(j+.45,7.42,f'G{j+1}',ha='center',color=MUTED,size=11)
        ax.text(4.6,7.42,'Total',ha='center',color=MUTED,size=11)
        for j,goal in enumerate(analysis.SEVEN):
            y=6-j
            ax.text(-2.26,y+.45,f'{goal[0]:+d} / {goal[1]} mm' if goal[0] else '0 / 13 mm',
                     color=NAVY,va='center',size=12)
            total=0
            for group in range(4):
                n=sum(xy[group,l,goal,k] for k in (0,1))
                total+=n
                ax.add_patch(FancyBboxPatch((group,y+.04),.90,.82,boxstyle='round,pad=0,rounding_size=.07',
                                             fc=colors[n],ec='none'))
                ax.text(group+.45,y+.45,str(n),ha='center',va='center',size=13,weight='bold',
                        color='white' if n==2 else NAVY if n else '#637b8c')
            ax.text(4.6,y+.45,f'{total}/8',color=NAVY,size=13,weight='bold',va='center',ha='center')
    fig.text(.05,.127,'The +22 mm grasp won twice in groups 1 and 3 on IO. The −12 mm grasp won twice only in group 4 on OI.',
             fontsize=12,color=NAVY,weight='bold')
    fig.text(.05,.066,'The registered rule required two groups in each direction. All early stops count as zero. The RGB reviewer credited no seats.',
             fontsize=11,color=MUTED)
    save(fig,PHYSICAL)


def region(image,box):
    y0,y1,x0,x1=box
    crop=image[y0:y1,x0:x1]
    mask=cv2.inRange(cv2.cvtColor(crop,cv2.COLOR_RGB2HSV),(17,89,50),(20,110,255))
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    area=max(map(cv2.contourArea,contours),default=0.)
    return crop,mask,area


def cases(s,g):
    d=load(diagnosis.REPORT)
    check(d['sensor']==digest(t.RESULT) and d['independent']==digest(t.SCORE),'Detached audit')
    grades={r['slot']:r for r in g['rows']}
    records={r['slot']:r for r in s['records']}
    examples={}
    rows=[]
    for r in d['details']:
        slot=r['slot']
        if not grades[slot]['success']:continue
        f=t.STORE/slot
        check(digest(f/'seal.json')==records[slot]['seal'],'Wrong slot')
        views=[camera(f/('settled-'+k+'.png')) for k in ('comparison','workspace')]
        values=[region(view,box) for view,box in zip(views,face.BOXES,strict=True)]
        areas=[v[2] for v in values]
        reason=r['reason']
        if reason=='outline_absent':check(areas[0]<600. and r['outlines']==[False,True],'Unexpected mask')
        rows.append(dict(slot=slot,inspection_area=areas[0],workspace_area=areas[1],reason=reason))
        examples.setdefault(reason,(slot,values))
    check(len(rows)==19 and set(examples)=={'outline_absent','joint_fit_rejected'},'Exhibit requires revision')
    fig,axs=plt.subplots(2,3,figsize=(14,8),facecolor='white')
    fig.subplots_adjust(top=.833,bottom=.103,left=.035,right=.975,wspace=.08,hspace=.24)
    fig.text(.038,.932,'Why the reviewer abstained on every physical seat',fontsize=21,color=NAVY,weight='bold')
    fig.text(.038,.880,'First recorded example of each failure mode among the 19 independently scored seats',color=MUTED,fontsize=12)
    for i,mode in enumerate(('outline_absent','joint_fit_rejected')):
        slot,v=examples[mode]
        for j,im in enumerate((v[0][0],v[0][1],v[1][0])):
            ax=axs[i,j]
            ax.imshow(im,cmap='gray',vmin=0,vmax=255)
            ax.axis('off')
            ax.set_title([('15 cases   /   Outline too small' if i==0 else '4 cases   /   Joint fit rejected'),
                           f'Inspection mask   ·   {v[0][2]:.0f} px²','Workspace RGB'][j],size=12,
                           weight='bold',color=NAVY,loc='left',pad=7)
    fig.text(.037,.038,'The frozen reviewer requires a contour area of at least 600 px² and a consistent two-view fit. Neither rule changed.',size=12,color=MUTED)
    save(fig,CHECK)
    publish(NOTE,dict(after_scoring=True,source=digest(diagnosis.REPORT),details=rows,
           selected={k:v[0] for k,v in examples.items()},figure=digest(CHECK),use='Diagnosis only'))


if __name__=='__main__':
    s,g=tables.data()
    repeats(s,g)
    cases(s,g)
