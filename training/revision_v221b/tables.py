"""Reader-facing exports, generated only from complete locked readouts."""
import csv
import io
import cv2
import numpy as np
from training.revision_v22.contracts import load,digest,publish,check,verify
from training.revision_v221 import analysis
from . import screen as t

STARTS=t.REPORT/'starts.csv'
FIXED=t.REPORT/'fixed-actions.csv'
IMAGE=t.REPORT/'opportunity.png'
VIEWS=t.REPORT/'rack-views.png'
KEYS='LCADOHWSY'


def encode(rows):
    dest=io.StringIO()
    w=csv.DictWriter(dest,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return dest.getvalue().encode()


def data():
    s=load(t.RESULT)
    g=load(t.SCORE)
    check(s['authority']==digest(t.AUTH) and s['lock']==digest(t.LOCK) and g['sensor']==digest(t.RESULT)
          and s['closed_ns']<g['created'],'Unbound tables')
    return s,g


def tables(s,g):
    rows=s['records']
    analysis.population(rows)
    starts=[]
    for r,y in zip(rows,g['rows'],strict=True):
        check(r['slot']==y['slot'],'Wrong grade')
        starts.append(dict(parent=r['ordinal']+1,layout=r['layout'],repeat=r['repeat']+1,
            x_mm=r['goal'][0],height_mm=r['goal'][1],matched=r['matched'],strict_matched=r['strict'],
            exit=r['status'],calls=r['calls'],writes=r['written'],clamped_calls=r['clamps'],
            grasp=r['grasp'],carry=r['carry'],place=r['place'],settlement=r['hold'],
            **{key:r['events'][key]['value'] for key in KEYS},raw_rgb=r['rgb'],clear=r['clear'],
            physical_scored=y['scored'],physical_credit=y['success'],physical_reason=y['reason'],
            slot=r['slot'],seal=r['seal'],review_receipt=r['blind']))
    fixed=[]
    for x,z in analysis.SEVEN:
        for layout in (*analysis.LAYOUTS,'all'):
            trials=[r for r in starts if r['x_mm']==x and r['height_mm']==z and
                    (layout=='all' or r['layout']==layout)]
            fixed.append(dict(x_mm=x,height_mm=z,layout=layout,assigned=len(trials),
              **{name:sum(r[k] is True for r in trials) for name,k in (
              ('lift','L'),('entered','A'),('opened','O'),('clear','clear'),('sensor_wins','Y'),
              ('physical_scored','physical_scored'),('physical_wins','physical_credit'))},
              unknown=sum(r['Y'] is None for r in trials),
              clear_rgb_misses=sum(r['clear'] and r['raw_rgb']=='m' for r in trials)))
    return encode(starts),encode(fixed)


def show():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    s,g=data()
    grades={x['slot']:x for x in g['rows']}
    by={(r['ordinal'],r['layout'],tuple(r['goal']),r['repeat']):r for r in s['records']}
    navy='#15334a'
    muted='#4e6475'
    style={'win':('#0c796d','white','S'),'miss':('#f9cead','#792d10','M'),
           'unknown':('#fff1bb','#836008','?'),'early':('#e4eaf0','#566478','–')}
    fig=plt.figure(figsize=(14.6,8.4),facecolor='white')
    fig.text(.05,.923,'When does changing the grasp help?',fontsize=25,color=navy,weight='bold')
    fig.text(.05,.865,'Candidate B   /   All 112 assigned attempts   /   Frozen learned skills   /   Each pair of cells repeats one reset',color=muted,size=13)
    for j,layout in enumerate(analysis.LAYOUTS):
        ax=fig.add_axes([.04+.476*j,.209,.45,.585])
        ax.set_xlim(-2.8,9.65)
        ax.set_ylim(-.10,8.7)
        ax.axis('off')
        ax.text(-2.68,8.27,'IO   ·   Center stop' if j==0 else 'OI   ·   Center stop',size=16,color=navy,weight='bold')
        ax.text(-2.68,7.47,'Offset  /  height',color=muted,size=10)
        for i in range(4):ax.text(i*2.04+.87,7.47,f'Group {i+1}',ha='center',color=muted,size=10)
        ax.text(8.85,7.47,'Wins',ha='center',color=muted,size=10)
        for i,goal in enumerate(analysis.SEVEN):
            y=6-i
            label=f'{goal[0]:+d} / {goal[1]} mm' if goal[0] else '0 / 13 mm'
            ax.text(-2.66,y+.47,label,color=navy,va='center',size=11,weight='medium')
            n=0
            for group in range(4):
                for repeat in range(2):
                    r=by[group,layout,goal,repeat]
                    grade=grades[r['slot']]
                    x=group*2.04+repeat*.91
                    n+=r['win'] is True
                    k='win' if r['win'] is True else 'unknown' if r['win'] is None else 'miss' if r['clear_miss'] else 'early'
                    fill,fg,mark=style[k]
                    ax.add_patch(FancyBboxPatch((x,y+.068),.82,.81,boxstyle='round,pad=0,rounding_size=.09',fc=fill,ec='none'))
                    ax.text(x+.41,y+.46,mark,va='center',ha='center',size=11,color=fg,weight='bold')
                    if (r['win'] is True)!=grade['success']:ax.scatter(x+.72,y+.79,color='#c81956',s=27,edgecolors='white',lw=.7)
            ax.text(8.85,y+.47,f'{n}/8',color=navy,size=13,weight='bold',ha='center',va='center')
    for k,x,text in [('win',.051,'S   Sensor seat'),('miss',.204,'M   Clear RGB miss'),
                ('early',.382,'–   No clear withdrawal'),('unknown',.601,'?   Unknown task result')]:
        bg,fg,_=style[k]
        fig.text(x,.141,text,size=11,color=fg,bbox=dict(boxstyle='round,pad=.35',fc=bg,ec='none'))
    fig.text(.82,.141,'●   Credit differs',color='#c81956',size=11)
    fig.text(.05,.066,'Dots flag a difference between sensor credit and independent physical credit. Early stops earn zero in both counts.',size=11,color=muted)
    buf=io.BytesIO()
    fig.savefig(buf,format='png',dpi=145)
    plt.close(fig)
    publish(IMAGE,buf.getvalue())

    fig,axes=plt.subplots(2,3,figsize=(14,8),facecolor='white',gridspec_kw={'width_ratios':[1.35,1,1]})
    for i,layout in enumerate(analysis.LAYOUTS):
        row=next(r for r in s['records'] if r['ordinal']==0 and r['layout']==layout)
        f=t.STORE/row['slot']
        verify(f,load(f/'seal.json'))
        work=cv2.imread(str(f/'start-workspace.png'))[:,:,::-1]
        with np.load(f/'images.npz',allow_pickle=False) as z:crop=z['crops'][0,3]
        ims=[work,work[155:580,650:1075],crop]
        for j,im in enumerate(ims):
            ax=axes[i,j]
            ax.imshow(im,interpolation='nearest')
            ax.axis('off')
            ax.set_title([layout+'   /   Workspace',layout+'   /   Native detail',layout+'   /   Actor rack crop'][j],
                         fontsize=13,color=navy,loc='left',pad=9)
    fig.subplots_adjust(top=.89,bottom=.07,left=.027,right=.99,hspace=.24,wspace=.09)
    fig.suptitle('What the robot could see at reset',x=.035,y=.98,ha='left',fontsize=20,color=navy,weight='bold')
    fig.text(.04,.025,'Recorded workspace RGB and the frozen 128 × 128 rack crop. First chronological start for each layout in group 1.',size=11,color=muted)
    buf=io.BytesIO()
    fig.savefig(buf,format='png',dpi=130)
    plt.close(fig)
    publish(VIEWS,buf.getvalue())


if __name__=='__main__':
    starts,fixed=tables(*data())
    publish(STARTS,starts)
    publish(FIXED,fixed)
    show()
