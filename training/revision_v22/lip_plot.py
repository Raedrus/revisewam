"""Plot the held command comparison. Every point denotes one paired prefix."""
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from training.revision_v2.sensors import tip_pose
from .lip_audit import BASE,VERDICT,SCHEDULE
from .contracts import REPORT,load,check,digest


def plot():
    results=load(VERDICT)
    pairs=results['cases']
    records={r['slot']:r for r in load(SCHEDULE)['rows']}
    example=next(r for r in pairs if r['goal']==[22,13] and r['layout']=='IO')
    ink='#142B43'
    gray='#54667B'
    blue='#24509A'
    gold='#B9551B'
    green='#007568'
    plt.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':ink})
    fig,axes=plt.subplots(1,2,figsize=(15.2,8.0),gridspec_kw={'width_ratios':[1.05,1]})
    fig.subplots_adjust(left=.078,right=.975,top=.74,bottom=.24,wspace=.37)
    fig.text(.04,.941,'REVISEWAM   /   DIAGNOSTIC REPLAY',fontsize=11,fontweight='bold',color=green)
    fig.text(.04,.877,'The rack lip limited descent under identical commands',fontsize=23,fontweight='bold')
    fig.text(.04,.822,'32 recorded command sequences replayed twice. The change in minimum tip height was measured from the joint encoders.',
             fontsize=12)
    for ax in axes:
        for edge in ax.spines.values():edge.set_visible(False)
        ax.tick_params(axis='both',length=0,pad=7,labelsize=10,colors=gray)
        ax.set_axisbelow(True)
    ax=axes[0]
    ax.set_title('A   One +22 mm descent on IO',loc='left',fontsize=14,pad=13,fontweight='bold')
    u=None
    for cfg,color,tag in (('original',gold,'With lip'),('removed',green,'Without lip')):
        x=example[cfg]
        f=BASE/x['slot']
        check(x['seal']==digest(f/'seal.json') and digest(f/'path.npz')==load(f/'seal.json')['path.npz'],
              'Detached trace')
        start=records[x['slot']]['arrival']
        with np.load(f/'path.npz',allow_pickle=False) as m:
            q=m['q'][start:]
            v=m['targets'][start:]
        if u is None:u=v
        check(np.array_equal(u,v),'Unmatched commands')
        y=np.array([tip_pose(a)[0][2]*1000 for a in q])
        ax.plot(np.arange(len(y))/30,y,lw=2.5,label=tag,color=color)
    y=np.array([tip_pose(a)[0][2]*1000 for a in u])
    ax.plot((np.arange(len(y))+1)/30,y,color=gray,alpha=.8,ls='--',lw=1.4,label='Target FK')
    ax.grid(axis='y',color='#DFE6EF')
    ax.set_ylabel('Gripper tip height (mm)',fontsize=11)
    ax.set_xlabel('Time from PLACE entry (s)',fontsize=11,labelpad=9)
    ax.legend(frameon=False,fontsize=10,ncol=3,loc='upper left',bbox_to_anchor=(0,-.19))
    ax=axes[1]
    ax.set_title('B   Extra descent after lip removal',loc='left',fontsize=14,pad=13,fontweight='bold')
    grouped=defaultdict(list)
    for r in pairs:grouped[tuple(r['goal'])].append(r)
    order=[(22,13),(32,17),(12,13),(12,17)]
    for k,goal in enumerate(order):
        rows=sorted(grouped[goal],key=lambda r:(r['layout'],r['group']))
        for i,row in enumerate(rows):
            label=row['layout']
            y=3-k+(3.5-i)*.087
            x=row['delta']
            if not row['matched']:
                ax.scatter(x,y,marker='x',color=gray,s=50,zorder=4)
            else:
                ax.scatter(x,y,s=39,marker='o' if label=='IO' else 's',facecolor=blue if label=='IO' else green,
                         edgecolor='white',linewidth=.35,zorder=3)
    ax.set_yticks(range(4),[f'+{x} at {h} mm' for x,h in reversed(order)])
    ax.set_xlim(-1.6,5.45)
    ax.set_ylim(-.53,3.53)
    ax.axvline(0,color=gray,lw=.8)
    ax.axvline(2,ls='--',color=gold,lw=1.3)
    ax.set_xticks([-1,0,1,2,3,4,5])
    ax.set_xlabel('Minimum with lip − minimum without lip (mm)',fontsize=11,labelpad=9)
    ax.grid(axis='x',color='#DFE6EF')
    ax.axhline(1.5,color='#CBD5E0',lw=.8)
    handles=[Line2D([],[],ls='None',marker=m,color=c,label=l) for m,c,l in
             [('o',blue,'IO'),('s',green,'OI'),('x',gray,'Unmatched')]]
    handles.append(Line2D([],[],color=gold,ls='--',lw=1.3,label='2 mm criterion'))
    ax.legend(handles=handles,loc='upper left',bbox_to_anchor=(0,-.19),frameon=False,ncol=4,fontsize=9.5,
              handlelength=1.3,columnspacing=1.2)
    fig.text(.04,.052,'Four reset groups. All 16 outer pairs exceeded 2 mm. One +12 mm control missed the reproduction tolerance. No seating test was performed.',
             fontsize=10.5,color=gray)
    fig.savefig(REPORT/'lip-diagnostic.png',dpi=135)
    plt.close(fig)


if __name__=='__main__':plot()
