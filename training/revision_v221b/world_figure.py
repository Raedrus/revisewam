"""Render only the frozen upstream diagnostic. No opportunity screen access."""
from io import BytesIO
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from .world_data import REPORT,RESULT,TRAIN,load,digest,check,publish

PLOT=REPORT/'command-effect.png'


def render():
    src=load(RESULT)
    check(src['lock']==digest(TRAIN) and not src['live'] and not src['external'],'Unsealed model')
    x=np.array(src['horizons'])
    navy,muted='#112d46','#51677b'
    colors=['#007d75','#b35013']
    fig=plt.figure(figsize=(13.8,7.3),facecolor='white')
    fig.text(.061,.905,'Does seeing the motor command improve the next prediction?',
                       weight='bold',fontsize=22,color=navy)
    fig.text(.061,.849,'Frozen GRASP and CARRY policies   /   28 archived pickups from two held training groups',
                       fontsize=13,color=muted)
    handles=[Line2D([0],[0],color=c,marker=m,linewidth=2.5,linestyle=l,markersize=7)
             for c,m,l in zip(colors,['o','s'],['-','--'])]
    fig.legend(handles,['Command visible','Current command masked'],loc='upper left',bbox_to_anchor=(.052,.822),
                   ncol=2,frameon=False,fontsize=12,labelcolor=navy)
    for i,name in enumerate(['GRASP','CARRY']):
        left=.068+.485*i
        ax=fig.add_axes([left,.305,.405,.336])
        sets=[src['result'][str(i)+'-'+k]['overall'] for k in ('command','masked')]
        check(sets[0]['windows']==sets[1]['windows'],'Unmatched windows')
        fig.text(left,.675,name+'      '+format(sets[0]['windows'],',')+' windows',color=navy,fontsize=15,
                 weight='bold')
        ax.set_xticks(x)
        ax.set_xlim(.68,9.32)
        ax.set_ylim(-4,104)
        ax.set_yticks([0,25,50,75,100],labels=['0%','25%','50%','75%','100%'])
        ax.tick_params(axis='both',colors=muted,length=0,labelsize=11,pad=7)
        ax.grid(axis='y',color='#dae3eb',linewidth=.9)
        ax.spines[:].set_visible(False)
        ax.set_xlabel('Consecutive control ticks matched',fontsize=11.5,color=muted,labelpad=7)
        for j,(stats,h) in enumerate(zip(sets,handles)):
            y=100*np.array(stats['prefix_rate'])
            ax.plot(x,y,color=h.get_color(),linestyle=h.get_linestyle(),marker=h.get_marker(),
                    lw=2.5,ms=7,markerfacecolor=h.get_color() if j==0 else 'white',markeredgewidth=1.6)
        fig.text(left,.174,'One-step arm error',color=muted,fontsize=11.5)
        fig.text(left+.208,.174,'One-step finger error',color=muted,fontsize=11.5)
        for k,units,offset in [('arm_mrad',' mrad',0.),('finger_mm',' mm',.208)]:
            for j,stats in enumerate(sets):
                fig.text(left+offset+.097*j,.131,f'{stats[k]:.3f}'+units,fontsize=11.6,
                         color=colors[j],weight='bold')
    fig.text(.061,.044,'A match requires the same bounded action, event and camera timing. Windows overlap. Task success was outside this comparison.',
             color=navy,fontsize=10.8)
    buf=BytesIO()
    fig.savefig(buf,format='png',dpi=140)
    plt.close(fig)
    return buf.getvalue()


if __name__=='__main__':publish(PLOT,render())
