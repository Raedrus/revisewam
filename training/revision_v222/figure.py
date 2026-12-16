"""Report the locked comparison with equal parent and seed weighting."""
from io import BytesIO
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from .metrics import P,overview,publish


def plot():
    scores=overview()
    dark='#122f45'
    muted='#526978'
    colors=['#91a1ad','#b75425','#285585','#087669']
    fig=plt.figure(figsize=(14,8.4),facecolor='white')
    fig.text(.045,.922,'The motor command helps most over short horizons',fontsize=23,
             weight='bold',color=dark)
    fig.text(.045,.868,'Matched commands from frozen policies    /    Four held development groups    /    56 pickups    /    No live task score',
             fontsize=12.5,color=muted)
    for i,skill in enumerate(['GRASP','CARRY']):
        left=.05+.48*i
        fig.text(left,.793,skill,weight='bold',fontsize=16,color=dark)
        ax=fig.add_axes([left,.533,.435,.238])
        ax.set_xlim(-54,122)
        ax.set_ylim(-.6,3.6)
        ax.axis('off')
        for j,(key,label) in enumerate([('old','Prior model'),('masked','Masked'),('tracking','Linear tracker'),
                                         ('corrected','Corrected')]):
            y=3-j
            val=100*scores[skill,key]['tick_2']
            ax.text(-54,y,label,va='center',size=11.3,color=dark,weight='bold' if j==3 else 'normal')
            ax.barh(y,100,height=.52,color='#edf1f4')
            ax.barh(y,val,height=.52,color=colors[j])
            ax.text(120,y,f'{val:.2f}%',ha='right',va='center',size=11.5,color=dark,weight='bold')
    fig.text(.05,.499,'Second-command agreement. The masked model receives past controls and observations but cannot see the current target.',
             fontsize=11,color=muted)
    fig.add_artist(plt.Line2D([.05,.954],[.464,.464],transform=fig.transFigure,color='#d6e0e7',lw=1))
    fig.text(.05,.41,'Agreement through successive commands',fontsize=14.1,weight='bold',color=dark)
    fig.text(.555,.41,'When the camera refreshes',fontsize=14.1,weight='bold',color=dark)
    ax=fig.add_axes([.086,.154,.379,.218])
    x=[1,2,3,6,9]
    for s,color,m in [('GRASP',colors[3],'o'),('CARRY',colors[2],'s')]:
        y=[scores[s,'corrected'][f'tick_{k}']*100 for k in x]
        ax.plot(x,y,color=color,label=s,lw=2.2,marker=m,markersize=5)
    ax.spines[:].set_visible(False)
    ax.set_xticks(x)
    ax.set_yticks([0,50,100],labels=['0%','50%','100%'])
    ax.set_ylim(-5,106)
    ax.tick_params(axis='both',length=0,labelsize=10.5,labelcolor=muted,pad=7)
    ax.grid(axis='y',color='#dde6ea',linewidth=.9)
    ax.set_axisbelow(True)
    ax.set_xlabel('Control ticks',fontsize=11,color=muted)
    ax.legend(frameon=False,fontsize=10.5,loc='upper right')
    for x0,name in [(.555,'Second command'),(.812,'GRASP'),(.916,'CARRY')]:
        fig.text(x0,.342,name,color=muted,fontsize=11.5,ha='left' if x0==.555 else 'center')
    for i,(label,key,col) in enumerate([('Cached frame','corrected','second_cached'),
                         ('Predicted refresh','corrected','second_refresh'),('Reuse last features¹','hold_view','second_refresh')]):
        y=.286-.058*i
        fig.text(.555,y,label,color=dark,size=11.6)
        for xx,skill in [(.812,'GRASP'),(.916,'CARRY')]:
            fig.text(xx,y,f"{100*scores[skill,key][col]:.2f}%",color=colors[1] if i==1 else dark,size=12,
                     ha='center',weight='bold')
    fig.text(.555,.113,'¹ At a scheduled refresh, use zero feature change.',fontsize=10.5,color=muted)
    fig.text(.051,.037,'The first command starts from measured state. Later commands run on predicted observations. Windows overlap within each group.',
             fontsize=11,color=muted)
    buf=BytesIO()
    fig.savefig(buf,dpi=145,format='png')
    plt.close(fig)
    return buf.getvalue()


if __name__=='__main__':publish(P/'motion.png',plot())
