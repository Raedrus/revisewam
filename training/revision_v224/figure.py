"""Within-scene shifts and held-scene errors from sealed sensor-only evidence."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from .common import REPORT,RESULT,load,check

CHART=REPORT/'lift-offsets.png'
INK='#132D42'
DIM='#536C80'
TEAL='#007B71'
GRAY='#A8BAC8'
ORANGE='#C25824'


def make():
    check(not CHART.exists(),'Keep original chart')
    record=load(RESULT)
    panel=record['effects']['lift']
    metrics=panel['results']['matched-offset']['metrics']
    cases=[r for r in panel['contrasts'] if r['kind']=='offset']
    assert len(cases)==12
    fig=plt.figure(figsize=(13.7,7.2),facecolor='white')
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.labelcolor':DIM,'text.color':INK,
                         'xtick.color':DIM,'ytick.color':INK,'font.size':10})
    fig.text(.053,.922,'How far does the tab shift in the wrist image?',weight='bold',fontsize=22)
    fig.text(.054,.871,'Before motion, each model predicts the change between two assigned grasps at a height of 13 mm.',
             size=12,color=DIM)
    fig.text(.054,.786,'Measured shift and forecasts',weight='bold',size=14)
    fig.text(.573,.786,'Mean absolute error',weight='bold',size=14)
    ax=fig.add_axes([.15,.177,.351,.514])
    bx=fig.add_axes([.685,.177,.244,.514])
    for u in (ax,bx):
        u.spines[:].set_visible(False)
        u.tick_params(axis='both',length=0,pad=7)
        u.grid(axis='x',color='#E3EAF0',linewidth=.9)
        u.set_axisbelow(True)
    for j in range(0,12,4):ax.axhspan(j-.5,j+1.5,color='#F4F7FA',zorder=-3)
    ax.axvline(0,lw=1.3,c=GRAY)
    handles={}
    for i,r in enumerate(cases):
        if not r['matched'] or r['actual'] is None:
            ax.text(.05,i,'Missing anchor' if not r['forecasts'] else 'Unavailable',
                    transform=ax.get_yaxis_transform(),ha='left',va='center',color=DIM,fontsize=9)
            continue
        vals=[r['actual'],np.mean(r['forecasts']['combined']),np.mean(r['forecasts']['command'])]
        ax.plot([min(vals),max(vals)],[i,i],color=GRAY,lw=1.3)
        for value,(label,c,marker,dy) in zip(vals,[('Measured',INK,'o',0),('Combined',TEAL,'D',-.18),
                                                      ('Command mean',ORANGE,'^',.18)]):
            handles[label]=ax.scatter(value,i+dy,s=37,zorder=5,marker=marker,color=c,edgecolor='white',linewidth=.7)
    ax.set(yticks=range(12),yticklabels=[f"{i//2+1}     "+('−12 → +12' if not i%2 else '+12 → +32') for i in range(12)],
           ylim=(11.65,-.65),xlabel='Vertical shift in pixels   /   positive is down')
    ax.legend(handles.values(),handles.keys(),frameon=False,ncol=3,loc='lower left',bbox_to_anchor=(-.29,1.034),
              fontsize=10,handletextpad=.32,columnspacing=1.5,borderaxespad=0)
    arms=['combined','command','direct','slow','fast','hidden','shuffled','blind']
    labels=['Combined','Command mean','Direct','Slow only','Fast only','Hidden regression','Swapped effects','Action blind']
    vals=[metrics[x]['mae'] for x in arms]
    check(all(v is not None for v in vals),'No supported contrast')
    for i,(key,val) in enumerate(zip(arms,vals)):
        c=TEAL if key=='combined' else ORANGE if key=='command' else GRAY
        bx.barh(i,val,height=.54,color=c)
        bx.text(val+max(vals)*.022,i,f'{val:.2f}',va='center',fontsize=10.5,weight='bold' if i<2 else 'normal')
    bx.set(ylim=(7.65,-.65),yticks=range(8),yticklabels=labels,xlim=(0,max(vals)*1.23),
           xlabel='Absolute error in pixels   /   lower is better')
    m=metrics['combined']
    fig.text(.573,.725,f"{m['usable']} of 12 pairs across {m['parents']} setups  •  equal weight per setup",size=10,color=DIM)
    fig.text(.054,.042,'REVISEWAM   /   2.2.4',fontsize=10,weight='bold',color=TEAL)
    fig.text(.234,.042,'Left shows three-seed means. Right averages errors per seed. The first setup lost its anchor before motion.',size=10,color=DIM)
    fig.savefig(CHART,dpi=165)
    plt.close(fig)


if __name__=='__main__':make()
