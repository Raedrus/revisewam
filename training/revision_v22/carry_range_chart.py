"""All assigned arrivals by reset and intervention, without discarding refusals."""
import io
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from . import carry_range as t,carry_range_audit as audit
from .contracts import load,check,publish

FILE=t.REPORT/'arrivals.png'
INK='#142f41'
GREY='#52697c'
STYLES={'accept':('#d4f0e9','#075944'),'refuse':('#ffded1','#922f0b'),
        'unknown':('#ffefbb','#715600'),'early':('#e5ebf0','#485d6d')}


def classify(r):
    d=r['decision']
    if d is None:return 'early','Stop'
    mark={True:'accept',False:'refuse',None:'unknown'}[d['admit']]
    return mark,(f"{d['distance']:.1f}" if 'distance' in d else 'N/A')


def draw():
    result=load(t.RESULT)
    check(result['summary']==audit.summarize(result['records']),'Changed summary')
    r=result['records']
    by={(a['group'],tuple(a['goal']),a['arm']):a for a in r}
    groups=list(dict.fromkeys(a['group'] for a in r))
    check(len(groups)==6 and len(by)==96,'Incomplete panel')
    fig=plt.figure(figsize=(13.7,8.65),facecolor='white')
    fig.text(.05,.933,'Where did the tab arrive after CARRY?',fontsize=23,color=INK,weight='bold')
    fig.text(.05,.887,'Each cell shows the estimated horizontal distance to the station in mm. Colors give the frozen handoff decision.',
             fontsize=12,color=GREY)
    for i,goal in enumerate(t.GOALS):
        ax=fig.add_axes([.043+.477*(i%2),.548-.354*(i//2),.435,.283])
        ax.set_xlim(-2.55,7.15)
        ax.set_ylim(-.1,5.2)
        ax.axis('off')
        ax.text(-2.46,4.8,f'Grasp {goal[0]:+d} mm at {goal[1]} mm',color=INK,weight='bold',size=14)
        for j,g in enumerate(groups):
            ax.text(j+.47,4.15,f"{by[g,goal,'anchor']['layout']} {j+1}",ha='center',color=GREY,size=10)
        ax.text(6.5,4.15,'Admit',size=10,color=GREY,ha='center')
        for k,(arm,name) in enumerate(zip(t.ARMS,['Reference','Pitch only','Horizontal','Both'])):
            y=3-k
            ax.text(-2.46,y+.46,name,size=12,color=INK,va='center')
            for j,g in enumerate(groups):
                mark,v=classify(by[g,goal,arm])
                fill,color=STYLES[mark]
                ax.add_patch(FancyBboxPatch((j,y+.03),.95,.86,boxstyle='round,pad=0,rounding_size=.09',
                                            fc=fill,ec='none'))
                ax.text(j+.475,y+.46,v,ha='center',va='center',color=color,size=11,weight='medium')
            n=sum(audit.admitted(by[g,goal,arm]) for g in groups)
            ax.text(6.52,y+.46,f'{n}/6',color=INK,size=12,weight='bold',ha='center',va='center')
    for i,(key,name) in enumerate(zip(STYLES,['Admitted','Refused','Uncertain','Earlier stop'])):
        fill,color=STYLES[key]
        fig.text(.051+i*.15,.132,name,size=11,color=color,bbox=dict(boxstyle='round,pad=.36',fc=fill,ec='none'))
    fig.text(.05,.075,'Six reset groups, 96 fresh practice attempts. Each row uses the same learned GRASP and CARRY weights.',size=11,color=GREY)
    fig.text(.05,.044,'Admission also requires visibility, possession, acceptable orientation and an uncertainty margin. No placement was attempted.',size=11,color=GREY)
    buf=io.BytesIO()
    fig.savefig(buf,format='png',dpi=155)
    plt.close(fig)
    return buf.getvalue()


if __name__=='__main__':publish(FILE,draw())
