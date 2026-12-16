"""Trace the registered visual comparison and later horizon decay."""
from io import BytesIO
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from .readout import P,summary,publish,load,RENDER,rates


def plot():
    table=summary()
    trials=rates(load(RENDER))[0]
    ink,dim,teal,blue,orange,grey='#142d44','#506578','#047a70','#2a5893','#ad4919','#738999'
    fig=plt.figure(figsize=(14.1,8.25),facecolor='white')
    fig.text(.045,.922,'Predicting visual features helps GRASP most',color=ink,size=23,weight='bold')
    fig.text(.045,.865,'Second-command agreement when a new image is due    /    28 fresh pickups    /    Four reset groups    /    Three seeds',
             color=dim,size=12.9)
    for i,(skill,amount) in enumerate([('grasp',2202),('carry',989)]):
        left=.046+.479*i
        fig.text(left,.794,f'{skill.upper()}    ·    {amount:,} refresh windows',weight='bold',color=ink,size=15)
        ax=fig.add_axes([left,.409,.441,.365])
        ax.set_xlim(-26,43)
        ax.set_ylim(-.65,6.6)
        ax.axis('off')
        for n,(mode,title) in enumerate([('prior','Previous predictor'),('hold','Reuse last features'),
              ('plain','Plain prediction'),('blind','Action hidden¹'),('supply','Supply penalty'),
              ('sliced','Sliced penalty'),('both','Both penalties')]):
            y=6-n
            color={'prior':grey,'hold':orange,'plain':teal,'supply':blue}.get(mode,'#859aae')
            val=table['all',skill,mode]['refreshed']*100
            ax.text(-25.9,y,title,va='center',fontsize=11.3,weight='bold' if mode in ('hold','plain','supply') else 'normal',color=ink)
            ax.barh(y,35.2,height=.52,color='#eaf0f4')
            ax.barh(y,val,height=.52,color=color)
            raw=[r['refreshed']*100 for r in trials if r['mode']==mode and r['skill']==skill and
                 r['scope']=='all' and r['seed']!='mean']
            ax.scatter(raw,[y]*len(raw),edgecolors='white',facecolor=ink,s=29,linewidth=.85,zorder=4)
            ax.text(42.9,y,f'{val:.2f}%',ha='right',va='center',fontsize=11,weight='bold',color=ink)
    fig.text(.047,.374,'Bars show equally weighted group and seed means. Dots show individual seeds.',color=dim,size=11)
    fig.add_artist(plt.Line2D([.045,.965],[.341,.341],transform=fig.transFigure,color='#dde4ea',lw=1.2))
    fig.text(.047,.284,'How long do the commands agree?',color=ink,weight='bold',size=14)
    fig.text(.047,.236,'All windows, including cached frames',color=dim,size=11)
    for col,(coord,label) in enumerate(zip([.513,.648,.78,.914],['2 commands','3 commands','6 commands','9 commands'])):
        fig.text(coord,.283,label,size=11.4,color=dim,ha='center')
        for i,(skill,key,color) in enumerate([('grasp','plain',teal),('carry','supply',blue)]):
            y=.216-i*.057
            if not col:fig.text(.047,y-.053,'GRASP    /    Plain prediction' if i==0 else 'CARRY    /    Supply penalty',
                                fontsize=11.3,color=color,weight='bold')
            score=table['all',skill,key][f'tick_{[2,3,6,9][col]}']*100
            fig.text(coord,y-.053,f'{score:.2f}%',color=color,weight='bold',fontsize=12,ha='center')
    fig.text(.047,.042,'¹ Only the visual predictor loses the current target and its predicted motion. The joint model still receives the command.',
             fontsize=10.8,color=dim)
    buf=BytesIO()
    fig.savefig(buf,dpi=145,format='png')
    plt.close(fig)
    return buf.getvalue()


if __name__=='__main__':publish(P/'refresh.png',plot())
