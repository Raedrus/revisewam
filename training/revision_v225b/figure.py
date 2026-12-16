"""Release predictions and actual physical outcomes of the fresh matched comparison."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from .common import *
from .media import cases

CHART=REPORT/'grasp-decisions.png'
INK='#142D43'
TEAL='#007D72'
BLUE='#386B9B'
DIM='#567081'
ORANGE='#B94B14'


def make():
    records=cases()
    check(not CHART.exists(),'Chart already exported')
    cells={(x['arm'],x['layout'],x['draw']):(x,y) for x,y in records}
    plt.rcParams.update({'text.color':INK,'font.size':10,'font.family':'DejaVu Sans','axes.labelcolor':DIM})
    fig=plt.figure(figsize=(14,8.25),facecolor='white')
    fig.text(.047,.93,'What the model predicted and what the robot actually did',fontsize=21,weight='bold')
    fig.text(.048,.879,'Four fresh setups on each familiar fixture. Each method had one attempt per setup and the same seven grasp options.',
         color=DIM,fontsize=12)
    for index,(side,tone) in enumerate((('IO',TEAL),('OI',BLUE))):
        start=.05+.48*index
        fig.text(start,.795,'Fixture '+side,weight='bold',fontsize=14,color=tone)
        ax=fig.add_axes([start,.542,.410,.217])
        ax.set(xlim=(-.6,6.6),ylim=(0,1.03),yticks=(0,.5,1),xticks=range(7))
        ax.spines[:].set_visible(False)
        ax.set_xticklabels([f'{u.x:+} / {u.z}' for u in PANEL])
        ax.tick_params(axis='both',length=0,pad=6,labelsize=9,colors=DIM)
        ax.grid(axis='y',color='#DCE5ED')
        ax.set_axisbelow(True)
        vals=[cells['matched',side,j][0]['predictions'] for j in range(4)]
        values=np.array([r['matched'] for r in vals if r is not None])
        if len(values):
            ax.bar(range(7),values.mean(0),.62,color=tone,alpha=.82)
            for j,v in enumerate(values):
                ax.scatter(np.arange(7)+(j-1.5)*.085,v,s=22,ec='white',lw=.8,c=INK,zorder=4)
    fig.text(.05,.466,'Bars show mean predicted release and clearance. Dots show each setup. The axis lists offset / height in millimeters.',
           color=DIM,fontsize=11)
    ax=fig.add_axes([0,0,1,.451])
    ax.set(xlim=(0,14),ylim=(0,3.75))
    ax.axis('off')
    def text(x,y,txt,size=10,b=False,c=INK,ha='left'):
        ax.text(x,y,txt,fontsize=size,weight='bold' if b else 'normal',color=c,va='center',ha=ha)
    def tile(x,y,w,h,c):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=.05',color=c,linewidth=0))
    text(.64,3.17,'Executed grasp',12,True)
    for side,x in [('IO',3.35),('OI',7.89)]:
        for k in range(4):text(x+.49+k*1.04,3.17,f'{side}    {k+1}',10,True,DIM,'center')
    text(12.84,3.17,'Seated',11,True,INK,'center')
    labels=[('matched','Paired observations'),('direct','Direct visual model'),('parent','Original WAM'),('swapped','Exchanged forecasts')]
    for i,(name,label) in enumerate(labels):
        y=2.67-.535*i
        text(.64,y,label,11,i==0)
        wins=0
        for s,x in [('IO',3.35),('OI',7.89)]:
            for j in range(4):
                a,b=cells[name,s,j]
                wins+=int(b['seated'])
                bg,fg=(('#C4EEE4','#006054') if b['seated'] else ('#FEE2CF',ORANGE) if b['scored'] else ('#E4E9F0',DIM))
                tile(x+1.04*j,y-.21,.966,.426,bg)
                caption='{:+} / {}'.format(*a['choice']) if a['choice'] else 'Refused'
                text(x+1.04*j+.483,y,caption,10,True,fg,'center')
        text(12.84,y,f'{wins} / 8',12,True,INK,'center')
    for x,bg,label in ((.65,'#C4EEE4','Seated'),(2.38,'#FEE2CF','Missed'),(4.00,'#E4E9F0','No physical verdict')):
        tile(x,.29,.20,.20,bg)
        text(x+.3,.39,label,10,False,DIM)
    text(7.05,.39,'Colors show the independent score after sensor decisions were locked.',10,False,DIM)
    fig.savefig(CHART,dpi=158)
    plt.close(fig)


if __name__=='__main__':make()
