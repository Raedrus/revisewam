"""Plot assigned motor and sensor outcomes directly from the locked assessment."""
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
from .entry_audit import RESULT
from .entry_report import DATA,DIFF
from .contracts import REPORT,check,digest,load


def plot():
    lock=load(DIFF)
    check(lock['data']==digest(DATA) and lock['readout']==digest(RESULT),'Unverified plot input')
    stages=load(RESULT)['stats']
    names=[('anchor','Original CARRY'),('previous','Pre-opening correction'),
           ('constant','Constant change'),('x','Learned X only'),('both','Learned X + pitch')]
    colors=('#08766B','#C24228','#78B7BD','#C8D3E1','#263D58')
    ink='#142B43'
    plt.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':ink})
    fig,axes=plt.subplots(1,2,figsize=(15.8,8.9),facecolor='white')
    fig.subplots_adjust(left=.194,right=.973,top=.775,bottom=.206,wspace=.10)
    fig.text(.032,.942,'REVISEWAM   /   2.2       ·       M2 MOTOR AND SENSOR ASSESSMENT',fontsize=11,
             fontweight='bold',color=colors[0])
    fig.text(.032,.885,'Which arrivals can the robot use for placement?',fontsize=25,fontweight='bold')
    fig.text(.032,.84,'Each bar accounts for 56 assigned starts across two racks and four independent reset groups. '
             'The two readers see identical recordings.',fontsize=12)
    for j,(ax,mode) in enumerate(zip(axes,('free','flat2'),strict=True)):
        ax.set_title(('Unobstructed pickup','Supported pickup')[j],fontsize=15,loc='left',pad=10,fontweight='bold')
        ax.set_xlim(0,64)
        ax.set_ylim(-.65,11.6)
        ax.set_xticks([0,14,28,42,56])
        ax.tick_params(axis='x',length=0,pad=7,labelsize=10,colors='#506781')
        ax.set_yticks([])
        for sp in ax.spines.values():sp.set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='x',color='#E3E9EF',lw=.8)
        for i,(arm,title) in enumerate(names):
            y=10.65-i*2.4
            if not j:
                ax.text(-3.9,y-.45,title,va='center',ha='right',fontsize=11,
                         fontweight='bold' if arm in ('anchor','both') else 'normal')
            for a,(method,name) in enumerate((('H2','H2'),('partial','New'))):
                h=stages[mode]['normal'][arm]['both'][method]
                counts=(h['valid_admitted'],h['invalid_admitted']+h['unknown_admitted'],
                        h['valid']-h['valid_admitted'],h['reached']-h['valid']-
                        h['invalid_admitted']-h['unknown_admitted'],h['n']-h['reached'])
                check(min(counts)>=0 and sum(counts)==56,'Plot lost trials')
                k=y-a*.90
                ax.text(-.7,k,name,va='center',ha='right',fontsize=9,color='#465D73')
                left=0
                for n,color in zip(counts,colors,strict=True):
                    if n:
                        ax.barh(k,n,height=.674,color=color,left=left,linewidth=0)
                    left+=n
                ax.text(57.2,k,str(counts[0])+' / 56',va='center',fontsize=10,color=colors[0],fontweight='bold')
            if i<4:ax.axhline(y-1.65,color='#E3E9EF',lw=.7,xmax=.875)
    captions=('Admitted and valid','Admitted, invalid or unknown','Valid, declined','Other non-admission','Stopped before arrival')
    fig.legend([Patch(color=k) for k in colors],captions,ncol=5,loc='center',bbox_to_anchor=(.50,.125),
               frameon=False,fontsize=11,handlelength=1.05,columnspacing=2.)
    fig.text(.032,.069,'Numbers at right count only admitted, optically valid handoffs. '
             'Red marks a safety concern even when admission rises.',fontsize=11)
    fig.text(.032,.034,'The reference is optical. All runs end before PLACE. The 32 deliberately displaced challenges are reported separately.',
             fontsize=10.5,color='#425C73')
    fig.savefig(REPORT/'handoffs.png',dpi=135)
    plt.close(fig)


if __name__=='__main__':plot()
