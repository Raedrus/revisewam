"""Post-hoc diagnostic. Recordings substitute for predictions only in replay copies."""
from io import BytesIO
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from .second_step import RESULT,REPORT,load,check,publish,digest,d

PLOT=REPORT/'replay-breakdown.png'


def render():
    src=load(RESULT)
    check(src['post_hoc'] and not src['live'] and src['primary']==digest(d.RESULT),'Not a diagnosis')
    navy,muted,sea,blue,orange='#112d46','#51677b','#087565','#26598c','#af4d12'
    fig=plt.figure(figsize=(13.9,6.45),facecolor='white')
    fig.text(.047,.891,'Where the second motor command diverges',weight='bold',fontsize=24,color=navy)
    fig.text(.047,.821,'Frozen actors   /   Command-conditioned dynamics   /   28 archived pickups across two held training groups',
             fontsize=13,color=muted)
    ax=fig.add_axes([.038,.198,.93,.551])
    ax.axis('off')
    ax.set_xlim(0,100)
    ax.set_ylim(0,5)
    for x,text in [(1,'Inputs to the next policy step'),(35,'GRASP   ·   6,656 windows'),(69,'CARRY   ·   3,094 windows')]:
        ax.text(x,4.6,text,size=13,weight='bold',color=navy,va='center')
    names=['Model predictions','Recorded image features only','Recorded joints only','Both measurements recorded']
    modes=['predicted','recorded_image_features','recorded_joints','both_recorded']
    for i,(name,mode) in enumerate(zip(names,modes)):
        y=3.65-i*1.022
        ink=[orange,blue,blue,sea][i]
        ax.text(1,y,name,size=12,weight='bold' if i==0 else 'normal',color=ink if not i else navy,va='center')
        for j,start in enumerate([35,69]):
            row=src['rows'][str(j)+'-command'][mode]
            fraction=row['full']/row['n']
            def bar(width,c):
                ax.add_patch(FancyBboxPatch((start,y-.16),width,.32,boxstyle='round,pad=0,rounding_size=.05',
                                            fc=c,ec='none'))
            bar(17.6,'#e8eef2')
            if fraction>.005:bar(17.6*fraction,ink)
            else:ax.scatter([start],[y],s=19,color=ink)
            txt=(f"{100*fraction:.3f}%" if 0<fraction<.005 else f"{100*fraction:.1f}%")
            ax.text(start+19,y,txt+'  ('+format(row['full'],',')+')',color=ink,weight='bold',size=12.5,va='center')
    fig.text(.047,.139,'Each bar shows the fraction of second commands matched, with the count in parentheses.',fontsize=12,color=navy)
    fig.text(.047,.079,'Only the first row measures forecasting. The other rows use recorded next-step sensor readings to diagnose errors after evaluation.',
             fontsize=11.5,color=muted)
    buf=BytesIO()
    fig.savefig(buf,format='png',dpi=140)
    plt.close(fig)
    return buf.getvalue()


if __name__=='__main__':publish(PLOT,render())
