"""Post-lock descriptive plot of every delayed trajectory with a recorded opportunity."""
from io import BytesIO
import sys
import numpy as np
from training.revision_v2.sensors import tip_pose
from training.revision_v2.replay import unpack
from . import coord_practice as p
from .contracts import HERE,check,load,digest,verify,publish

DATA=p.REPORT/'return-paths.json'
FIG=p.REPORT/'return-paths.png'


def details():
    book=p.ledger.authorize(p.CYCLE,p.space.previous())
    evidence=load(p.RESULT)
    check(book.head==evidence['head'] and evidence['summary']==p.summary(evidence['records']),
          'Panel or decision changed')
    examples=[]
    for row in evidence['records']:
        if row['condition']!='delayed' or not row['place']:continue
        f=p.STORE/row['slot']
        check(row['seal']==book.sources[f.name].payload==digest(f/'seal.json'),'Recording changed')
        verify(f,{'motion.npz':load(f/'seal.json')['motion.npz']})
        m=unpack(f/'motion.npz')
        ids=np.flatnonzero(m['stage']==2)
        q=m['q'][ids[0]:ids[-1]+2]
        start=row['opportunity']
        issued=row['request']
        gap=q[:,7:].sum(1,dtype=np.float64)*1000.
        z=np.asarray([tip_pose(v)[0][2] for v in q])*1000.
        high=None if start is None else int(start+np.argmax(z[start:issued]))
        key=dict(slot=f.name,rack=row['rack'],goal=row['goal'],group=row['group'],status=row['status'],
            opportunity=start,issued=issued,opened=row['opened'],rise=row['upward'],peak=high,
            jaw_before_request=None if issued is None else float(max(gap[:issued+1])),
            z_at_opportunity=None if start is None else float(z[start]),
            z_at_request=None if issued is None else float(z[issued]),
            z_peak=None if high is None else float(z[high]),z_final=float(z[-1]),
            closed_finish=row['closed_finish'],ticks=len(ids),trace=digest(z.tobytes()))
        examples.append((key,z))
    return examples


def facts(traces):
    several=[r for r,z in traces if r['issued'] is not None]
    missing=[r for r,z in traces if r['opportunity'] is None]
    measured=[r for r,z in traces if r['opportunity'] is not None]
    check(len(traces)==30 and len(several)==15 and len(missing)==1 and len(measured)==29,'Wrong selection')
    def bounds(v):return [float(min(v)),float(np.median(v)),float(max(v))]
    return dict(role='post_hoc_training_only',practice=digest(p.RESULT),script=digest(HERE/'coord_paths.py'),
           entered=len(traces),without_opportunity=len(missing),aligned=len(measured),
           called_again=len(several),peaks=bounds([r['z_peak'] for r in several]),
           first_rise=bounds([r['rise']-r['opportunity'] for r in measured]),
           delay=bounds([r['issued']-r['opportunity'] for r in several]),
           descent=bounds([r['z_peak']-r['z_at_request'] for r in several]),
           returned=sum(r['opportunity']<r['peak']<r['issued'] and r['z_peak']-r['z_at_request']>=20
                        and r['jaw_before_request']<45 for r in several),
           records=[r for r,z in traces],external=False,performance=False,training=False)


def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    traces=details()
    data=facts(traces)
    ink='#162f45'
    muted='#465f72'
    teal='#057573'
    rust='#b44a21'
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':ink,
            'axes.labelcolor':muted,'ytick.color':muted,'xtick.color':muted,'axes.spines.top':False,
            'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#cdd8dd'})
    fig,axes=plt.subplots(1,2,figsize=(13,6.3),sharey=True)
    fig.subplots_adjust(left=.084,bottom=.235,right=.961,top=.71,wspace=.095)
    fig.text(.053,.914,'The arm rose with the gripper still closed',size=22,weight='bold')
    fig.text(.053,.85,'All 29 delayed runs with a release opportunity, aligned at the first eligible sensor reading',color=muted,size=13)
    for ax,again,col,title in zip(axes,[False,True],[rust,teal],['14 finished with closed fingers','15 descended again and timed out']):
        ax.set_title(title,loc='left',pad=14,size=14,color=col,weight='bold')
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#e0e8ec')
        ax.tick_params(length=0,pad=7)
        ax.axvspan(0,1.2,color='#eef2f4')
        ax.set(xlim=(-.15,9.25),ylim=(48,109),xticks=[0,2,4,6,8],
               yticks=[50,60,70,80,90,100],xlabel='Seconds since first opportunity')
        for r,z in traces:
            if r['opportunity'] is None or (r['issued'] is not None)!=again:continue
            start=r['opportunity']
            t=(np.arange(len(z))-start)/30.
            ax.plot(t[start:],z[start:],color=col,alpha=.52,lw=1.5)
            ax.scatter(t[-1],z[-1],color=col,s=19,zorder=3)
            if again:ax.scatter(t[r['issued']],z[r['issued']],color=ink,vmin=None,s=31,marker='D',zorder=4)
        if again:
            ax.annotate('Opening requested',xy=(7.15,55),xytext=(3.9,62.6),color=ink,size=10.5,
                 arrowprops=dict(arrowstyle='->',color=ink,lw=1))
        else:
            ax.text(4.2,79,'No opening command\nwas applied.',size=12,color=rust,linespacing=1.5)
    axes[0].set_ylabel('Measured tip height (mm)',labelpad=8)
    fig.text(.054,.087,'The shaded 1.2 seconds show when the training harness withheld the finger command. Each line is one measured trajectory.',size=11,color=muted)
    fig.text(.054,.043,'Two starts ended before PLACE. One more had no release opportunity. The learned policy controlled arm motion and termination.',size=11,color=muted)
    buff=BytesIO()
    fig.savefig(buff,dpi=146,facecolor='white')
    plt.close(fig)
    publish(FIG,buff.getvalue())
    publish(DATA,dict(data,image=digest(FIG)))


def main():
    if sys.argv[1]=='plot':plot()
    elif sys.argv[1]=='verify':
        check(dict(facts(details()),image=digest(FIG))==load(DATA),'Movement evidence changed')
    else:raise ValueError('Unknown action')


if __name__=='__main__':main()
