"""Descriptive motion comparison. Post hoc, with no optimizer, selection or motor output."""
from io import BytesIO
import numpy as np
from . import negative_support as study,command_reference as command
from .contracts import HERE,check,load,publish,digest

REPORT=study.observer.REPORT
RESULT=REPORT/'motion-distributions.json'
PLOT=REPORT/'motion-distributions.png'


def summarize(episodes):
    event=[r for r in episodes if r[-1] is not None]
    negative=[r for r in episodes if r[-1] is None]
    check(all(r[3]==len(r[2])-1>=15 for r in event),'Wrong time anchor')
    speed=np.sinh(np.stack([r[2][-16:,3] for r in event]).astype(np.float64))*.1
    minima=[dict(slot=r[0],parent=r[1],height=float(np.sinh(r[2][:,1].astype(np.float64)).min()))
            for r in negative]
    return dict(samples=len(episodes),openings=len(event),parents=len(set(r[1] for r in episodes)),
                negative_parents=len(set(r[1] for r in negative)),height_minima=minima,
                event_speed=np.quantile(speed[:,-1],[0.,.25,.5,.75,1.]).tolist(),
                displacement=np.quantile(speed,[.25,.5,.75],axis=0).tolist())


def stats():
    model=load(command.RESULT)['reference']
    rows=load(study.RESULT)
    description={}
    for group,items in [('learner',command.assisted(model)[0]),('demo',study.cohort(model)[0])]:
        ref={r['key']:r for r in rows[group]}
        for k,g,x,t in items:
            check(ref[k]['group']==g and ref[k]['onset']==t and ref[k]['inputs']==digest(x.tobytes()),
                  'Unverified covariates')
        description[group]=summarize(items)
    return description


def render():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    points=stats()
    ink='#162f46'
    muted='#46667d'
    plt.rcParams.update({'font.size':11,'text.color':ink,'axes.labelcolor':muted,
                         'xtick.color':muted,'ytick.color':muted})
    fig=plt.figure(figsize=(13.3,5.45))
    a=fig.add_axes([.092,.236,.39,.477])
    b=fig.add_axes([.658,.236,.30,.477])
    fig.text(.026,.92,'How the two arms approached release',fontsize=20,fontweight='bold')
    fig.text(.026,.848,'Training records only    /    Grouped by whether the independent instructor requested opening',color=muted)
    fig.text(.026,.766,'A    Motion before an opening request',fontsize=13,fontweight='bold')
    fig.text(.547,.766,'B    Closest approach without a request',fontsize=13,fontweight='bold')
    for axis in a,b:
        axis.spines[:].set_visible(False)
        axis.grid(color='#e3ebee',lw=.8)
        axis.tick_params(length=0,pad=6)
        axis.set_axisbelow(True)
    for i,(group,name,col) in enumerate([('demo','Demonstrator','#c35a31'),('learner','Learned arm','#007c78')]):
        d=points[group]
        lower,median,upper=np.array(d['displacement'])
        x=np.arange(-15,1)
        a.plot(x,median,color=col,lw=2.5,label=f"{name} ({d['openings']})")
        a.fill_between(x,lower,upper,color=col,alpha=.16)
        a.scatter(0,median[-1],s=35,color=col)
        vals=sorted(r['height'] for r in d['height_minima'])
        y=np.arange(len(vals))%7
        y=(y-y.mean())*.066+i
        b.scatter(vals,y,c=col,s=40,alpha=.85,edgecolor='white',lw=.6)
    a.set_xlim(-15.3,.5)
    a.set_xticks([-15,-12,-9,-6,-3,0])
    a.set_ylim(0,.55)
    a.set_xlabel('Ticks before the first request (30 Hz)',labelpad=10)
    a.set_ylabel('Tip travel (mm per tick)',labelpad=8)
    a.legend(loc='upper right',frameon=False,fontsize=10)
    b.set_yticks([0,1],['Demonstrator\n16 traces','Learned arm\n3 traces'])
    b.set_ylim(-.54,1.53)
    b.set_xlim(.9,1.8)
    b.set_xlabel('Minimum absolute height error (mm)',labelpad=10)
    fig.text(.026,.055,'Bands show the middle half of the traces at each tick.',color=muted,fontsize=10)
    fig.text(.547,.055,'All three learned-arm cases came from one reset group.',color=muted,fontsize=10)
    raw=BytesIO()
    fig.savefig(raw,format='png',dpi=128)
    plt.close(fig)
    publish(PLOT,raw.getvalue())
    publish(RESULT,dict(summary=points,plot=digest(PLOT),source=digest(study.RESULT),
            script=digest(HERE/'observer_contrast.py'),post_hoc=True,selection=False,training=False))


if __name__=='__main__':render()
