"""Plot observed jaw disagreement and the prespecified practice screens. No raw images."""
from io import BytesIO
import numpy as np
from . import opening_analysis as analysis, jaw_projection as projection
from .contracts import HERE,check,load,digest,publish

ROOT=analysis.run.REPORT
FIGURE=ROOT/'opening-evidence.png'
RECEIPT=ROOT/'opening-evidence.json'


def selection():
    value=load(analysis.RESULT)
    check(value['summary']==analysis.summary(value['records']),'Wrong evidence')
    rows=load(analysis.run.SCHEDULE)['rows']
    check([r['slot'] for r in value['records']]==[r['slot'] for r in rows],'Reordered starts')
    row=next(r for r in value['records'] if r['metrics'] and r['metrics']['consequential'])
    m=row['metrics']
    p=next(v for v in m['observations'] if v['k']==m['consequential'][0])
    check(np.isclose(np.mean(p['members']),p['mean'],atol=.0001),'Different target')
    stats=load(projection.RESULT)
    names=['Parent','Independent','Coordinated','Projection']
    groups=[stats['parent'],stats['old']['independent'],stats['old']['coordinated'],stats['held']]
    check(all(a['n']==46 for a in groups),'Changed support')
    return dict(slot=row['slot'],sample=p,counts={k:v['partial'] for k,v in zip(names,groups,strict=True)},
                assignment='First consequential partial target in assignment order',
                sources={path.name:digest(path) for path in (analysis.RESULT,analysis.run.SCHEDULE,projection.RESULT)},
                script=digest(HERE/'stability_figure.py'),performance=False)


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data=selection()
    v=data['sample']
    ink='#192f45'
    cool='#0c7e78'
    warn='#bb4c2c'
    grey='#52677b'
    plt.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':grey,
                         'xtick.color':grey,'ytick.color':ink,'font.size':11})
    fig=plt.figure(figsize=(12.6,5.1),facecolor='white')
    fig.text(.03,.918,'One policy member opened early',fontsize=19,fontweight='bold')
    fig.text(.03,.85,'Unassisted training practice  /  PLACE jaw targets and measured response',color=grey)
    left=fig.add_axes([.136,.243,.325,.43])
    right=fig.add_axes([.66,.243,.292,.43])
    for a,title,x0 in [(left,'A    One observed tick',.03),(right,'B    Episodes with a partial request',.54)]:
        fig.text(x0,.748,title,fontsize=13,fontweight='bold')
        a.spines[:].set_visible(False)
        a.tick_params(axis='both',length=0,pad=7)
        a.set_axisbelow(True)
        a.grid(axis='x',color='#e4e9ef')
        a.set_ylim(-.6,3.65)
        a.invert_yaxis()
    labels=['Member 1','Member 2','Member 3','Applied mean']
    left.set_yticks(range(4),labels)
    vals=[*v['members'],v['mean']]
    left.set_xlim(0,90)
    left.set_xticks([0,20,40,60,80])
    left.axvline(45.,color=grey,ls='--',lw=1.)
    left.text(46.5,2.93,'45 mm request',va='center',color=grey,fontsize=9)
    left.set_xlabel('Total commanded gap (mm)',labelpad=7)
    for i,n in enumerate(vals):
        c=[ink,warn,ink,cool][i]
        left.barh(i,n,.48,color=c)
        left.text(n+1.4,i,f'{n:.1f}',va='center',color=c,fontweight='bold')
    right.set_xlim(0,30)
    right.set_yticks(range(4),list(data['counts']))
    right.set_xticks([0,5,10,15,20,25,30])
    right.set_xlabel('Out of 46 recorded placements',labelpad=7)
    for i,n in enumerate(data['counts'].values()):
        c=cool if i==0 else '#647c91'
        right.barh(i,n,.48,color=c)
        right.text(n+.6,i,str(n),va='center',color=c,fontweight='bold')
    fig.text(.03,.049,f"Measured gap went from {v['gap']:.2f} to {v['next_gap']:.2f} mm in one tick.",color=cool)
    fig.text(.54,.049,'The three refits were tested offline on held-out parents.',color=grey)
    buf=BytesIO()
    fig.savefig(buf,format='png',dpi=145)
    plt.close(fig)
    publish(FIGURE,buf.getvalue())
    publish(RECEIPT,dict(data,sha=digest(FIGURE)))


if __name__=='__main__':main()
