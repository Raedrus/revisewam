"""Trace-level diagnostic, descriptive controls and a plot of the full signed development cohort."""
from collections import Counter
from io import BytesIO
import sys
import numpy as np
from . import arrival_authority as a
from .contracts import HERE,ROOT,verify,hashes,load,publish,check,digest

R=a.observed.REPORT
FIGURE=R/'carry-range.png'
SUMMARY=R/'summary.json'


def compare(data):
    rows=[x for x in data['rows'] if x['reason']=='measured']
    check(len(rows)==len({r['slot'] for r in rows})==120,'Wrong CARRY population')
    methods={'intent':lambda r:r['goal']==[32,13],
             'uncorrected':lambda r:abs(r['uncorrected'])>data['budget'],
             'issued':lambda r:abs(r['expected'])>data['budget'],
             'optimistic':lambda r:r['insufficient']}
    out={}
    for k,f in methods.items():
        marks=[r for r in rows if f(r)]
        out[k]=dict(flagged=len(marks),flagged_admitted=sum(x['admitted'] for x in marks),
            missed=sum(not x['admitted'] and not f(x) for x in rows),
            flagged_rejected=sum(not x['admitted'] for x in marks),
            flagged_groups=len({r['group'] for r in marks}))
    return dict(executed=len(rows),admitted=sum(x['admitted'] for x in rows),
            measured=sum('x_mm' in x for x in rows),outside=dict(Counter(x['reason'] for x in data['rows']
            if x['reason']!='measured')),methods=out,
            changed_versus_issued=sum(methods['issued'](r)!=methods['optimistic'](r) for r in rows),
            additional_parents=len({r['group'] for r in rows if r['insufficient'] and not methods['intent'](r)}))


def plot(data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    ink='#152e44'
    dark='#455e72'
    green='#127965'
    red='#bf4135'
    paper='#fffefa'
    fig=plt.figure(figsize=(15,8.6),facecolor=paper)
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.labelcolor':dark,'xtick.color':dark,'ytick.color':dark})
    fig.text(.055,.93,'What the wrist could predict before CARRY',fontsize=23,color=ink,weight='bold')
    fig.text(.056,.879,'Three reset parents, two racks, seven assigned grasps and three PLACE versions. Each mark is an executed carry.',fontsize=12,color=dark)
    left=fig.add_axes([.087,.23,.395,.53])
    right=fig.add_axes([.575,.23,.38,.53])
    for ax in (left,right):
        ax.set_facecolor(paper)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#dee5e3',lw=.85)
        for name,spine in ax.spines.items():
            if name in ('right','top'):spine.set_visible(False)
            else:spine.set_color('#bac7ca')
        ax.tick_params(labelsize=10,length=0,pad=7)
    rows=[x for x in data['rows'] if x['reason']=='measured']
    left.set_title('A   Smallest predicted error within correction range',loc='left',
                   pad=19,color=ink,weight='bold',fontsize=13)
    left.axhspan(data['budget'],19,color='#fae9e4',alpha=.7)
    left.axhline(data['budget'],ls='--',color=red,linewidth=1.25)
    left.text(-.32,data['budget']+.38,'8.49 mm optimistic admission limit',color=red,fontsize=10)
    labels=[]
    for i,p in enumerate(a.t.PANEL):
        cell=sorted([r for r in rows if r['goal']==[p.x,p.z]],key=lambda r:r['slot'])
        labels.append(f'{p.x:+d}, {p.z}' if p.x else f'0, {p.z}')
        for u,r in zip(np.linspace(i-.27,i+.27,len(cell)),cell,strict=True):
            left.scatter(u,r['optimistic'],s=32,c=green if r['admitted'] else red,
                         edgecolors=paper,linewidths=.65,zorder=4)
    left.set_xlim(-.54,len(labels)-.45)
    left.set_ylim(-.7,18.3)
    left.set_xticks(range(len(labels)),labels,rotation=22,ha='right')
    left.set_xlabel('Assigned offset, height (mm)',labelpad=7)
    left.set_ylabel('Absolute X error (mm)',labelpad=7)
    right.set_title('B   Predicted and observed horizontal errors',loc='left',
                    pad=19,color=ink,weight='bold',fontsize=13)
    right.plot([-3,18],[-3,18],color='#78909b',linewidth=1,linestyle='--',zorder=1)
    for r in rows:
        if 'x_mm' in r:
            right.scatter(r['expected'],r['x_mm'],s=37,c=green if r['admitted'] else red,
                          edgecolors=paper,linewidths=.65,alpha=.92,zorder=4)
    right.text(-1.65,16.1,'115 measurable arrivals',fontsize=10,color=dark)
    right.text(-1.65,14.9,'Dashed line marks exact agreement',fontsize=10,color=dark)
    right.set_xlim(-3,18)
    right.set_ylim(-3,18)
    right.set_ylabel('Arrival RGB and joint estimate (mm)',labelpad=7)
    right.set_xlabel('Lift forecast with requested correction (mm)',labelpad=12)
    fig.legend(handles=[Line2D([],[],marker='o',ls='none',color=green,label='Admitted to PLACE'),
                        Line2D([],[],marker='o',ls='none',color=red,label='Refused or unresolved')],loc='lower left',
               bbox_to_anchor=(.045,.053),ncol=2,frameon=False,fontsize=11)
    fig.text(.53,.081,'120 carries executed. Six starts ended before CARRY.',color=ink,fontsize=11)
    fig.text(.056,.031,'ReviseWAM 2.2    /    Post-hoc sensor analysis    /    The local linear model estimates correction range. Physical reachability remains unverified.',
             color=dark,fontsize=10)
    buf=BytesIO()
    fig.savefig(buf,format='png',dpi=130)
    plt.close(fig)
    return buf.getvalue()


def audit(write):
    data=load(a.RESULT)
    verify(ROOT,data['sources'])
    summary=compare(data)
    check(summary['measured']==115,'Figure captions require measured count')
    if write:publish(FIGURE,plot(data))
    proof=dict(sources=hashes([a.RESULT,HERE/'arrival_report.py',FIGURE]),summary=summary,
               training=False,live=False,post_hoc=True,external=False,promotion=False)
    if write:publish(SUMMARY,proof)
    check(proof==load(SUMMARY),'Different claims')


if __name__=='__main__':
    check(sys.argv[1:] in (['write'],['verify']),'Invalid stage')
    audit(sys.argv[1]=='write')
