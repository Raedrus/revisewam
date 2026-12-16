"""Read-only display of all executions. Reads the external verdict only after closure."""
import csv,io,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from .common import *
from . import live as t,audit

TABLE=REPORT/'all-executions.csv'
CHART=REPORT/'outcomes.png'
ORDER=('world','direct','retrieval','fixed','swapped','endpoint','center','cold')
LABELS=('World model','Direct RGB','Retrieval','Best fixed','Exchanged forecasts','Endpoint substitution','Center grasp','Memory reset')
INK='#153048'
GRAY='#62778A'
COLORS={'seated':('#B7EBDB','#005E53'),'released':('#FFD6AD','#85421F'),
        'miss':('#E9EFF4','#43596F'),'incomplete':('#EAE1F7','#653A8E')}


def cases():
    s=load(t.SCORE)
    r=load(audit.PROOF)
    check(s['sensor']==digest(t.RESULT) and load(t.RESULT)['proof']==digest(audit.PROOF),'Late grading only')
    results=[]
    for a,g in zip(r['records'],s['rows'],strict=True):
        check(a['slot']==g['slot'],'Slot mismatch')
        desc=a['arm']
        snapshots=','.join(t.SKILLS[v[1]] for v in a['entries'])
        x,h=a['choice'] or (None,None)
        key='incomplete' if not g['scored'] else 'seated' if g['seated'] else 'released' if a['release'] else 'miss'
        results.append(dict(slot=a['slot'],scene=a['draw']+1,fixture=a['layout'],method=desc,
               offset_mm=x,height_mm=h,chain=snapshots,memory_resets=len(a['cuts']),calls=a['calls'],
               targets=a['writes'],status=a['status'],eligible_multi_skill_exposures=a['ambiguous'],
               release=a['release'],rgb=a['rgb'],task_credit=a['sensor'],external_scored=g['scored'],
               external_seated=g['seated'],external_reason=g['reason'],display=key,seal=a['seal'],
               replayed=a.get('fully_replayed',True)))
    check(len(results)==64 and len({x['slot'] for x in results})==64,'Incomplete records')
    return results


def table(rows):
    stream=io.StringIO()
    w=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return stream.getvalue().encode()


def describe(r):
    if r['status']=='interrupted':return 'Stopped'
    if r['offset_mm'] is None:return 'No grasp'
    v=r['offset_mm']
    return (f'{v:+}' if v else '0')+' / '+str(r['height_mm'])


def figure(rows):
    cells={(r['method'],r['fixture'],r['scene']):r for r in rows}
    fig=plt.figure(figsize=(14,7.7),facecolor='white')
    ax=fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,14),ylim=(0,7.7))
    ax.axis('off')
    def text(x,y,s,size=11,bold=False,c=INK,ha='left'):
        ax.text(x,y,s,fontsize=size,fontweight='bold' if bold else 'normal',
                ha=ha,va='center',color=c,fontfamily='DejaVu Sans')
    def tile(x,y,w,h,c):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=0.063',
                    facecolor=c,linewidth=0))
    text(.5,7.15,'Which grasp did the robot execute, and did the tab seat?',21,True)
    text(.51,6.71,'Each cell shows the selected offset / height in mm. Colors use the independent physical check after closure.',12,False,GRAY)
    for side,x in [('IO',3.15),('OI',7.64)]:
        text(x,6.17,'Fixture '+side,13,True)
        for j in range(4):text(x+.491+j*1.065,5.84,'Setup '+str(j+1),10,False,GRAY,'center')
    text(.51,5.84,'Method',10,False,GRAY)
    text(12.75,5.84,'Seated',11,True,INK,'center')
    for k,(a,label) in enumerate(zip(ORDER,LABELS)):
        y=5.445-k*.521
        text(.5,y,label,12,k==0)
        success=0
        for side,base in [('IO',3.15),('OI',7.64)]:
            for j in range(4):
                x=base+j*1.065
                r=cells[a,side,j+1]
                success+=int(r['external_seated'])
                bg,fg=COLORS[r['display']]
                tile(x,y-.218,.98,.436,bg)
                text(x+.49,y,describe(r),10,True,fg,'center')
        text(12.75,y,str(success)+' / 8',13,True,INK,'center')
    for x,k,label in zip([.5,2.55,6.45,9.05],COLORS,['Seated','Clear withdrawal, missed','Other miss','Unscored or interrupted']):
        tile(x,.857,.2,.2,COLORS[k][0])
        text(x+.3,.96,label,11)
    text(.5,.46,'REVISEWAM    /    2.2.5',10,True,'#006459')
    text(2.93,.46,'One fixed-control start stopped after one command. All 64 assignments count in the totals.',10,False,GRAY)
    fig.savefig(CHART,dpi=150)
    plt.close(fig)


if __name__=='__main__':
    rows=cases()
    if TABLE.exists():check(TABLE.read_bytes()==table(rows),'Table changed')
    else:publish(TABLE,table(rows))
    if not CHART.exists():figure(rows)
