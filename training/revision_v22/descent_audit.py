"""Post hoc sensor-only diagnosis. No thresholds or trajectories leave this reporting module."""
from collections import Counter
import torch
import numpy as np
from training.world_model.models_v2 import PandaFK
from training.revision_v2.sensors import tip_pose
from .contracts import ROOT,OUT,REPORT,check,digest,load,publish_once

PANEL=REPORT/'supported-motor-assignments.json'
DECISION=REPORT/'supported-motor-sensor.json'
DEMO=REPORT/'teacher-support-result.json'
RESULT=REPORT/'descent-evidence.json'


@torch.no_grad()
def read(folder,seal,fk):
    check(digest(folder/'seal.json')==seal and
          load(folder/'seal.json')['motion.npz']==digest(folder/'motion.npz'),'Unverified descent')
    with np.load(folder/'motion.npz',allow_pickle=False) as data:
        at=np.where(data['stage']==2)[0]
        if not len(at):return None
        before=data['q'][at]
        target=data['targets'][at]
        after=data['q'][at+1]
    def xyz(x):return (fk(torch.from_numpy(x).double())[0]*1000).cpu().numpy()
    z=xyz(before)[:,2]
    requested=xyz(target)[:,2]
    reached=xyz(after)[:,2]
    opened=np.where(target[:,7:].sum(1,dtype=np.float64)>=.045)[0]
    stop=int(opened[0])+1 if len(opened) else len(z)
    i=int(reached[:stop].argmin())
    check(abs(float(tip_pose(after[i])[0][2])*1000-reached[i])<.001,'Kinematic disagreement')
    # A 1 mm descriptive band around the minimum, never an input or gate.
    near=(z[:stop]<=reached[i]+1.)
    return dict(low=float(reached[i]),target=float(requested[:stop].min()),ticks=int(near.sum()),
           lower_requests=int(((requested[:stop]<z[:stop]-1.)&near).sum()),opening=bool(len(opened)),
           near_tick=int(at[i]+1))


def run():
    torch.set_num_threads(1)
    fk=PandaFK().eval().requires_grad_(False)
    table=[]
    for row,m in zip(load(PANEL)['rows'],load(DECISION)['records'],strict=True):
        check(row['slot']==m['slot'],'Unpaired evidence')
        table.append(dict(slot=m['slot'],arm=row['arm'],layout=row['layout'],goal=row['goal'],
                    evidence=read(OUT/'supported-motor'/'slots'/row['slot'],m['seal'],fk)))
    for row in load(DEMO)['rows']:
        table.append(dict(slot=row['slot'],arm='demonstrator',layout=row['layout'],goal=row['goal'],
                    evidence=read(OUT/'teacher-support'/'slots'/row['slot'],row['seal'],fk)))
    stats={}
    for arm in ('anchor','both','demonstrator'):
        for group in ('outer','12_low','12_high','other'):
            def group_of(goal):
                if goal[0] in (22,32):return 'outer'
                if goal[0]==12:return '12_low' if goal[1]==13 else '12_high'
                return 'other'
            trial=[r for r in table if r['arm']==arm and group_of(r['goal'])==group]
            vals=[r['evidence'] for r in trial if r['evidence']]
            if not vals:continue
            def quantiles(key):return np.quantile([v[key] for v in vals],[0,.5,1]).tolist()
            stats[arm+' '+group]=dict(n=len(trial),measurable=len(vals),opening=sum(v['opening'] for v in vals),
                     minimum_tip_mm=quantiles('low'),minimum_target_fk_mm=quantiles('target'),
                     near_min_ticks=quantiles('ticks'),lower_requests=quantiles('lower_requests'))
    publish_once(RESULT,dict(assessment=digest(DECISION),fit=digest(DEMO),training=False,
               use='Post hoc reporting only. Joint target FK is a command diagnostic, not a physical contact measurement.',
               summaries=stats,rows=table))
    for k,v in stats.items():
        print(k,v['measurable'],v['opening'],*[np.round(v[t],2).tolist() for t in
              ('minimum_tip_mm','minimum_target_fk_mm','near_min_ticks','lower_requests')])


if __name__=='__main__':run()
