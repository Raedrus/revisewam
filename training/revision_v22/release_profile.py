"""Post-lock resource and actuator call accounting. No planner or real-time inference claim."""
from collections import defaultdict
import numpy as np
from training.revision_v2.actors import SkillActor
from training.revision_v2.features import dino,DINO_SHA
from training.revision_v21.executor import LOG
from .release_actor import ReleaseActor
from .contracts import ROOT,OUT,HERE,digest,load,check,publish

R=ROOT/'reports/revision-v22-release-20261215'


def profile():
    src=R/'place-qualification-sensor.json'
    records=load(src)['records']
    check(len(records)==168,'Incomplete sensor decision')
    values=defaultdict(list)
    for slot,v in records.items():
        f=OUT/'place-qualification'/slot
        check(v['seal']==digest(f/'seal.json') and load(f/'seal.json')['motor.bin']==digest(f/'motor.bin'),
              'Altered log')
        m=np.fromfile(f/'motor.bin',LOG)
        check(v['calls']==len(m),'Different denominator')
        for stage,name in enumerate(('GRASP','CARRY','PLACE')):
            values[v['policy']+'_'+name].extend((m['ns'][m['stage']==stage]/1.e6).tolist())
    timing={}
    for k,ms in sorted(values.items()):
        timing[k]=dict(n=len(ms),ms_p50_p95_p99=np.percentile(ms,[50,95,99]).tolist(),
                       above_30Hz=sum(v>1000/30 for v in ms),max=max(ms))
    def counts(module):
        return sum(x.numel() for x in module.parameters())
    p=ReleaseActor()
    total=dict(grasp=counts(SkillActor(0)),carry=counts(SkillActor(1)),place_per_member=counts(p),
               place_refit_per_member=sum(x.numel() for x in p.parameters() if x.requires_grad),
               dino_one_copy=counts(dino()))
    total['motor_parameters']=total['grasp']+total['carry']+3*total['place_per_member']
    model=load(R/'signed-pose-probe.json')['context']['model']
    total['reference_coefficients']=sum(np.asarray(model[k]).size for k in ('weight','bias'))
    total['reference_normalization']=sum(len(model[k]) for k in ('mean','scale'))
    result=dict(qualification=digest(src),code=digest(HERE/'release_profile.py'),actor_shapes=total,
                dino=DINO_SHA,actor_call_latency=timing,
                scope='Motor tensors only. Three stored PLACE members. One vision checkpoint with separate process copies. Excludes optics, calibration outside the frame regression, reviewer, task model and planner. Timings cover decoder RPC only. Simulation paced.')
    publish(R/'motor-profile.json',result)
    print(total,timing)


if __name__=='__main__':profile()
