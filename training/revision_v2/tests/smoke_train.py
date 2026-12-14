"""Synthetic GPU integration and runtime sampling. Does not open a training cohort."""
import time
import torch
from training.revision_v2.tests.test_pipeline import synthetic
from training.revision_v2.effects import ARCHIVE
from training.revision_v2.contracts import load
from training.revision_v2.targets import weights_digest
from training.revision_v2.fit import train_base,train_placement
from training.revision_v2.forecast import train_forecast,Session
from training.revision_v2.controls import train_direct,train_direct_q,SimpleBank
from training.revision_v2.actors import SkillActor
from training.world_model.models_v2 import ActionDynamics
from training.revision_v2.rollout import train_step,transitions
from training.revision_v2.tests.test_action_learning import segment


def main():
    torch.manual_seed(734)
    torch.set_num_threads(1)
    def cuda(data):
        return {k:v.cuda() for k,v in data.items()}
    cfg=load(ARCHIVE)
    c=cfg["train"]
    c.update(step_updates=20,rollout_updates=10,base_updates=20,outcome_updates=20,forecast_updates=10,context_updates=10)
    a,b=map(cuda,synthetic(36,105))
    valid,held=map(cuda,synthetic(12,106))
    actors=[SkillActor(j).cuda() for j in range(3)]
    steps=[ActionDynamics(j).cuda() for j in range(3)]
    tr=transitions([segment(30,i) for i in range(32)],0)
    va=transitions([segment(30,902)],0)
    steps[0],t=train_step(0,actors[0],tr,va,c,17)
    start=time.monotonic()
    base,r=train_base(actors,steps,a,valid,c,17)
    (reader,fixture,score),q=train_placement(actors[2],steps[2],b,held,c,17)
    p=[Session(str(i),str(i//3),"A_fit",i//3,i*10,i*10+1) for i in range(36)]
    v=[Session("q"+str(i),"q"+str(i//3),"A_valid",i//3,i*10+500,i*10+502) for i in range(12)]
    g,m,z=train_forecast(base,reader,a,p,valid,v,cfg,17)
    direct,mem,extra=train_direct(reader,a,p,cfg,17)
    simple,_=SimpleBank.make(reader,a,p)
    dq,direct_stats=train_direct_q(reader,fixture,b,held,c,17)
    print("synthetic throughput only",{"step":t["seconds"],"base":r["seconds"],"placement":q["seconds"],
           "forecast":z["prior_fit"]["seconds"],"total":time.monotonic()-start,
           "MiB":torch.cuda.max_memory_allocated()/2**20},flush=True)


if __name__=="__main__":
    main()
