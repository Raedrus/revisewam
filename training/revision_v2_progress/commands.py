"""Evaluate stage-free actor initialization on individually logged sensor boundaries."""
import numpy as np
import torch
from training.revision_v2.contracts import load,check,digest,OUT,serial,PickupV2
from training.revision_v2.cohorts import locked
from training.revision_v2.dataset import RECORD
from training.revision_v2.policy import models
from training.revision_v2.features import dino
from training.revision_v2.replay import camera,unpack
from training.revision_v2.registry import scheduled
from .controller import ShadowController
from .model import ProgressModel
from .shadow import OUTPUT,PLAN,sample


def main():
    torch.set_num_threads(1)
    design=load(PLAN)
    split=load(OUTPUT)
    check(split["plan"]==digest(PLAN) and split["implementation"]==digest(PLAN.parents[1]/
          "training/revision_v2_progress/model.py"),"Prototype changed")
    closed=load(OUTPUT.with_name("progress-transfer.json"))['k0_choice']["queries"]
    demos={r['slot']:r for r in scheduled() if r['role']=='demo_fit'}
    def bank(name):
        return [a for s in split["roles"][name] for a in sample(demos[s])[0]]
    selector=ProgressModel(bank("train_draws"),[(x,y) for x,y,_ in bank("calibration_draws")],
         k=design["neighbors"],discount=design["discount"],horizon=design["horizon"])
    model=ShadowController(selector,models(OUT/'actors/bc05'),dino())
    ref={(a['slot'],a['reference']):a["decision"]["option"] for a in closed}
    summary=[]
    for r in locked('k0_choice')['rows']:
        s=r["slot"]
        f=OUT/'slots'/s
        seal=load(f/'seal.json')
        o=load(f/'outcome.json')
        check(o['actor']==digest(OUT/'actors/bc05/bundle.json'),"Wrong actor")
        m=unpack(f/'motion.npz')
        q=np.vstack([m['initial'][:-1],m['q']])
        prev=np.vstack([m['rest'],m['targets']])
        # Externally supplied public contact request. It cannot enter selector.decide.
        public=PickupV2(*load(f/"command.json")['goal'])
        raw=np.fromfile(f/'policy.bin',dtype=RECORD)['values']
        for field in ('motion.npz','policy.bin','command.json','outcome.json'):
            check(digest(f/field)==seal[field],"Packet integrity")
        for boundary,name in zip(('start','lift','arrival','withdrawal'),('grasp','carry','place','stop')):
            if boundary not in o['boundaries']:
                continue
            t=o['boundaries'][boundary]
            def read(channel):
                path=f/(boundary+"-"+channel+".png")
                check(digest(path)==seal[path.name],"Changed frame")
                return camera(path)
            choice,v=model.propose(read("workspace"),read("wrist"),q[t:t+5],prev[t],public)
            check(choice.option==ref[s,name],"Inconsistent sensor choice")
            matched=None
            if v is not None:
                matched=bool(choice.option==name and np.array_equal(v,raw[t]))
            summary.append(dict(slot=s,boundary=boundary,selected=choice.option,exact=matched))
    out=dict(n=len(summary),compared=sum(x["exact"] is not None for x in summary),
             exact=sum(x["exact"] is True for x in summary),rows=summary)
    print(out['n'],out['compared'],out['exact'])
    OUTPUT.with_name("progress-commands.json").write_bytes(serial(out))


if __name__=="__main__":
    main()

