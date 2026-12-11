"""Replay pregrasp decisions using isolated components of the frozen native planner score."""
import json
import numpy as np
import torch
from .round2 import CACHE, DATA, RUN, make, pack


@torch.no_grad()
def main():
    from contextlib import nullcontext
    from unittest.mock import patch
    agent=make(json.loads((CACHE/"manifest.json").read_text()),256)
    agent.load(str(RUN/json.loads((RUN/"selected.json").read_text())["checkpoint"]))
    agent.model.eval()
    score=agent._estimate_value
    def physical(z,actions,task):
        applied=actions.clone()
        applied[:,:,7]=torch.where(applied[:,:,7]>=0,1.,-1.)
        return score(z,applied,task)
    agent._estimate_value=physical
    layouts={}
    for row in json.loads((DATA/"index.json").read_text()):
        if row["split"]=="validation" and row["result"]["success"]:
            layouts.setdefault(row["layout_id"],row["episode_id"])
    def zeros_after(function):
        def wrapped(*args,**kwargs):
            return torch.zeros_like(function(*args,**kwargs))
        return wrapped
    results=[]
    from common import math as native_math
    original_q=agent.model.Q
    original_reward=agent.model.reward
    # A uniform categorical distribution over symmetric symlog bins decodes to zero.
    for i,(layout,eid) in enumerate(layouts.items()):
        ep=CACHE/eid
        with np.load(ep/"local.npz") as f:
            t=int(np.flatnonzero(f["action"][:,7]<0)[0])-1
            images=np.load(ep/"rgb.npy",mmap_mode="r")
            obs=pack(torch.tensor(images[t-2:t+1].copy()).reshape(18,64,64),torch.tensor(f["q"][t]))
        for s in range(3):
            seed=101+i+s*1000
            for mode in ("native","q_only","reward_only"):
                ctx=nullcontext()
                if mode=="reward_only":
                    ctx=patch.object(agent.model,"Q",side_effect=zeros_after(original_q))
                if mode=="q_only":
                    ctx=patch.object(agent.model,"reward",side_effect=zeros_after(original_reward))
                with ctx:
                    torch.manual_seed(seed)
                    act=agent.act(obs,t0=True,eval_mode=True)
                results.append(dict(layout=layout,seed=seed,component=mode,close=bool(act[7]<0)))
    totals={name:sum(r["close"] for r in results if r["component"]==name) for name in ("native","q_only","reward_only")}
    (RUN/"native_diagnosis/score_parts.json").write_text(json.dumps(dict(closes_per_21=totals,rows=results),indent=2)+"\n")
    print(totals)

if __name__=="__main__":
    main()
