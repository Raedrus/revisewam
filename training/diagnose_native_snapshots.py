"""Score native binary gripper decisions at annotated validation event boundaries."""
import json
import numpy as np
import torch

from .round2 import CACHE, DATA, RUN, make, pack


@torch.no_grad()
def main():
    agent=make(json.loads((CACHE/"manifest.json").read_text()),256)
    value=agent._estimate_value
    def quantized(z, actions, task):
        commands=actions.clone()
        commands[:,:,7]=torch.where(commands[:,:,7]>=0,1.,-1.)
        return value(z,commands,task)
    agent._estimate_value=quantized
    layouts={}
    for row in json.loads((DATA/"index.json").read_text()):
        if row["split"]=="validation" and row["result"]["success"]:
            layouts.setdefault(row["layout_id"],row["episode_id"])
    probes=[]
    for i,(layout,episode) in enumerate(layouts.items()):
        ep=CACHE/episode
        images=np.load(ep/"rgb.npy",mmap_mode="r")
        with np.load(ep/"local.npz") as raw:
            actions=raw["action"][:,7]
            close=int(np.flatnonzero(actions[1:]<0)[0])+1
            release=close+int(np.flatnonzero(actions[close:]>0)[0])
            for event,start in (("close",close),("release",release)):
                obs=pack(torch.tensor(images[start-3:start].copy()).reshape(18,64,64),torch.tensor(raw["q"][start-1]))
                probes.append((layout,i,event,obs))
    results=[]
    for step in range(1000,5001,1000):
        agent.load(str(RUN/f"step_{step}.pt"))
        agent.model.eval()
        for layout,i,event,obs in probes:
            for repeat in range(3):
                seed=101+i+1000*repeat
                torch.manual_seed(seed)
                action=agent.act(obs,t0=True,eval_mode=True)
                results.append(dict(step=step,layout=layout,event=event,seed=seed,closed=bool(action[7]<0)))
    summary={}
    for step in range(1000,5001,1000):
        summary[step]={event:sum(row["closed"]==(event=="close") for row in results
                                  if row["step"]==step and row["event"]==event) for event in ("close","release")}
    (RUN/"native_diagnosis/snapshots.json").write_text(json.dumps(dict(correct_per_21=summary,rows=results),indent=2)+"\n")
    print(summary)

if __name__=="__main__":
    main()
