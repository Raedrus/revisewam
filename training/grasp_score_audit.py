"""Post-fit native score audit at seven pregrasp states from the earlier validation fold."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .diagnose_native_planner import components, replan
from .round2 import CACHE, DATA, RUN, make, pack


@torch.no_grad()
def main(checkpoint):
    selected={}
    for row in json.loads((DATA/"index.json").read_text()):
        if row["split"]=="validation" and row["result"]["success"]:
            selected.setdefault(row["layout_id"],row["episode_id"])
    agent=make(json.loads((CACHE/"manifest.json").read_text()),128)
    agent.load(str(checkpoint))
    agent.model.eval()
    result=[]
    for i,(layout,eid) in enumerate(selected.items()):
        folder=CACHE/eid
        im=np.load(folder/"rgb.npy",mmap_mode="r")
        with np.load(folder/"local.npz") as f:
            a=f["action"]
            t=int(np.flatnonzero(a[:,7]<0)[0])-1
            command=torch.as_tensor(a[t+1:t+4],device="cuda")
            obs=pack(torch.from_numpy(im[t-2:t+1].copy()).reshape(18,64,64),torch.tensor(f["q"][t]))
        open_cmd=command.clone()
        open_cmd[:,7]=1
        z,chosen,_,planner=replan(agent,obs,101+i,None)
        values=[components(agent,z,seq,1501+i)["total"] for seq in (command,open_cmd,chosen)]
        result.append(dict(layout=layout,matched_close=values[0],same_arm_open=values[1],chosen_total=values[2],
                           chosen_closes=planner["action"][-1]<0,
                           rand_close_initial=planner["iterations"][0]["candidate_closes"],
                           rand_close_final=planner["iterations"][-1]["candidate_closes"]))
    path=checkpoint.with_suffix(".score.json")
    path.write_text(json.dumps(dict(checkpoint=checkpoint.name,rows=result,matched_close_ranked_higher=sum(x["matched_close"]>x["same_arm_open"] for x in result),
                        chosen_closes=sum(x["chosen_closes"] for x in result)),indent=2)+"\n")
    print(path)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("checkpoint",type=Path)
    main(p.parse_args().checkpoint)
