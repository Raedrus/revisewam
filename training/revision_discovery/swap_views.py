"""Do the deployed forecasters actually use either camera? No refitting or target peeking."""
import torch
import numpy as np
from training.revision_stage2.predict import load_panel
from training.revision_study.fit import configure
from .data import inventory, read_hand, require, table
from .forecast import starts


@torch.no_grad()
def run():
    configure("cpu")
    data=inventory()
    rows=[t for t in data.pickups.values() if t.split=="development"]
    require(len(rows)==36,"Different pickup group")
    ws,wr,q,tip,u,goal=starts(rows)
    panel=load_panel()
    recipients=[]
    donors=[]
    for i,a in enumerate(rows):
        for j,b in enumerate(rows):
            if a.session!=b.session and a.stratum==b.stratum and a.command==b.command:
                recipients.append(i)
                donors.append(j)
    require(set(recipients)==set(range(36)) and len(set(recipients.count(i) for i in set(recipients)))==1,
            "Unbalanced donors")
    hands=[read_hand(k.folder) for k in rows]
    outputs=[]
    for s,entry in panel.items():
        t=entry.teacher
        y=t.reader(torch.stack([h.wrist for h in hands]),torch.stack([h.fingers for h in hands]))
        for mode in ("original","swap_workspace","swap_wrist","swap_both"):
            i=recipients
            w=ws[donors if mode in ("swap_workspace","swap_both") else i]
            r=wr[donors if mode in ("swap_wrist","swap_both") else i]
            z=t.base.encode_start(w,r,q[i],tip[i])
            lift=t.base.rollout(z,u[i],goal[i])["z_lift"]
            pred=entry.models["incumbent"].rollout(w,r,q[i],z,lift,u[i],goal[i])["c_arr_hat"]
            err=(pred-y[i]).square().mean(1)
            for a,b,e in zip(i,donors,err,strict=True):
                outputs.append(dict(seed=s,mode=mode,recipient=rows[a].trial_id,donor=rows[b].trial_id,
                                    command=rows[a].command,goal=rows[a].side,mse=e.item()))
            print(s,mode,len(err),err.mean().item())
        entry.assert_frozen()
    table("frozen-camera-swaps.csv",outputs)


if __name__=="__main__":
    run()
