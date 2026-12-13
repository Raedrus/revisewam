"""Rebuild all decisions with changed order, ablate without reopening labels."""
from collections import Counter
import json
import torch
import numpy as np
from training.revision_discovery.data import checked_save
from training.revision_internals.fit import load_panel,named_hashes
from training.revision_encoders import features as enc
from .infer import policies,sensor,score,allowed
from .common import OUT,ROOT,REPORT,read,digest,verify,load,require
from .model import features


@torch.no_grad()
def replay():
    enc.configure("cuda")
    panel=load_panel()
    net=enc.vit()
    orig=named_hashes(net)
    enc.extract(net,torch.zeros(3,3,128,128))
    report={}
    for stage,tracks in (("train",("A",)),("dev",("A","B"))):
        root=OUT/stage
        verify(root,read(root/"decisions.sha256.json"))
        verify(ROOT,read(root/"lock.json")["files"])
        models=policies(tracks,panel)
        expected=read(root/"decisions.json")["scenes"]
        ids=[j["scene_id"] for j in read(root/"manifest.json")["scenes"]]
        entries,b=score(net,panel,models,[sensor(root/"starts"/s) for s in ids[::-1]])
        deltas=[]
        for sid,row in zip(ids[::-1],entries,strict=True):
            require(set(row)==set(expected[sid]),"Missing arms")
            for key,vals in row.items():
                prior=expected[sid][key]
                require(np.argmax(prior)==np.argmax(vals),"Changed decision")
                deltas.append(float(max(abs(np.subtract(prior,vals)))))
        require(max(deltas)<=2e-6,"Above float replay tolerance")
        clean=load(root/"inputs.pt")
        for (track,arm,s),m in models.items():
            if arm=="dino":
                subset=allowed(clean,False,s)
                require(set(subset)=={"ws","wr","joints","tokens","cell"} and m.state["base"] is not None,
                        "Non-start input")
                require(all("CoordConv" not in type(t).__name__ for t in m.modules()),"Legacy encoder hidden")
                require(not any(p.requires_grad for p in m.parameters()),"Unfrozen export")
                for mode,raw in m(subset).items():
                    torch.testing.assert_close(raw,torch.tensor([expected[i][f"{track}/dino/{mode}/{s}"] for i in ids]),
                                               rtol=0,atol=0)
        report[stage]=dict(max_abs_diff=max(deltas),rankings=len(deltas),
                           changed_scores=sum(d>0 for d in deltas),changed_decisions=0)
        if stage=="dev":
            verify(ROOT,read(OUT/"ablations.json"))
            extra={}
            for (track,arm,s),policy in models.items():
                if track!="B":
                    continue
                h=policy.inputs(allowed(clean,arm=="hybrid",s))
                record=read(OUT/f"checks/seed-{s}"/arm/"ablate.json")
                for name,r in record.items():
                    val=(h["t"]*torch.tensor(r["logits"]).sigmoid()).view(-1,3)
                    if name.startswith("both"):
                        torch.testing.assert_close(val,torch.tensor([expected[i][f"B/{arm}/coupled{name[-1]}/{s}"]
                                        for i in ids]),rtol=0,atol=1e-6)
                    else:
                        extra[f"B/{arm}/{name}/{s}"]=val.tolist()
            checked_save(OUT/"ablation-scores.json",json.dumps(extra,sort_keys=True).encode())
    require(orig==named_hashes(net),"Changed visual encoder")
    checked_save(REPORT/"replay.json",(json.dumps(report,sort_keys=True,indent=2)+"\n").encode())
    print(report)


if __name__=="__main__":
    replay()
