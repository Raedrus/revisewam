"""Post hoc I3 maximum-score check. No threshold selection, fitting or motion."""
import torch
from tools.routing_audit import table
from training.revision_routing.fit import read,verify,require,digest
from training.revision_routing.fresh import Transfer,Fresh
from training.revision_study.contracts import COMMANDS

def run():
    rows=[]
    for study in (Transfer(),Fresh()):
        out=study.out
        verify(out,{"evaluated.sha256.json":read(out/"closed.json")["evaluation"]})
        verify(out,read(out/"evaluated.sha256.json"))
        require(digest(out/"routing.json")==read(out/"routing-readback.json")["digest"],"Score drift")
        ranking=read(out/"routing.json")
        for j in read(out/"results/rows.json"):
            for seed,p in ranking[j["scene_id"]].items():
                keep=p["cases"]["current"]["keep"]
                score=torch.tensor(keep["logits"]).sigmoid()*torch.tensor(p["transport"])
                require(COMMANDS[score.argmax()]==keep["choice"],"Changed action")
                rows.append(dict(scene=j["scene_id"],side=j["side"],reset=j["reset"],seed=seed,
                       any_seat="seated" in j["status"],chosen=keep["choice"],max_score=score.max().item(),
                       seated=j["status"][score.argmax().item()]=="seated"))
    table("feasibility.csv",sorted(rows,key=lambda r:(r["side"],r["reset"],r["scene"],r["seed"])))
    for side,possible in (("left",False),("left",True),("right",True)):
        values=[r["max_score"] for r in rows if r["side"]==side and r["any_seat"]==possible]
        print(side,possible,len(values)//3,min(values),max(values))
    for seed in "012":
        pos,neg=([r["max_score"] for r in rows if r["side"]=="left" and r["any_seat"]==v and r["seed"]==seed]
                 for v in (True,False))
        print(seed,sum((a>b)+.5*(a==b) for a in pos for b in neg),len(pos)*len(neg))

if __name__=="__main__":
    run()
