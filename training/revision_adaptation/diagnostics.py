"""Descriptive readback of revision, replay and retrieval. No fitted interpretation."""
import csv
from collections import Counter
import numpy as np
import torch
from .protocol import (ROOT,OUT,REPORT,FIT,REGIMES,COMMANDS,RETRIEVE,ARMS,
                       checked,verify,read,require)
from .sensors import table,store
from .results import rows
from .rank import load_locked
from .adapters import dino,fingerprint
from .boundary import sensor_packet
from .guard import no_files


def donor_replay(d,keys,values):
    distance=np.array([np.sum((x-d)**2) for x in keys])
    cutoff=np.sort(distance)[2]
    mass=np.where(distance<cutoff,1.,0.)
    mass[distance==cutoff]=(3.-mass.sum())/sum(distance==cutoff)
    weights=mass/3.
    return weights,distance,weights@values


@torch.no_grad()
def main():
    spec=checked()
    verify(ROOT,read(OUT/"evaluated.json"))
    verify(OUT,read(OUT/"decisions.sha256.json"))
    ranks=read(OUT/"decisions.json")["scenes"]
    panel,net,banks=load_locked()
    neighbors=[]
    deltas=[]
    ties=Counter()
    for j in spec["scenes"]:
        sid=j["scene_id"]
        row=ranks[sid]
        packet=sensor_packet(OUT/"starts"/sid)
        with no_files():
            query=dino(net,packet.ws_pickup,packet.wr_start)
            for s in range(3):
                pred=row["arms"][str(s)]
                ties.update(k for k,v in row["ties"][str(s)].items() if len(v)>1)
                for i,c in enumerate(COMMANDS):
                    info=dict(scene=sid,seed=s,command=c,regime=j["regime"],draw=j["block"]+1)
                    bank=banks[s,c]
                    for k in RETRIEVE:
                        n=24 if k=="archive_knn" else 30
                        values=bank["reuse" if k=="reuse_forecast" else "values"][:n]
                        w,dist,value=donor_replay(query,bank["keys"][:n],values)
                        found=row["donors"][str(s)][str(c)][k]
                        require([m[0] for m in found]==np.flatnonzero(w).tolist() and
                                all(abs(w[t]-v)<1e-14 and dist[t]==d for t,v,d in found),"Donor mismatch")
                        require(np.allclose(value,pred[k]["code"][i],atol=1e-7,rtol=1e-7),"Retrieval mismatch")
                        neighbors.append(info|dict(arm=k,n=len(found),min_squared=float(min(dist)),
                            mean_squared=float(w@dist),practice_weight=float(w[24:].sum()),
                            indices=" ".join(str(t) for t,_,_ in found)))
                    diff=np.subtract(pred["primary"]["code"][i],pred["v3"]["code"][i])
                    deltas.append(info|dict(norm=float(np.linalg.norm(diff)),
                        **{f"v{k}":float(x) for k,x in enumerate(diff)}))
    require(fingerprint(panel,net)==read(FIT/"frozen.json"),"Changed model")
    spread=[]
    for s in range(3):
        for c in COMMANDS:
            values=np.array([[x[f"v{i}"] for i in range(4)] for x in deltas if x["seed"]==s and x["command"]==c])
            require(values.shape==(48,4),"Code coverage")
            m=values.mean(axis=0)
            spread.append(dict(seed=s,command=c,mean_vector_norm=float(np.linalg.norm(m)),
                rms_deviation=float(np.sqrt(np.mean(np.sum((values-m)**2,axis=1))))))
    events=rows("menus.csv")
    comparisons=[]
    for s in ("0","1","2"):
        per={(x["scene"],x["rep"],x["arm"]):x for x in events if x["seed"]==s}
        for regime in (*REGIMES,"all"):
            primary=[x for x in per.values() if x["arm"]=="primary" and regime in ("all",x["regime"])]
            for k in (*ARMS,"observed"):
                matched=[(x,per[x["scene"],x["rep"],k]) for x in primary]
                valid=[(x,y) for x,y in matched if y["choice"]]
                gains=sum(x["hit"]>y["hit"] for x,y in valid)
                losses=sum(x["hit"]<y["hit"] for x,y in valid)
                comparisons.append(dict(seed=s,regime=regime,reference=k,paired=len(valid),
                    gains=gains,losses=losses,ties=len(valid)-gains-losses,net=gains-losses,
                    disagreements=sum(x["choice"]!=y["choice"] for x,y in valid)))
    table("donors.csv",neighbors)
    table("corrections.csv",deltas)
    table("spread.csv",spread)
    table("contrasts.csv",comparisons)
    report=dict(verified_lookups=len(neighbors),top_score_ties=dict(ties),expanded_donor_ties=sum(
        x["n"]>3 for x in neighbors))
    store(REPORT/"retrieval.json",report)
    print(report)


if __name__=="__main__":
    main()
