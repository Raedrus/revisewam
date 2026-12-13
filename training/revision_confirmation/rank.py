"""Prospective issuance. The packaged endpoint must also agree with an independent calculation."""
import json,time
import numpy as np
import torch
from training.revision_stage2.predict import _score_seed
from training.revision_adaptation.rank import load_locked,infer
from training.revision_adaptation.adapters import fingerprint,dino
from training.revision_adaptation.guard import no_files
from training.revision_selective.rank import stripped
from training.revision_selective.routing import gallery,distances
from training.revision_study.decide import rank
from .policy import Policy
from .boundary import sensor_packet,check_scores
from .protocol import (ROOT,RUN,OUT,BUNDLE,ARMS,COMMANDS,STUDENTS,ROUTES,CANDIDATE,
                       checked,read,verify,digest,hashes,require,write,RADIUS,N)


def support(key,old,new):
    loo=float(max(distances(x,np.delete(new,i,axis=0)).min() for i,x in enumerate(new)))
    dp=float(distances(key,new).min())
    dh=float(distances(key,old).min())
    return dict(practice=dp,archive=dh,accepted=dp<=RADIUS and dp<dh,loo_radius=loo,
                loo=dp<=loo and dp<dh,loo_scaled=dp<=loo*7/6 and dp<dh)


@torch.no_grad()
def score(packet,panel,net,banks,policies,alt=False):
    result=infer(packet,panel,net,banks,alt)
    with no_files():
        routing=support(dino(net,packet.ws_pickup,packet.wr_start),*gallery(banks))
        result["routing"]=routing
        result["mean"]={}
        for s,e in panel.items():
            tag=str(s)
            scores=result["arms"][tag]
            base=scores["v3"]
            w=torch.tensor(base["transport"])
            controls=_score_seed(e,packet)
            require(all(controls["incumbent"][k]==v for k,v in base.items()),"Incumbent mismatch")
            for k in STUDENTS:
                require(controls[k]["transport"]==base["transport"],"Control transport")
                scores[k]=controls[k]
            mean=torch.tensor(np.stack([banks[s,c]["values"][24:].mean(0) for c in COMMANDS]),dtype=w.dtype)
            nest=packet.nest_crop.expand(3,-1,-1,-1)
            avg=rank(COMMANDS,w,e.teacher.head(mean,nest))|dict(code=mean.tolist())
            result["mean"][tag]=avg
            if alt:
                check_scores(e,packet,mean,w,avg)
            for k,source in ROUTES.items():
                scores[k]=(avg if source=="mean" else scores[source]) if routing["accepted"] else base
            for k in ("loo","loo_scaled"):
                scores[k]=scores["matched_knn"] if routing[k] else base
            record=policies[s].score(packet)
            require(all(routing[k]==v for k,v in record["support"].items()) and
                    scores[CANDIDATE]==record["scores"] and
                    record["command"]==scores[CANDIDATE]["choices"]["weighted"],"Standalone discrepancy")
            require(set(scores)==set(ARMS),"Candidate coverage")
    return json.loads(json.dumps(result,allow_nan=False))


@torch.no_grad()
def run(ids,alt=False):
    verify(BUNDLE,read(BUNDLE/"seal.json"))
    panel,net,banks=load_locked()
    policies={s:Policy(s,net=net) for s in panel}
    before=fingerprint(panel,net)
    results={}
    for i,sid in enumerate(ids):
        folder=OUT/"starts"/sid
        verify(folder,read(folder/"receipt.json"))
        packet=(stripped if alt else sensor_packet)(folder)
        results[sid]=score(packet,panel,net,banks,policies,alt)
        if (i+1)%36==0:
            print("Replayed" if alt else "Scored",i+1,flush=True)
    require(fingerprint(panel,net)==before,"Frozen parameter drift")
    return results


def issue():
    m=checked()
    ids=[j["scene_id"] for j in m["scenes"]]
    require(len(set(ids))==N and not (OUT/"audit/attempts").exists(),"Incomplete setup or early motion")
    files=[OUT/"decisions.json"]
    for sid in ids:
        files.extend([OUT/"starts"/sid/"receipt.json",OUT/"interventions"/f"capture-{sid}.json",
            OUT/"audit/capture-geometry"/f"{sid}.json",OUT/"audit/support"/f"capture-{sid}.json"])
    clock=time.perf_counter()
    values=run(ids)
    write(OUT/"decisions.json",dict(issued=time.time_ns(),commands=list(COMMANDS),scenes=values,
        issue_seconds=time.perf_counter()-clock,lock=digest(RUN/"precommit.json"),
        bundle=digest(BUNDLE/"runtime.json")))
    seal=OUT/"decisions.sha256.json"
    write(seal,hashes(files,OUT))
    verify(OUT,read(seal))
    require(run(ids[::-1],True)==read(OUT/"decisions.json")["scenes"],"Reverse replay mismatch")
    write(OUT/"readback.json",dict(verified_ns=time.time_ns(),seal=digest(seal),exact=True,
            arms=ARMS,starts=N,seed_arm_menus=N*3*len(ARMS)))
    print("Issuance sealed and reproduced",N*3*len(ARMS))


if __name__=="__main__":
    issue()
