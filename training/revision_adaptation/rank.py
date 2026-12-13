"""Seal all twelve arms using detached pre-action packets and previously frozen artifacts."""
import time,hashlib
import numpy as np
import torch
from training.revision_study.decide import rank as reduce_scores
from training.revision_study.contracts import Start
from .protocol import (OUT,FIT,RUN,REPORT,PRACTICE,checked,registered,read,verify,write,hashes,
                       require,digest,COMMANDS,ARMS,FIXED,RETRIEVE,RIDGE)
from .protocol import complete_arms
from .adapters import dino,coord,estimate,load_frozen,fingerprint
from .fit import read_banks
from .guard import no_files
from .decision import predict
from .boundary import sensor_packet,check_start,check_scores


def infer(packet,panel,net,banks,alt=False):
    require(type(packet) is Start and packet.carry_goal.tolist()==torch.tensor([.34,.115,0.]).tolist(),
            "Unrecognized sensor packet or station")
    with no_files():
        key=dino(net,packet.ws_pickup,packet.wr_start)
        details,arms,donors={},{},{}
        for s,e in panel.items():
            tag=str(s)
            v3=predict(e,packet)
            if alt:
                code,w=check_start(e,packet)
                check_scores(e,packet,code,w,v3)
            else:
                code,w=torch.tensor(v3["code"]),torch.tensor(v3["transport"])
            details[tag]=v3
            cc=coord(e,packet.ws_pickup,packet.wr_start)
            proposed={k:[] for k in (*RETRIEVE,*RIDGE)}
            donors[tag]={}
            for i,c in enumerate(COMMANDS):
                values,ids=estimate(banks[s,c],code[i],key,cc,alt=alt)
                donors[tag][str(c)]=ids
                for name,val in values.items():
                    proposed[name].append(val)
            nest=packet.nest_crop.expand(3,-1,-1,-1)
            scores={"v3":v3}
            for name,vs in proposed.items():
                y=torch.stack(vs)
                rec=reduce_scores(COMMANDS,w,e.teacher.head(y,nest))|dict(code=y.tolist())
                require(rec["transport"]==v3["transport"],"Transport changed")
                if alt:
                    check_scores(e,packet,y,w,rec)
                scores[name]=rec
            scores.update({name:dict(choices=dict(weighted=c)) for name,c in FIXED.items()})
            complete_arms(scores)
            arms[tag]=scores
    return dict(feature_sha256=hashlib.sha256(key.tobytes()).hexdigest(),
                ties={tag:{k:[COMMANDS[i] for i,v in enumerate(x["weighted"]) if v==max(x["weighted"])]
                           for k,x in arm.items() if k not in FIXED} for tag,arm in arms.items()},
                details=details,choices={s:v["choices"]["weighted"] for s,v in details.items()},
                scores={s:v["weighted"] for s,v in details.items()},arms=arms,donors=donors)


def load_locked():
    verify(FIT,read(FIT/"artifacts.json"))
    panel,net=load_frozen()
    require(fingerprint(panel,net)==read(FIT/"frozen.json"),"Frozen identity changed")
    return panel,net,read_banks()


@torch.no_grad()
def run(ids,alt=False):
    panel,net,banks=load_locked()
    result={}
    for sid in ids:
        folder=OUT/"starts"/sid
        verify(folder,read(folder/"receipt.json"))
        packet=sensor_packet(folder)
        result[sid]=infer(packet,panel,net,banks,alt)
    require(fingerprint(panel,net)==read(FIT/"frozen.json"),"Frozen tensor change")
    return result


def issue():
    spec=checked()
    require(not (OUT/"audit/attempts").exists(),"Late issuance")
    ids=[j["scene_id"] for j in spec["scenes"]]
    require(len(set(ids))==48,"Wrong evaluation size")
    files=[]
    for sid in ids:
        files.extend([OUT/"starts"/sid/"receipt.json",OUT/"interventions"/f"capture-{sid}.json",
               OUT/"audit/capture-geometry"/f"{sid}.json",OUT/"audit/support"/f"capture-{sid}.json"])
    t=time.perf_counter()
    scores=run(ids)
    elapsed=time.perf_counter()-t
    write(OUT/"decisions.json",dict(commands=list(COMMANDS),scenes=scores,issued=time.time_ns(),issue_seconds=elapsed,
              lock=digest(FIT/"lock.json")))
    seal=OUT/"decisions.sha256.json"
    write(seal,hashes([OUT/"decisions.json",*files],OUT))
    verify(OUT,read(seal))
    require(run(ids[::-1],alt=True)==scores,"Independent rank disagreement")
    write(OUT/"readback.json",dict(seal=digest(seal),verified_ns=time.time_ns(),starts=len(ids),exact=True,
              arms=ARMS,seed_arm_menus=len(ids)*3*len(ARMS)))
    print("Sealed all arms and reproduced 48 starts from sensors in reverse order")


if __name__=="__main__":
    issue()
