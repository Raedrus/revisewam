"""Rebuild the archived DINOv2 linear reference with no test job or side field."""
import torch
from training.revision_encoders import features as enc
from training.revision_encoders.evaluate import archive,inventory,load_panel,decode,command
from training.revision_discovery.data import checked_save
from training.revision_study.decide import rank
from training.revision_study.contracts import GOALS
from .study import ROOT,REPORT,COMMANDS,require,verify,read,digest
from .sensors import load
import json


def side(obs):
    return ("left","right")[int(obs.carry_goal[1]>0)]


@torch.no_grad()
def replay(net,reference,observations,panel):
    features=enc.extract(net,torch.stack([a.ws_pickup for a in observations]))[0]
    keys=[(cmd,side(a)) for a in observations for cmd in COMMANDS]
    train_keys,train_x,train_y=reference
    response=[{} for _ in observations]
    for s,entry in panel.items():
        t=entry.teacher
        code=decode(train_keys,keys,train_x,train_y[s],features.repeat_interleave(3,0).flatten(1))
        for i,obs in enumerate(observations):
            ws,wr,q,tip,goal,nest=(a.expand(3,*a.shape) for a in
                                  (obs.ws_pickup,obs.wr_start,obs.q_start,obs.tip_start,obs.carry_goal,obs.nest_crop))
            z=t.base.encode_start(ws,wr,q,tip)
            base=t.base.rollout(z,torch.stack([command(c) for c in COMMANDS]),goal)
            p=(base["logit_lift"].sigmoid()*base["logit_arr"].sigmoid()).flatten()
            c=code[3*i:3*i+3]
            response[i][str(s)]=rank(COMMANDS,p,t.head(c,nest))|dict(code=c.tolist())
        entry.assert_frozen()
    return response


@torch.no_grad()
def run():
    enc.configure("cuda")
    enc.check_parents()
    verify(enc.OUT,read(enc.OUT/"fit.json"))
    protocol=read(enc.OUT/"protocol.json")
    verify(enc.REPO,protocol["repo"])
    train=archive(inventory(),"train")
    require(train.ids==protocol["order"],"Unexpected archive")
    source=torch.load(enc.OUT/"train.pt",weights_only=True,map_location="cpu")
    panel=load_panel()
    ref=(train.keys,source["dino"].flatten(1),{s:e.teacher.reader(train.wrist,train.fingers) for s,e in panel.items()})
    net=enc.vit()
    records=[]
    for name in ("revision-grip-20261212-v1","revision-placement-slide-20261212-v1"):
        root=ROOT/"outputs"/name
        lock=read(root/"lock.json")
        verify(ROOT,lock["files"])
        require(digest(root/"extra.json")==read(root/"extra-replay.json")["digest"],"DINO reference drift")
        ids=[j["scene_id"] for j in read(root/"manifest.json")["scenes"]]
        obs=[load(root/"starts"/k) for k in ids]
        predictions=replay(net,ref,obs,panel)
        original=read(root/"extra.json")
        for k,a,pred in zip(ids,obs,predictions,strict=True):
            for seed,z in pred.items():
                target=original[k][seed]["dino"]
                require(target==z,"DINO replay differs")
                records.append(dict(dataset=name,scene=k,seed=seed,station=side(a),exact=True,
                                    choice=z["choices"]["weighted"]))
    checked_save(REPORT/"dino-replay.json",(json.dumps(records,sort_keys=True,indent=2)+"\n").encode())
    print(len(records),"exact DINO score records")


if __name__=="__main__":
    run()
