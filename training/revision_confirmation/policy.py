"""Standalone endpoint. Only current camera frames and measured joints enter predict()."""
import argparse,json
from pathlib import Path
import cv2
import numpy as np
import torch
from training.guide_reversal.model_eval import SeatingHead
from training.world_model.models import BaseWorldModel,GripTransitionAdapter,FixtureEncoder,SeatingScorer
from training.revision_study.contracts import COMMANDS,Start,command
from training.revision_study.receipts import verify,digest
from training.revision_study.decide import rank
from training.revision_sliding.sensors import start
from training.revision_adaptation.adapters import dino,neighbors
from training.revision_adaptation.guard import no_files,camera
from training.revision_encoders import features as enc
from .protocol import BUNDLE,read,require,RADIUS


def encoder():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    enc.configure("cuda")
    net=enc.vit()
    enc.extract(net,torch.zeros(2,3,128,128))
    return net


def select(key,mem):
    practice=mem["keys"][0,24:]
    old=mem["keys"][:,:24].reshape(-1,12288)
    dp=float(np.min(np.sum((practice-key)**2,axis=1)))
    dh=float(np.min(np.sum((old-key)**2,axis=1)))
    return dict(practice=dp,archive=dh,accepted=dp<=float(mem["radius"]) and dp<dh)


class Policy:
    def __init__(self,seed=0,*,root=BUNDLE,net=None):
        require(type(seed) is int and seed in range(3),"Expected seed 0, 1 or 2")
        root=Path(root)
        seal=read(root/"runtime.json")
        require(set(seal)=={"memory.npz","seed0.pt","seed1.pt","seed2.pt","encoder.json"},"Bundle shape")
        verify(root,seal)
        meta=read(root/"encoder.json")
        require(meta["checkpoint"]==enc.SHA,"Wrong encoder")
        verify(enc.REPO,meta["repo"])
        self.seed=seed
        self.net=encoder() if net is None else net
        self.identity=digest(root/"runtime.json")
        with np.load(root/"memory.npz",allow_pickle=False) as z:
            require(set(z.files)=={"keys","values","radius"} and z["keys"].shape==(3,30,12288)
                and z["values"].shape==(3,3,30,4) and z["radius"].shape==() and float(z["radius"])==RADIUS,
                "Invalid memory")
            self.mem=dict(keys=z["keys"],values=z["values"][seed].copy(),radius=z["radius"])
        for value in self.mem.values():
            require(np.isfinite(value).all(),"Nonfinite memory")
            value.setflags(write=False)
        with torch.random.fork_rng(devices=[]),torch.device("cpu"):
            self.base=BaseWorldModel(z_dim=64)
            self.g=GripTransitionAdapter(c_dim=4,z_dim=64)
            self.head=SeatingHead({"fixture_enc":FixtureEncoder(v_dim=32),
                "scorer":SeatingScorer(c_dim=4,v_dim=32,z_dim=64,use_base_z=False)})
        bundle=torch.load(root/f"seed{seed}.pt",weights_only=True,map_location="cpu")
        require(bundle["seed"]==seed,"Seed mismatch")
        for mod,name in ((self.base,"base"),(self.g,"g"),(self.head,"head")):
            mod.load_state_dict(bundle[name],strict=True)
            mod.eval().requires_grad_(False)

    @torch.no_grad()
    def predict(self,workspace,wrist,joints,*,rollback=False):
        with no_files():
            packet=start(workspace,wrist,joints)
            return self.score(packet,rollback=rollback)

    @torch.no_grad()
    def score(self,packet,*,rollback=False):
        require(type(packet) is Start and torch.equal(packet.carry_goal,torch.tensor([.34,.115,0.])),
                "Only calibrated right station supported")
        with no_files():
            key=dino(self.net,packet.ws_pickup,packet.wr_start)
            support=select(key,self.mem)
            retrieve=support["accepted"] and not rollback
            ws,wr,q,tip,goal,nest=(v.expand(3,*v.shape) for v in (packet.ws_pickup,packet.wr_start,
                packet.q_start,packet.tip_start,packet.carry_goal,packet.nest_crop))
            actions=torch.stack([command(c) for c in COMMANDS])
            z=self.base.encode_start(ws,wr,q,tip)
            base=self.base.rollout(z,actions,goal)
            w=base["logit_lift"].sigmoid().flatten()*base["logit_arr"].sigmoid().flatten()
            if retrieve:
                values=[neighbors(key,keys,ys)[0] for keys,ys in zip(self.mem["keys"],self.mem["values"])]
                code=torch.tensor(np.stack(values),dtype=torch.float32)
            else:
                code=self.g.rollout(ws,wr,q,z,base["z_lift"],actions,goal)["c_arr_hat"]
            scores=rank(COMMANDS,w,self.head(code,nest))|dict(code=code.tolist())
        return dict(seed=self.seed,support=support,route="matched_knn" if retrieve else "v3",
             command=scores["choices"]["weighted"],scores=scores,identity=self.identity)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder",type=Path,help="start-workspace.png, start-wrist.png, encoders.npz with q_start")
    ap.add_argument("--seed",type=int,default=0)
    ap.add_argument("--rollback",action="store_true")
    args=ap.parse_args()
    policy=Policy(args.seed)
    with np.load(args.folder/"encoders.npz",allow_pickle=False) as z:
        q=z["q_start"]
    print(json.dumps(policy.predict(*[camera(args.folder/f"start-{v}.png") for v in ("workspace","wrist")],
                                   q,rollback=args.rollback),indent=2,allow_nan=False))


if __name__=="__main__":
    main()
