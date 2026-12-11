"""Fine-tune round-2 TD-MPC2 on paired pickup outcomes; deploy its original joint MPPI."""
import argparse
from collections import deque
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation

from .round2 import CACHE, RUN, ROOT, make, pack, decode
from .eval_pilot import camera_pair

BASE = ROOT / "outputs/grasp_round3"
DATA = BASE / "data"
OUT = BASE / "native"
H = 3


def rewards(f):
    # Physical outcome measurements enter training targets only.
    tip = f["hand_pos_m"] + Rotation.from_quat(f["hand_quat_wxyz"][:,[1,2,3,0]]).apply([0,0,.103])
    dist = np.linalg.norm(tip-f["cube_pos_m"],axis=1)
    progress = np.clip((f["outcome_height"]-.025)/.10,0,1)
    held = f["outcome_held"].astype(bool)
    lifted = (f["outcome_height"]>.10) & held
    potential = np.exp(-6*dist) + .5*np.exp(-30*dist) + 2*progress
    return (5*np.diff(potential) + .025*held[1:] + .25*lifted[1:]).astype(np.float32)


class MatchedReplay:
    def __init__(self, paths, batch, seed):
        fields = {k:[] for k in ("rgb","q","a","r","mc","terminal")}
        starts, counts = [], []
        offset = 0
        self.files = []
        for path in paths:
            with np.load(path) as f:
                assert f["split"].item()=="train"
                r = rewards(f)
                q = f["q"]
                a = f["actions"]
                assert len(q)==len(r)+1 and len(r)==len(a)
                # Prefix frames are common across matched continuations. Keep one copy of
                # their transition starts, retaining history frames for all branch boundaries.
                lo = 0 if f["mode"].item()=="nominal" else int(f["fork_frame"])-1
                first = max(0,lo-2)
                count=len(q)-H-lo
                assert count > 0
                starts.append(offset+lo-first)
                counts.append(count)
                rgb=f["rgb"][first:]
                fields["rgb"].append(rgb)
                fields["q"].append(q[first:])
                fields["a"].append(np.concatenate((np.zeros((1,8),np.float32),a))[first:])
                fields["r"].append(np.r_[np.float32(0),r][first:])
                # Label action t with observable future discounted return of its recorded continuation.
                mc=np.zeros(len(q),np.float32)
                for j in range(len(q)-1,0,-1):
                    mc[j]=r[j-1]+(.9908759124*mc[j+1] if j+1<len(q) else 0.)
                fields["mc"].append(mc[first:])
                end=np.zeros(len(rgb),np.float32);end[-1]=1
                fields["terminal"].append(end)
                offset+=len(rgb)
                self.files.append(str(path.relative_to(DATA)))
        self.t={k:torch.as_tensor(np.concatenate(v),device="cuda") for k,v in fields.items()}
        # Draw uniformly by branch, then within the allowed window of that branch.
        self.starts=np.array(starts);self.counts=np.array(counts)
        self.hist_starts=np.cumsum([0]+[len(x) for x in fields["q"][:-1]])
        self.batch_size=batch
        self.rng=np.random.default_rng(seed)
        self.time=torch.arange(H+1,device="cuda")[:,None]
        self.past=torch.arange(-2,1,device="cuda")

    def get(self):
        k=self.rng.integers(len(self.starts),size=self.batch_size)
        t0=self.starts[k]+self.rng.integers(self.counts[k])
        ix=self.time+torch.as_tensor(t0,device="cuda")
        hist=torch.maximum(ix[:,:,None]+self.past,torch.as_tensor(self.hist_starts[k],device="cuda")[None,:,None])
        obs=pack(self.t["rgb"][hist].flatten(2,3),self.t["q"][ix])
        ix=ix[1:]
        return obs,self.t["a"][ix],self.t["r"][ix,None],self.t["terminal"][ix,None],self.t["mc"][ix,None]

    def sample(self):
        obs,a,r,e,_=self.get()
        return obs,a,r,e,None


class NativePolicy:
    def __init__(self, checkpoint):
        meta=json.loads((CACHE/"manifest.json").read_text())
        self.agent=make(meta,128)
        self.agent.load(str(checkpoint))
        self.agent.model.eval()
        score=self.agent._estimate_value
        def physical(z,actions,task):
            u=actions.clone()
            u[:,:,7]=torch.where(u[:,:,7]>=0,1.,-1.)
            return score(z,u,task)
        self.agent._estimate_value=physical
        self.frames=deque(maxlen=3)

    @torch.no_grad()
    def act(self,rgb,q):
        pair=camera_pair(rgb)
        first=not self.frames
        if first:self.frames.extend([pair,pair])
        self.frames.append(pair)
        measured=torch.as_tensor(q,dtype=torch.float32)
        a=self.agent.act(pack(torch.from_numpy(np.concatenate(self.frames)),measured),t0=first,eval_mode=True)
        return decode(a,measured).numpy()


def auxiliary(agent,replay):
    from common.math import soft_ce, two_hot_inv
    obs, actions, _, _, returns = replay.get()
    z=agent.model.encode(obs[0],None)
    u=actions[0]
    logits=agent.model.Q(z,u,None,return_type="all")
    mc=returns[0]
    mc_loss=torch.stack([soft_ce(logit,mc,agent.cfg).mean() for logit in logits]).mean()
    # Penalize optimistic Q extrapolation under broad proposals. This uses no expert
    # action target, no privileged inputs and no fabricated transition outcomes.
    n=8
    zr=z[:,None,:].expand(-1,n,-1).reshape(-1,z.shape[-1])
    proposal=torch.empty((len(z)*n,8),device=z.device).uniform_(-1,1)
    proposal[:,7]=torch.where(proposal[:,7]>=0,1.,-1.)
    random_q=two_hot_inv(agent.model.Q(zr,proposal,None,return_type="all"),agent.cfg).mean(0).reshape(len(z),n)
    observed_q=two_hot_inv(logits,agent.cfg).mean(0).reshape(len(z),1)
    conservative=F.softplus(random_q-observed_q).mean()
    loss=mc_loss+.2*conservative
    agent.optim.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(agent.model.parameters(),20)
    agent.optim.step()
    agent.optim.zero_grad(set_to_none=True)
    return float(mc_loss.detach()),float(conservative.detach())


def train(args):
    torch.manual_seed(1723)
    OUT.mkdir(parents=True,exist_ok=True)
    run=OUT/args.tag
    run.mkdir(exist_ok=False)
    if args.smoke:
        paths=sorted(p for p in DATA.glob("*/*.npz") if not p.name.endswith(".partial.npz"))[:4]
    else:
        entries=json.loads((DATA/"index.json").read_text())
        assert len({e["layout_id"] for e in entries})==32
        paths=[DATA/e["path"] for e in entries]
    replay=MatchedReplay(paths,args.batch,1723)
    source=json.loads((RUN/"selected.json").read_text())
    ck=RUN/source["checkpoint"]
    assert hashlib.sha256(ck.read_bytes()).hexdigest()==source["sha256"]
    agent=make(json.loads((CACHE/"manifest.json").read_text()),args.batch)
    agent.load(str(ck))
    for group in agent.optim.param_groups:group["lr"]*=.6
    for group in agent.pi_optim.param_groups:group["lr"]*=.6
    protocol=dict(seed=1723,base_sha256=source["sha256"],updates=args.steps,batch=args.batch,
                  files=replay.files,auxiliary_frequency=2,planner="round-2 native 512 joint sequences, 6 MPPI iterations, horizon 3, binary gripper score")
    (run/"protocol.json").write_text(json.dumps(protocol,indent=2))
    for step in range(1,args.steps+1):
        metric=agent.update(replay)
        if not torch.isfinite(metric["total_loss"]):raise ValueError(step)
        aux=auxiliary(agent,replay) if step%2==0 else None
        if aux and not np.isfinite(aux).all():raise ValueError(step)
        if step%100==0: print(step,float(metric["total_loss"]),aux,flush=True)
        if step in (1000,2500,args.steps):
            agent.save(run/f"step_{step}.pt")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--tag",default="paired_pickup")
    p.add_argument("--steps",type=int,default=4000)
    p.add_argument("--batch",type=int,default=128)
    p.add_argument("--smoke",action="store_true")
    train(p.parse_args())
