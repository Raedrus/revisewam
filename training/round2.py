"""Train and select TD-MPC2 with synchronized RGB, measured joints and local control actions."""
import argparse,json,sys,time,hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from . import tdmpc2_rgb as base
from .train_pilot import UPSTREAM
from .rerender_pilot import DATA,SOURCE,ROOT

CACHE=ROOT/"outputs/task1_tdmpc2_rig2_cache"
RUN=ROOT/"outputs/task1_tdmpc2_round2"
CAP=.055

def pack(pixels,q):
    scale=q.new_tensor([3.]*7+[.04,.04])
    return torch.cat([pixels.flatten(-3).float(),q/scale],dim=-1)

def decode(a,q):
    dq=CAP*a[:7].clamp(-1,1)
    aperture=.04*float(a[7]>=0)
    return torch.cat((q[:7]+dq, q.new_full((2,),aperture)))

class Fusion(nn.Module):
    def __init__(self,image):
        super().__init__()
        self.image=image
        self.project=nn.Sequential(nn.Linear(521,512),nn.LayerNorm(512),nn.Mish(),nn.Linear(512,512))
    def forward(self,x):
        if x.ndim==3:
            return torch.stack([self(y) for y in x])
        visual=self.image(x[:,:-9].reshape(-1,18,64,64))
        return self.project(torch.cat((visual,x[:,-9:]),-1)).reshape(-1,64,8).softmax(-1).flatten(1)

def make(meta,batch):
    agent=base.make_agent(UPSTREAM,meta,batch,3,action_dim=8)
    fusion=Fusion(agent.model._encoder["rgb"]).cuda()
    agent.model._encoder["rgb"]=fusion
    agent.optim.param_groups[0]["params"].extend(fusion.project.parameters())
    agent.model.eval()
    return agent

class Replay(base.DevicePixelReplay):
    def __init__(self,split,batch,seed):
        super().__init__(CACHE,split,batch,3,seed)
        ep=[e for e in self.meta["episodes"] if e["split"]==split]
        self.q=torch.empty((len(self.frames),9),device=self.device)
        self.commands=torch.empty((len(self.frames),8),device=self.device)
        self.term_indices=[]
        for e,s in zip(ep,self.frame_start.tolist()):
            with np.load(CACHE/e["episode_id"]/"local.npz") as f:
                n=len(f["q"])
                self.q[s:s+n]=torch.from_numpy(f["q"])
                self.commands[s:s+n]=torch.from_numpy(f["action"])
                self.term_indices.append(s+n-1)
    def batch(self,starts,first):
        times=self.offsets+first
        history=torch.maximum(starts[None,:,None],times[:,:,None]+self.past)
        obs=pack(self.frames[history].flatten(2,3),self.q[times])
        idx=times[1:]
        return obs,self.commands[idx],self.rewards[idx,None],self.terminals[idx,None],None
    def sample(self):
        draws=self.rng.integers(self.ends[-1],size=self.batch_size)
        ix=torch.as_tensor(self.ends.searchsorted(draws,side="right"),device=self.device)
        starts=self.frame_start[ix]
        return self.batch(starts,starts+torch.as_tensor(draws,device=self.device)-self.window_start[ix])

def prepare():
    base.prepare(DATA,CACHE)
    prepare_local_labels()

def prepare_local_labels():
    for e in json.loads((CACHE/"manifest.json").read_text())["episodes"]:
        rows=[json.loads(l) for l in (DATA/"episodes"/e["episode_id"]/"trajectory.jsonl").read_text().splitlines()]
        q=np.asarray([r["joint_pos"] for r in rows],np.float32)
        u=np.asarray([r["joint_target_applied"] for r in rows],np.float32)
        assert np.array_equal(u[:,7],u[:,8])
        a=np.zeros((len(q),8),np.float32)
        a[1:,:7]=(u[1:,:7]-q[:-1,:7])/CAP
        assert np.max(np.abs(a[1:,:7]))<1.00003
        a[:,7]=np.where(u[:,7]>.02,1.,-1.)
        np.savez(CACHE/e["episode_id"]/"local.npz",q=q,action=np.clip(a,-1,1))

@torch.no_grad()
def val_metrics(agent,val):
    from common.math import two_hot_inv
    model=agent.model.eval()
    val.rng=np.random.default_rng(31)
    scores=[]
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(211)
        for _ in range(12):
            obs,a,*_=val.sample()
            z=model.encode(obs[0],None)
            pred=wrong=z
            for u in a:
                pred=model.next(pred,u,None)
                wrong=model.next(wrong,u.roll(1,0),None)
            target=model.encode(obs[-1],None)
            scores.append([float((p-target).square().mean()) for p in (pred,wrong,z)])
        end=torch.tensor(val.term_indices,device="cuda")
        idx=torch.cat([end,end-30])
        hist=torch.maximum(val.frame_start.repeat(2)[:,None],idx[:,None]-1+val.past)
        obs=pack(val.frames[hist].flatten(1,2),val.q[idx-1])
        rp=two_hot_inv(model.reward(model.encode(obs,None),val.commands[idx],None),agent.cfg).flatten().clamp(0,1)
        y=val.rewards[idx]
        brier=float(((rp[y>0]-1).square().mean()+rp[y==0].square().mean())/2)
    real,other,persist=np.mean(scores,axis=0)
    return dict(mse=real,shuffled=other,persistence=persist,balanced_reward_brier=brier,
                selection=brier+real/max(1e-12,min(other,persist)))

def train():
    RUN.mkdir(exist_ok=False)
    protocol=dict(updates=5000,seed=1,batch=256,horizon=3,inputs="two RGB history + nine measured joints",
                  actions="7 local increments capped at 0.055 rad, one shared binary finger aperture",
                  selection="among 1000,2000,3000,4000,5000 minimize validation balanced reward Brier + latent MSE/min(shuffled-action MSE,persistence MSE); fixed windows and terminal/control probes",
                  evaluation="all seven validation layouts in Isaac, 600 ticks. Test reserved for frozen final policy")
    (RUN/"protocol.json").write_text(json.dumps(protocol,indent=2))
    tr=Replay("train",256,1);val=Replay("validation",64,31)
    torch.manual_seed(1);agent=make(tr.meta,256)
    scores=[]
    for i in range(1,5001):
        met=agent.update(tr)
        if not torch.isfinite(met["total_loss"]):raise ValueError(i)
        if i%1000==0:
            s=val_metrics(agent,val);s.update(step=i,train_loss=float(met["total_loss"]))
            path=RUN/f"step_{i}.pt";agent.save(path)
            scores.append(s);print(s,flush=True)
            (RUN/"validation.json").write_text(json.dumps(scores,indent=2))
    passed=[s for s in scores if s["mse"] < min(s["shuffled"],s["persistence"])]
    best=min(passed or scores,key=lambda x:x["selection"])
    ckpt=RUN/f"step_{best['step']}.pt";agent=make(tr.meta,256);agent.load(str(ckpt))
    assert abs(val_metrics(agent,val)["selection"]-best["selection"])<1e-6
    (RUN/"selected.json").write_text(json.dumps(dict(checkpoint=ckpt.name,passed_dynamics_controls=bool(passed),sha256=hashlib.sha256(ckpt.read_bytes()).hexdigest(),**best),indent=2))

if __name__=="__main__":
    {"prepare":prepare,"train":train}[sys.argv[1]]()
