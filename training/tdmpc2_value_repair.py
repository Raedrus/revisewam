"""Camera-conditioned action prior and observed-endpoint value calibration."""
import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .tdmpc2_matched_replay import ARCHIVE, ARCHIVE_RGB, OUT as SOURCE, read, write
from .tdmpc2_train import DELTA_LIMIT, ROOT, upstream_agent

OUT = SOURCE.parent / "value-repair-v1"
BASE = SOURCE / "matched/final.pt"
PHASES = ("Start", "Approach", "Descend", "Grasp", "Lift")
KNOTS = (2, 12, 10, 4, 12)
SCALE = torch.tensor([3.] * 7 + [.04] * 2)


def setup():
    out = OUT/"protocol.json"
    rng = random.Random(173801)
    data = {}
    for split,n in [("pilot",4),("test",10)]:
        data[split] = [
            dict(layout_id=f"{split}_{i:02}",cube_offset_xy_m=[rng.uniform(-.03,.03) for _ in range(2)],
                 pad_offset_xy_m=[rng.uniform(-.03,.03) for _ in range(2)],wall_height_m=rng.uniform(.08,.14))
            for i in range(1,n+1)
        ]
    spec = dict(layouts=data,ticks=420,seed=173801,model_observation=["RGB","measured joints"],
                score="90 consecutive ticks of unsupported hold")
    if out.exists():
        assert spec == read(out)
    else:
        write(out,spec)
    return spec


def trace(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def path_data():
    entries = read(ARCHIVE/"index.json")
    samples = []
    for e in entries:
        if e["cohort"] != "demonstration" or e["split"] == "test":
            continue
        path = ARCHIVE/e["path"]
        rows = trace(path/"trajectory.jsonl")
        phase = {p["name"]:p for p in read(path/"episode.json")["phases"]}
        command = np.asarray([r["joint_target_applied"] for r in rows])
        knots,durations = [],[]
        for name,count in zip(PHASES,KNOTS):
            a,b = (phase[name][key] for key in ("first_frame","last_frame"))
            query = np.linspace(a,b,count)
            knots.extend(np.stack([np.interp(query,np.arange(a,b+1),column) for column in command[a:b+1].T],1))
            durations.append(b-a+1)
        pix = np.load(ARCHIVE_RGB/e["episode_id"]/"rgb.npy",mmap_mode="r")[0,:3,8:56].copy()
        samples.append((e["split"],e["layout_id"],pix,np.r_[np.asarray(knots).ravel(),durations]))
    return samples


def train_path():
    setup()
    rows = path_data()
    train = np.array([row[0] == "train" for row in rows])
    x = np.stack([row[2] for row in rows]).reshape(len(rows),-1).astype(np.float64) / 255
    y = np.stack([row[3] for row in rows])
    mean_rgb = x[train].mean(0)
    mean_path = y[train].mean(0)
    x = x - mean_rgb
    support = x[train]
    feature_scale = float((support**2).sum(1).mean())
    gram = support @ support.T / feature_scale
    coeff = np.linalg.solve(gram + .01*np.eye(len(support)), y[train]-mean_path)
    projection = support.T @ coeff / feature_scale
    prediction = x @ projection + mean_path
    commands = 9*sum(KNOTS)
    validation_rmse = float(np.sqrt(((prediction[~train,:commands]-y[~train,:commands])**2).mean()))
    torch.save(dict(projection=torch.from_numpy(projection.astype("float32")),
                    mean_rgb=torch.from_numpy(mean_rgb.astype("float32")),
                    mean_path=torch.from_numpy(mean_path.astype("float32")),
                    train_layouts=[row[1] for row in rows if row[0]=="train"],
                    validation_layouts=[row[1] for row in rows if row[0]=="validation"],
                    validation_knot_rmse=validation_rmse),OUT/"trajectory-ridge.pt")
    print("RGB-to-joint-knot validation RMSE:",validation_rmse,flush=True)


class BiasCorrection(nn.Module):
    def __init__(self):
        super().__init__()
        # The policy sees an encoded start, the proposed commands, and the imagined score.
        self.model = nn.Sequential(nn.Linear(512+27+1,192),nn.LayerNorm(192),nn.SiLU(),
                                   nn.Linear(192,96),nn.SiLU(),nn.Linear(96,1))

    def forward(self,z,u,q):
        return self.model(torch.cat((8*z,u.flatten(1),q[:,None]/40),1))[:,0]


def load_base():
    agent,_ = upstream_agent(1,64,1,548)
    agent.load(str(BASE))
    agent.model.eval()
    return agent


def pack(rgb,q):
    from tensordict import TensorDict
    return TensorDict({"rgb":rgb,"joints":q/SCALE.to(q.device)},q.shape[:-1])


def score(agent,z,commands):
    """Value at the imagined three-command endpoint using the terminal actor mean."""
    from common.math import two_hot_inv

    phat = z
    rewards = torch.zeros(len(z),device=z.device)
    for i in range(3):
        a = commands[:,i]
        rewards += agent.discount**i*two_hot_inv(agent.model.reward(phat,a,None),agent.cfg).reshape(-1)
        phat = agent.model.next(phat,a,None)
    return rewards, terminal(agent,phat)


def terminal(agent,z):
    _,info = agent.model.pi(z,None)
    return agent.discount**3 * agent.model.Q(z,info["mean"],None,return_type="avg").reshape(-1)


def training_windows():
    def windows(rgb,q,c):
        i = np.arange(0,len(q)-3,6)
        t0 = np.maximum(0,i[:,None]+[-2,-1,0])
        t3 = t0*0 + i[:,None]+[1,2,3]
        j = i[:,None]+[1,2,3]
        a = np.concatenate(((c[j,:7]-q[j-1,:7])/DELTA_LIMIT,c[j,7:]/.02-1),axis=-1)
        return (rgb[t0].reshape(-1,18,64,64),q[i],a,rgb[t3].reshape(-1,18,64,64),q[i+3])

    for e in read(SOURCE/"experiment.json")["collect"]:
        for branch in ("nominal","early_close","miss","frozen_planner"):
            d = SOURCE/"collect"/e["layout_id"]/branch
            rows = trace(d/"trace.jsonl")
            q,c = [np.array([r[k] for r in rows],np.float32) for k in ("joint_pos","joint_target_applied")]
            yield e["layout_id"], windows(np.load(d/"rgb.npy"),q,c)


def train_correction():
    torch.manual_seed(1314)
    torch.set_num_threads(1)
    setup()
    agent = load_base()
    feature_groups = []
    rows = list(training_windows())
    layouts = sorted(set(k for k,_ in rows))
    valid = set(layouts[::4])
    with torch.no_grad():
        for i,(label,cols) in enumerate(rows):
            r0,q0,a,r3,q3 = [torch.from_numpy(x).cuda() for x in cols]
            torch.manual_seed(20+i//4)
            z0 = agent.model.encode(pack(r0,q0),None)
            _, imagined = score(agent,z0,a)
            torch.manual_seed(20+i//4)
            real = terminal(agent,agent.model.encode(pack(r3,q3),None))
            feature_groups.append((z0,a,imagined,real,label not in valid))
    z,u,q,y = [torch.cat([r[i] for r in feature_groups]) for i in range(4)]
    training = torch.tensor([r[4] for r in feature_groups],device="cuda").repeat_interleave(len(feature_groups[0][0]))
    ti = torch.where(training)[0]
    calibration = []
    with torch.no_grad():
        for i,label in enumerate(layouts):
            with np.load(OUT/"calibration"/label/"pairs.npz") as example:
                rgb0 = torch.from_numpy(example["root_rgb"]).cuda()
                joints0 = torch.from_numpy(example["root_q"]).cuda()
                rgb3 = torch.from_numpy(example["endpoint_rgb"]).cuda()
                joints3 = torch.from_numpy(example["endpoint_q"]).cuda()
                actions = torch.from_numpy(example["commands"]).cuda()
            for replica in range(8):
                seed = 5719+8*i+replica
                torch.manual_seed(seed)
                start = agent.model.encode(pack(rgb0[None],joints0[None]),None).expand(4,-1)
                _, predicted = score(agent,start,actions)
                # Apply the same camera translation in all four endpoint observations.
                torch.manual_seed(seed)
                rng = torch.cuda.get_rng_state()
                end = []
                for r,j in zip(rgb3,joints3):
                    torch.cuda.set_rng_state(rng)
                    end.append(agent.model.encode(pack(r[None],j[None]),None))
                observed = terminal(agent,torch.cat(end))
                calibration.append((start,actions,predicted,observed,label not in valid))
    zz,uu,qq,yy = [torch.stack([r[i] for r in calibration]) for i in range(4)]
    group_train = torch.tensor([r[4] for r in calibration],device="cuda")
    group_ix = torch.where(group_train)[0]
    model = BiasCorrection().cuda()
    optim = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.02)
    best = None
    for step in range(1400):
        ix = ti[torch.randint(len(ti),(128,),device="cuda")]
        bias = model(z[ix],u[ix],q[ix])
        gi = group_ix[torch.randint(len(group_ix),(32,),device="cuda")]
        calibrated = qq[gi]+model(zz[gi].flatten(0,1),uu[gi].flatten(0,1),qq[gi].flatten()).reshape(-1,4)
        observed = yy[gi]
        delta = calibrated[:,1:]-calibrated[:,:1]
        true_delta = observed[:,1:]-observed[:,:1]
        preference = F.relu(delta+.10).mean()
        loss = (.5*F.smooth_l1_loss(q[ix]+bias,y[ix]) + F.smooth_l1_loss(calibrated,observed)
                + F.smooth_l1_loss(delta,true_delta) + .3*preference)
        optim.zero_grad()
        loss.backward()
        optim.step()
        if step%50==49:
            with torch.no_grad():
                vi = ~training
                error = (q[vi]+model(z[vi],u[vi],q[vi])-y[vi]).abs().mean().item()
                raw = (q[vi]-y[vi]).abs().mean().item()
                g = ~group_train
                high = qq[g]+model(zz[g].flatten(0,1),uu[g].flatten(0,1),qq[g].flatten()).reshape(-1,4)
                endpoint_mae = (high-yy[g]).abs().mean().item()
                raw_endpoint_mae = (qq[g]-yy[g]).abs().mean().item()
                violations = int((high[:,1:]>high[:,:1]).sum())
            key = endpoint_mae+.003*violations
            if best is None or key < best:
                best = key
                torch.save(dict(model=model.state_dict(),validation_mae=error,uncorrected_mae=raw,
                                validation_reset_mae=endpoint_mae,raw_validation_reset_mae=raw_endpoint_mae,
                                validation_reset_wrong_order=violations,
                                validation_layouts=sorted(valid),step=step+1,
                                base_sha256=hashlib.sha256(BASE.read_bytes()).hexdigest()),OUT/"correction-paired.pt")
            if step%250==249:
                print("paired value",step+1,error,raw,endpoint_mae,raw_endpoint_mae,violations,best,flush=True)


class Policy:
    def __init__(self, mode):
        self.mode = mode
        if mode in ("prior","corrected","unadjusted"):
            fit = torch.load(OUT/"trajectory-ridge.pt",weights_only=True)
            self.projection = fit["projection"].cuda()
            self.mean_rgb = fit["mean_rgb"].cuda()
            self.mean_path = fit["mean_path"].cuda()
        self.ticks = 0
        self.history = deque(maxlen=3)
        self.prior = None
        self.bias = torch.zeros(7,device="cuda")
        self.agent = load_base() if mode in ("corrected","unadjusted","native","value_only") else None
        self.correction = None
        if mode in ("corrected","value_only"):
            fix = torch.load(OUT/"correction-paired.pt",weights_only=True)
            self.correction = BiasCorrection().cuda()
            self.correction.load_state_dict(fix["model"])
            self.correction.eval()
        if mode=="value_only":
            native = self.agent._estimate_value

            def corrected_value(z,actions,task):
                raw = native(z,actions,task)
                with torch.random.fork_rng(devices=[z.device.index]):
                    _,imagined = score(self.agent,z,actions.permute(1,0,2))
                correction = self.correction(z,actions.permute(1,0,2),imagined)
                return raw+correction[:,None]

            self.agent._estimate_value = corrected_value
        self.diagnostics = {}
        self.offsets = torch.cat((torch.zeros((1,7),device="cuda"),
                                  .006*torch.eye(7,device="cuda"),-.006*torch.eye(7,device="cuda")))

    def generate_path(self,rgb):
        raw = rgb[:3,8:56].flatten().float()/255
        out = ((raw-self.mean_rgb) @ self.projection + self.mean_path).cpu().numpy()
        knots = out[:-len(PHASES)].reshape(sum(KNOTS),9)
        phase_ticks = np.rint(out[-len(PHASES):]).astype(int).clip(5,130)
        result = []
        start = 0
        for k,length in zip(KNOTS,phase_ticks):
            x = np.arange(k)
            idx = np.linspace(0,k-1,length)
            result.extend(np.stack([np.interp(idx,x,col) for col in knots[start:start+k].T],1))
            start += k
        return torch.tensor(np.array(result),dtype=torch.float32,device="cuda")

    @torch.no_grad()
    def act(self,rgb,q):
        rgb = torch.as_tensor(rgb,device="cuda")
        measured = torch.as_tensor(q,device="cuda")
        if not self.history:
            self.history.extend([rgb,rgb])
        self.history.append(rgb)
        obs = pack(torch.cat(list(self.history)),measured)
        if self.mode in ("native","value_only"):
            a = self.agent.act(obs,t0=self.ticks==0,eval_mode=True).cuda()
            self.ticks += 1
            return torch.cat((measured[:7]+DELTA_LIMIT*a[:7],.02*(1+a[7:]))).cpu()
        if self.prior is None:
            self.prior = self.generate_path(rgb)
        t = torch.arange(self.ticks,self.ticks+3,device="cuda").clamp(max=len(self.prior)-1)
        ref = self.prior[t]
        self.ticks += 1
        # One shared finger command learned from the demonstration, as in the recorded controller.
        fingers = ref[:,7:].mean(1,keepdim=True).clamp(0,.04).expand(-1,2)
        if self.mode=="prior":
            return torch.cat((ref[0,:7],fingers[0])).cpu()
        option = .80*self.bias + self.offsets
        arm = ref[None,:,:7]+option[:,None,:]*torch.tensor([.25,.5,1.],device="cuda")[None,:,None]
        prior_state = measured[None,:7].expand(len(arm),-1)
        proposed = []
        for i in range(3):
            a = ((arm[:,i]-prior_state)/DELTA_LIMIT).clamp(-1,1)
            proposed.append(torch.cat((a,(fingers[i]/.02-1).expand(len(arm),-1)),1))
            # Short-step nominal response only converts absolute targets to the planner action units.
            prior_state = prior_state + .22*DELTA_LIMIT*a
        actions = torch.stack(proposed,1)
        z0 = self.agent.model.encode(obs.unsqueeze(0),None).expand(len(arm),-1)
        reward,value = score(self.agent,z0,actions)
        adjustment = self.correction(z0,actions,value) if self.correction is not None else torch.zeros_like(value)
        rank = reward+value+adjustment-0.12*(option/.006).square().sum(1)
        i = int(rank.argmax())
        self.bias = option[i]
        self.diagnostics = dict(candidate=i,mode=self.mode,value=float(value[i]),adjustment=float(adjustment[i]),
                                behavior_offset_max_rad=float(self.bias.abs().max()))
        return torch.cat((measured[:7]+DELTA_LIMIT*actions[i,0,:7],fingers[0])).cpu()


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("command",choices=["train-path","train-correction"])
    args=parser.parse_args()
    if args.command=="train-path":
        train_path()
    else:
        train_correction()
