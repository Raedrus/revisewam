"""Train the fixed offline Task 1 pilot and compare latent rollouts on validation windows."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .tdmpc2_rgb import DevicePixelReplay, UPSTREAM_COMMIT, make_agent

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "outputs/task1_tdmpc2_rgb64"
UPSTREAM = ROOT / "outputs/upstream/tdmpc2-332f19e4"


@torch.no_grad()
def validation(agent, replay):
    # Reuse the same windows and augmentation seed for every checkpoint.
    replay.rng = np.random.default_rng(27)
    model = agent.model.eval()
    values = []
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(2718)
        for _ in range(8):
            obs, act, _, _, _ = replay.sample()
            z0 = model.encode(obs[0], None)
            z = z0
            for i in range(replay.horizon):
                z = model.next(z, act[i], None)
            target = model.encode(obs[-1], None)
            values.append(((z-target).square().mean().item(), (z0-target).square().mean().item(),
                           target.var(dim=0, unbiased=False).mean().item()))
    mse, persistence, variance = np.mean(values, axis=0)
    return dict(three_step_latent_mse=mse, persistence_mse=persistence, target_variance=variance,
                windows=8*replay.batch_size)


def save_model(agent, path):
    tmp = path.with_suffix(".tmp")
    agent.save(tmp)
    tmp.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--updates",type=int,default=5000)
    p.add_argument("--seed",type=int,default=1)
    args=p.parse_args()
    if args.updates<1:
        p.error("updates must be positive")
    args.out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(args.seed)
    train=DevicePixelReplay(CACHE,"train",256,3,seed=args.seed)
    val=DevicePixelReplay(CACHE,"validation",64,3)
    agent=make_agent(UPSTREAM,train.meta,train.batch_size,train.horizon)
    manifest=CACHE/"manifest.json"
    config=dict(updates=args.updates,seed=args.seed,batch=256,horizon=3,upstream_commit=UPSTREAM_COMMIT,
                device=torch.cuda.get_device_name(),source_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                train_episodes=len(train.entries),validation_episodes=len(val.entries),
                action_min=train.meta["train_action_min"],action_max=train.meta["train_action_max"],
                reward=train.meta["reward"],terminal=train.meta["terminated"],
                checkpoint_rule="Use the final fixed-budget checkpoint for Isaac evaluation",
                rollout_protocol="One trial per unique validation layout, seed 101 onward, 600 control ticks, upstream MPPI. Test partition reserved.")
    (args.out/"protocol.json").write_text(json.dumps(config,indent=2)+"\n")
    start=perf_counter()
    with (args.out/"metrics.jsonl").open("w",buffering=1) as log:
        print(json.dumps(dict(step=0,validation=validation(agent,val))),file=log)
        accum={}
        for step in range(1,args.updates+1):
            metrics=agent.update(train)
            for k,v in metrics.items():
                accum[k]=accum.get(k,0.)+v
            if step%100==0 or step==args.updates:
                length=step%100 or 100
                means={k:float(v/length) for k,v in accum.items()}
                if not all(np.isfinite(v) for v in means.values()):
                    raise RuntimeError(f"Nonfinite metric at {step}: {means}")
                row=dict(step=step,train=means,elapsed_s=perf_counter()-start)
                accum={}
                if step%1000==0 or step==args.updates:
                    row["validation"]=validation(agent,val)
                    save_model(agent,args.out/f"step_{step:06d}.pt")
                    print(step,means["total_loss"],row["validation"],flush=True)
                print(json.dumps(row),file=log)
    final=args.out/f"step_{args.updates:06d}.pt"
    torch.save(dict(step=args.updates,optimizer=agent.optim.state_dict(),policy_optimizer=agent.pi_optim.state_dict(),
                    scale=agent.scale.state_dict(),gpu_rng=torch.cuda.get_rng_state(),torch_rng=torch.get_rng_state(),
                    sampler_rng=train.rng.bit_generator.state),args.out/"optimizer_final.pt")
    restored=make_agent(UPSTREAM,train.meta,256,3)
    restored.load(str(final))
    repeat=validation(restored,val)
    if repeat != row["validation"]:
        raise RuntimeError(f"Reload changed validation: {repeat} vs {row['validation']}")
    report=dict(updates=args.updates,checkpoint=final.name,sha256=hashlib.sha256(final.read_bytes()).hexdigest(),
                elapsed_s=perf_counter()-start,restored_validation=repeat,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
    (args.out/"training_result.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
