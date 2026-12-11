"""Matched offline and Isaac offline-to-online TD-MPC2 pickup experiment."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/"outputs/grasp_round3"
OUT = ROOT/"outputs/grasp_online_round4"
ARCHIVE = BASE/"data"
ROUNDS, UPDATES, BATCH = 12, 720, 128
HOME, NEAR = 240, 120
TRAIN_SEED = 294031


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(obj, indent=2)+"\n")
    os.replace(temp, path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def initial_checkpoint():
    selected = read(BASE/"eval/native_selection.json")
    ck = BASE/"native/paired_pickup"/f"step_{selected['selected_step']}.pt"
    assert sha(ck) == selected["checkpoint_sha256"]
    return ck


def protocol():
    from .confirmation_layouts import confirmation_layouts
    from .grasp_eval import geometry
    old = read(ROOT/"outputs/task1_rig2/plan.json")
    old_by_id = {e["episode_id"]:e for e in old}
    pool = read(ARCHIVE/"plan.json")
    rng = random.Random(TRAIN_SEED)
    rng.shuffle(pool)
    layouts = []
    for i,entry in enumerate(pool[:2*ROUNDS]):
        cfg = old_by_id[entry["episode"]]
        assert cfg["split"]=="train" and entry["layout"]==cfg["layout_id"]
        layouts.append({k:cfg[k] for k in ("layout_id","cube_offset_xy_m","pad_offset_xy_m","wall_height_m")} |
                       dict(round=i//2+1, train_seed=130101+i*2,
                            near_offset_m=[rng.uniform(-.014,.014),rng.uniform(-.014,.014),rng.uniform(.13,.15)]))
    occupied = {geometry(e) for e in old+confirmation_layouts()}
    for panel in read(BASE/"eval/protocol.json")["layouts"].values():
        occupied.update(geometry(e) for e in panel)
    test=[]
    rng=random.Random(35042917)
    for i in range(16):
        layout=dict(layout_id=f"final_{i+1:02}",cube_offset_xy_m=[rng.uniform(-.03,.03) for _ in range(2)],
                    pad_offset_xy_m=[rng.uniform(-.03,.03) for _ in range(2)],wall_height_m=rng.uniform(.08,.14))
        assert geometry(layout) not in occupied
        occupied.add(geometry(layout))
        test.append(layout)
    p=dict(base_sha256=sha(initial_checkpoint()),recorded_index_sha256=sha(ARCHIVE/"index.json"),
           rounds=ROUNDS,updates_per_round=UPDATES,batch=BATCH,seed=TRAIN_SEED,lr_factor=.6,
           native_updates=ROUNDS*UPDATES,aux_Q_updates=ROUNDS*UPDATES//2,home_train_ticks=HOME,near_train_ticks=NEAR,
           online_mix="64 archive windows and 64 native rollout windows drawn uniformly by episode from all experience so far",
           offline_mix="128 archive windows",training_layouts=layouts,final_layouts=test,
           freeze="use last checkpoint in both arms, no validation-based selection",evaluation="300 ticks from normal reset, 15-tick sustained physical pickup, final_01 video regardless of outcome",
           cameras=["front_oblique","symmetric_v2"],train_ends="finite rollout ends as in the matched archive, no bootstrap at final tick")
    path=OUT/"protocol.json"
    if path.exists():assert read(path)==p
    else:write(path,p)


def feedback(scene, q):
    from isaaclab.utils.math import quat_apply_inverse
    hand=scene.robot.data.body_pos_w[:,scene.hand_index]
    rot=scene.robot.data.body_quat_w[:,scene.hand_index]
    cube=scene.cube.data.root_pos_w
    rel=quat_apply_inverse(rot,cube-hand)[0].cpu().numpy()
    held=bool(np.linalg.norm(rel-[0.,0.,.103])<=.045 and max(q[-2:])<.035)
    return dict(hand_pos_m=hand[0].tolist(),hand_quat_wxyz=rot[0].tolist(),cube_pos_m=cube[0].tolist(),
                outcome_height=float(cube[0,2]),outcome_held=held)


def collect(index, ck):
    import torch
    from .eval_pilot import camera_pair
    from .grasp_native import NativePolicy, rewards
    from .round2 import decode,pack
    from .rerender_pilot import apply_rig
    from sim.record import joint_target
    from sim.scene import CarryScene, CUBE_START
    item=read(OUT/"protocol.json")["training_layouts"][index]
    scene=CarryScene(**dict(cube_offset_xy=item["cube_offset_xy_m"],pad_offset_xy=item["pad_offset_xy_m"],
                           wall_height=item["wall_height_m"],record_contacts=True,workspace_profile="front_oblique",wrist_profile="symmetric_v2"))
    apply_rig(scene)
    policy=NativePolicy(ck)
    loaded_hash=sha(ck)
    for ep,(mode,ticks) in enumerate((("home",HOME),("near",NEAR))):
        path=OUT/"experience"/f"{index:02}_{mode}.npz"
        if path.exists():
            with np.load(path) as f:assert f["checkpoint"].item()==loaded_hash
            continue
        scene.reset()
        for _ in range(15):scene.step(scene.robot.data.default_joint_pos,render=False)
        if mode=="near":
            # Training-only initial-state curriculum. The replay starts AFTER positioning.
            dx,dy,z=item["near_offset_m"]
            x=CUBE_START[0]+item["cube_offset_xy_m"][0]+dx
            y=CUBE_START[1]+item["cube_offset_xy_m"][1]+dy
            for zz in (.25,z):
                pos=torch.tensor([x,y,zz])
                for _ in range(170):
                    scene.step(joint_target(scene,pos,.04),render=False)
                    hand=scene.robot.data.body_pos_w[0,scene.hand_index]
                    if torch.linalg.vector_norm(hand-pos)<.002 and abs(scene.robot.data.body_quat_w[0,scene.hand_index,1])>.9997:
                        break
                else:raise RuntimeError("Training reset did not reach requested pose")
        for _ in range(8):scene.sim.render()
        obs=scene.observe()
        rig=scene.cameras["workspace"].data
        np.testing.assert_allclose(rig.pos_w[0].tolist(),[.9791,-.2817,.4915],atol=1e-5)
        np.testing.assert_allclose(float(rig.intrinsic_matrices[0,0,0]),515.55554,atol=.001)
        seed=item["train_seed"]+ep
        torch.manual_seed(seed)
        history=deque(maxlen=3)
        images=[]; joints=[]; actions=[]; truth=[]
        with torch.no_grad():
            for t in range(ticks+1):
                image=camera_pair(obs["rgb"])
                q=torch.tensor(obs["joint_positions"],dtype=torch.float32)
                if t==0:history.extend([image,image])
                history.append(image)
                images.append(image); joints.append(q.numpy())
                truth.append(feedback(scene,q.numpy()))
                if t==ticks:break
                # This is the entire decision interface. No reward, labels, reset target or future rows.
                decision_input=pack(torch.from_numpy(np.concatenate(history)),q)
                act=policy.agent.act(decision_input,t0=t==0,eval_mode=False)
                target=decode(act,q)
                applied=torch.cat(((target[:7]-q[:7])/.055, torch.tensor([1. if target[7]>.02 else -1.])))
                assert torch.isfinite(applied).all() and applied.abs().max()<1.00004
                actions.append(applied.clamp(-1,1).numpy())
                scene.step(target[None],render=False)
                obs=scene.observe()
        labels={k:np.asarray([row[k] for row in truth]) for k in truth[0]}
        actual_rewards=rewards(labels)
        tmp=path.with_suffix(".writing.npz")
        np.savez_compressed(tmp,rgb=np.stack(images),q=np.stack(joints),actions=np.stack(actions),reward=actual_rewards,
                            **labels,seed=seed,reset=mode,split="train",layout=item["layout_id"],checkpoint=loaded_hash)
        os.replace(tmp,path)
        print(path.name,float(sum(actual_rewards)),flush=True)


class OnlineReplay:
    """Materialize all episodes collected so far, with causal history and episode-bounded windows."""
    def __init__(self, paths, batch, seed):
        import torch
        self.rng=np.random.default_rng(seed)
        self.batch=batch
        data={k:[] for k in ("rgb","q","a","r","terminal","mc")}
        starts=[]; counts=[]; offset=0
        for path in paths:
            with np.load(path) as f:
                assert f["split"].item()=="train"
                rgb=f["rgb"];n=len(rgb);r=f["reward"]
                assert len(r)==n-1 and f["actions"].shape==(n-1,8)
                data["rgb"].append(rgb);data["q"].append(f["q"])
                data["a"].append(np.concatenate([np.zeros((1,8),np.float32),f["actions"]]))
                data["r"].append(np.r_[np.float32(0),r])
                mc=np.zeros(n,np.float32)
                for j in range(n-1,0,-1):
                    mc[j]=r[j-1]+(.9908759124*mc[j+1] if j<n-1 else 0.)
                data["mc"].append(mc)
                terminal=np.zeros(n,np.float32)
                terminal[-1]=1
                data["terminal"].append(terminal)
                starts.append(offset);counts.append(n-3);offset+=n
        self.t={k:torch.as_tensor(np.concatenate(v),device="cuda") for k,v in data.items()}
        self.starts=np.array(starts);self.counts=np.array(counts)
        self.time=torch.arange(4,device="cuda")[:,None]
        self.past=torch.arange(-2,1,device="cuda")
    def get(self):
        import torch
        from .round2 import pack
        k=self.rng.integers(len(self.starts),size=self.batch)
        starts=torch.as_tensor(self.starts[k],device="cuda")
        ix=self.time+starts+torch.as_tensor(self.rng.integers(self.counts[k]),device="cuda")
        hist=torch.maximum(ix[:,:,None]+self.past,starts[None,:,None])
        obs=pack(self.t["rgb"][hist].flatten(2,3),self.t["q"][ix])
        ix=ix[1:]
        return obs,self.t["a"][ix],self.t["r"][ix,None],self.t["terminal"][ix,None],self.t["mc"][ix,None]


class Mixed:
    def __init__(self,previous,fresh):
        self.previous=previous
        self.fresh=fresh
    def get(self):
        import torch
        return tuple(torch.cat(pair,dim=1) for pair in zip(self.previous.get(),self.fresh.get()))
    def sample(self):
        obs,a,r,end,_=self.get()
        return obs,a,r,end,None


def child(command, log):
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open("a") as f:
        subprocess.run([sys.executable,"-u","-m","training.online_pickup",*command],stdout=f,stderr=subprocess.STDOUT,check=True,timeout=1200)


def train(arm):
    import torch
    from .grasp_native import MatchedReplay, auxiliary
    from .round2 import CACHE,make
    online=arm=="online"
    protocol_data=read(OUT/"protocol.json")
    assert sha(initial_checkpoint())==protocol_data["base_sha256"] and sha(ARCHIVE/"index.json")==protocol_data["recorded_index_sha256"]
    run=OUT/arm;run.mkdir(parents=True,exist_ok=True)
    paths=[ARCHIVE/r["path"] for r in read(ARCHIVE/"index.json")]
    torch.manual_seed(TRAIN_SEED)
    replay=MatchedReplay(paths,BATCH//2 if online else BATCH,TRAIN_SEED)
    agent=make(read(CACHE/"manifest.json"),BATCH)
    agent.load(str(initial_checkpoint()))
    for group in agent.optim.param_groups+agent.pi_optim.param_groups:group["lr"]*=.6
    ck=initial_checkpoint()
    for r in range(1,ROUNDS+1):
        # Recover model, optimizers and replay RNG on an interrupted round.
        receipt=run/f"round_{r:02}.json"
        ckout=run/f"step_{r*UPDATES:05}.pt"
        if receipt.exists():
            assert sha(ckout)==read(receipt)["sha256"]
            ck=ckout
            if r<ROUNDS and not (run/f"round_{r+1:02}.json").exists():
                state=torch.load(run/"resume.pt",weights_only=False)
                assert state["round"]==r
                agent.load(str(ck))
                agent.optim.load_state_dict(state["optim"]);agent.pi_optim.load_state_dict(state["pi_optim"])
                agent.scale.load_state_dict(state["scale"])
                replay.rng.bit_generator.state=state["replay_rng"]
            continue
        if online:
            def collect_one(i):
                child(["collect",str(i),str(ck)],OUT/"logs"/f"collect_{i:02}.log")
            with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(collect_one,[2*r-2,2*r-1]))
            fresh_paths=[OUT/"experience"/f"{i:02}_{mode}.npz" for i in range(2*r) for mode in ("home","near")]
            mixed=Mixed(replay,OnlineReplay(fresh_paths,BATCH//2,TRAIN_SEED+r))
        else:mixed=replay
        torch.manual_seed(TRAIN_SEED+r)
        for i in range(1,UPDATES+1):
            loss=agent.update(mixed)["total_loss"]
            if not torch.isfinite(loss):raise RuntimeError(f"Nonfinite loss at {r}:{i}")
            if i%2==0:
                aux=auxiliary(agent,mixed)
                if not np.isfinite(aux).all():raise RuntimeError(f"Nonfinite auxiliary loss at {r}:{i}")
        tmp=ckout.with_suffix(".partial")
        agent.save(tmp);os.replace(tmp,ckout)
        state=dict(round=r,optim=agent.optim.state_dict(),pi_optim=agent.pi_optim.state_dict(),
                   scale=agent.scale.state_dict(),replay_rng=replay.rng.bit_generator.state)
        torch.save(state,run/"resume.partial");os.replace(run/"resume.partial",run/"resume.pt")
        info=dict(round=r,native_updates=r*UPDATES,extra_critic_updates=r*UPDATES//2,
                  new_transitions=720*r if online else 0,collection_policy_sha256=sha(ck) if online else None,
                  sha256=sha(ckout),last_loss=float(loss))
        write(receipt,info);print(info,flush=True);ck=ckout
        if online:del mixed


def evaluate_one(arm, i):
    from types import SimpleNamespace
    from unittest.mock import patch
    from . import grasp_eval as ev
    frozen=read(OUT/"frozen.json")
    ck=OUT/arm/f"step_{ROUNDS*UPDATES:05}.pt"
    assert sha(ck)==frozen[arm]
    args=SimpleNamespace(run=arm,mode="native",split="final",checkpoint=ck)
    cfg=read(OUT/"protocol.json")["final_layouts"][i]
    with patch.object(ev,"OUT",OUT/"evaluation"):
        ev.run_one(args,cfg,frozen)


def evaluate():
    from . import grasp_eval as ev
    freeze={a:sha(OUT/a/f"step_{ROUNDS*UPDATES:05}.pt") for a in ("online","offline")}
    freeze["protocol"]=sha(OUT/"protocol.json")
    freeze["sources"]={str(p):sha(p) for p in (Path(__file__),Path(ev.__file__),ROOT/"training/grasp_native.py",ROOT/"training/round2.py",ROOT/"sim/scene.py",ROOT/"sim/cameras.py",ROOT/"sim/workspace_mount.py",ROOT/"sim/wrist_mount.py")}
    assert all(read(OUT/a/f"round_{ROUNDS:02}.json")["sha256"]==freeze[a] for a in ("online","offline"))
    frozen=OUT/"frozen.json"
    if frozen.exists():assert read(frozen)==freeze
    else:write(frozen,freeze)
    def one(job):
        arm,i=job
        folder=OUT/"evaluation"/arm/"native/final"/f"final_{i+1:02}"
        if not (folder/"result.json").is_file():
            child(["eval_one",arm,str(i)],OUT/"logs"/f"eval_{arm}_{i+1:02}.log")
        rows=[json.loads(l) for l in (folder/"trajectory.jsonl").open()]
        result=read(folder/"result.json")
        assert len(rows)==300 and result["freeze"]==freeze and not result["reference_prefix"] and ev.score(rows)==result["score"]
        assert result["layout"]==folder.name
        ev.check_video(folder/"video.mp4")
        if i==0:
            assert result["annotation_invariance"]["max_abs_joint_target_change"]==0.
        return dict(arm=arm,i=i,**result["score"],min_gap=min(r["relative_error_m"] for r in rows),closed_ticks=sum(r["joint_target"][7]<.02 for r in rows))
    jobs=[(arm,i) for i in range(16) for arm in ("online","offline")]
    with ThreadPoolExecutor(max_workers=2) as pool:rows=list(pool.map(one,jobs))
    summary={}
    for arm in ("offline","online"):
        group=[x for x in rows if x["arm"]==arm]
        summary[arm]={k:sum(x[k] for x in group) for k in ("picked","retained_at_end","cube_wall","gripper_wall")}
        summary[arm]["median_closest_grasp_center_cm"]=float(100*np.median([x["min_gap"] for x in group]))
    write(OUT/"results.json",dict(summary=summary,individual=rows))
    print(summary,flush=True)


if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd in ("collect","eval_one"):
        from isaaclab.app import AppLauncher
        app=AppLauncher(headless=True,enable_cameras=True).app
        try:
            if cmd=="collect":collect(int(sys.argv[2]),Path(sys.argv[3]))
            else:evaluate_one(sys.argv[2],int(sys.argv[3]))
        except BaseException:
            import traceback
            traceback.print_exc();sys.stderr.flush();os._exit(1)
        app.close(wait_for_replicator=False,skip_cleanup=True)
    elif cmd=="protocol":
        for sub in ("logs","experience"): (OUT/sub).mkdir(parents=True,exist_ok=True)
        protocol()
    elif cmd=="train":train(sys.argv[2])
    elif cmd=="evaluate":evaluate()
