"""Closed-loop TD-MPC2 evaluation. Simulator state enters the scorer after action selection."""
import argparse
from collections import deque
from contextlib import closing
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.spatial.transform import Rotation


def scored_trial(rows, pad_center, wall_center, wall_size, cube_side, pad_size, goal_side):
    center=np.asarray([r["cube_pos_m"] for r in rows])
    rot=Rotation.from_quat(np.array([r["cube_quat_wxyz"] for r in rows])[:,[1,2,3,0]]).as_matrix()
    half=np.abs(rot).sum(axis=2)*cube_side/2
    bottom=center[:,2]-half[:,2]
    wall=np.array(wall_center)
    overlap=np.all(np.abs(center[:,:2]-wall[:2]) <= half[:,:2]+np.asarray(wall_size[:2])/2,axis=1)
    clearance=float(bottom[overlap].min()-wall_size[2]) if overlap.any() else None
    held=np.asarray([r["cube_held"] for r in rows])
    lifted=held & (center[:,2]>.10)
    far=(center[:,1]-half[:,1])>(wall[1]+wall_size[1]/2)
    # A carry needs a continuous held interval from a lifted pose through the far face.
    carrying=crossed=False
    for grip,up,over in zip(held,lifted,far):
        carrying=bool(grip and (carrying or up))
        crossed |= bool(carrying and over)
    goal_margin=goal_side/2-(np.abs(center[:,:2]-np.asarray(pad_center)[:2])+half[:,:2]).max(axis=1)
    released=min(rows[-1]["joint_pos"][-2:])>.035 and rows[-1]["hand_pos_m"][2]>center[-1,2]+.15
    settled=np.linalg.norm(center[-15:]-center[-1],axis=1).max()<.001
    placed=bool(released and settled and goal_margin[-15:].min()>=-1e-6 and
                abs(bottom[-1]-(pad_center[2]+pad_size[2]/2))<.002)
    masks=np.asarray([r["contact_substeps"] for r in rows])
    cube_hit,gripper_hit=bool((masks&1).any()),bool((masks&2).any())
    return dict(success=bool(lifted.any() and crossed and placed and clearance is not None and
                             clearance>0 and not (cube_hit or gripper_hit)),
                picked=bool(lifted.any()), carried_across=crossed, placed=placed, released=bool(released),
                cube_wall=cube_hit, gripper_wall=gripper_hit, peak_cube_height_m=float(center[:,2].max()),
                cube_start_height_m=float(center[0,2]), final_goal_margin_m=float(goal_margin[-1]),
                min_crossing_clearance_m=clearance)


def camera_pair(rgb):
    from .tdmpc2_rgb import camera_pixels
    return np.concatenate([camera_pixels(rgb[k]) for k in ("workspace","wrist")])


def run(args):
    import torch
    from isaaclab.utils.math import quat_apply_inverse
    from sim.scene import CarryScene,CUBE_SIDE,PAD_SIZE,GOAL_SIDE
    from sim.wrist_mount import LEGACY_WRIST
    from .train_pilot import CACHE,UPSTREAM,ROOT
    from .tdmpc2_rgb import make_agent,HISTORY
    import hashlib
    ckpt=args.run/"step_005000.pt"
    training=json.loads((args.run/"training_result.json").read_text())
    assert hashlib.sha256(ckpt.read_bytes()).hexdigest()==training["sha256"]
    meta=json.loads((CACHE/"manifest.json").read_text())
    cfg=json.loads((args.run/"protocol.json").read_text())
    plan=json.loads((ROOT/"outputs/task1_pilot_100/plan.json").read_text())
    _,trial=next((i,t) for i,t in enumerate(plan) if t["layout_id"]==args.layout and t["split"]=="validation")
    out=args.run/"rollouts"/args.layout
    out.mkdir(exist_ok=False,parents=True)
    agent=make_agent(UPSTREAM,meta,256,3)
    agent.load(str(ckpt))
    agent.model.eval()
    lower,upper=[torch.tensor(cfg[key]) for key in ("action_min","action_max")]
    scene=CarryScene(cube_offset_xy=trial["cube_offset_xy_m"],pad_offset_xy=trial["pad_offset_xy_m"],
                    wall_height=trial["wall_height_m"],record_contacts=True,wrist_profile=LEGACY_WRIST,workspace_profile="wide_diagonal")
    rest=scene.robot.data.default_joint_pos.clone()
    for _ in range(15): scene.step(rest)
    for _ in range(8): scene.sim.render()
    obs=scene.observe()
    rgb0=obs["rgb"]
    history=deque([camera_pair(rgb0)]*HISTORY,maxlen=HISTORY)
    # Negative control. Identical images with contradictory oracle annotations must yield the same input and plan.
    clean=torch.from_numpy(np.concatenate(history))
    poisoned=dict(rgb0,cube_pos_m=[99.]*3,cube_held=True,success=1,skill="place",contact_substeps=[31]*4)
    other=torch.from_numpy(np.concatenate([camera_pair(poisoned)]*HISTORY))
    assert torch.equal(clean,other)
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(args.seed)
        control=agent.act(clean,t0=True,eval_mode=True)
        torch.manual_seed(args.seed)
        perturbed=agent.act(other,t0=True,eval_mode=True)
    assert torch.equal(control,perturbed) and torch.isfinite(control).all()
    agent._prev_mean.zero_()
    torch.manual_seed(args.seed)
    rows=[]
    cmd=["ffmpeg","-v","error","-nostdin","-f","rawvideo","-pix_fmt","rgb24","-s","1280x480","-framerate","30","-i","pipe:0",
         "-an","-threads","2","-c:v","libx264","-crf","19","-pix_fmt","yuv420p","-movflags","+faststart",str(out/"rollout.mp4")]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as video, closing(video.stdin) as stream, (out/"trajectory.jsonl").open("w") as trace:
        for tick in range(600):
            action=agent.act(torch.from_numpy(np.concatenate(history)),t0=tick==0,eval_mode=True)
            if not torch.isfinite(action).all(): raise ValueError(f"Nonfinite action at {tick}")
            target=lower+(action+1)*.5*(upper-lower)
            scene.step(target.unsqueeze(0))
            obs=scene.observe()
            history.append(camera_pair(obs["rgb"]))
            stream.write(np.concatenate([obs["rgb"][k] for k in ("workspace","wrist")],axis=1).tobytes())
            arm=scene.robot
            hand=arm.data.body_pos_w[:,scene.hand_index]
            cube=scene.cube.data.root_pos_w
            relative=quat_apply_inverse(arm.data.body_quat_w[:,scene.hand_index],cube-hand)[0].tolist()
            held=np.linalg.norm(np.asarray(relative)-(0.,0.,.103))<=.045 and max(obs["joint_positions"][-2:])<.035
            r=dict(frame=tick,joint_target_applied=target.tolist(),joint_pos=obs["joint_positions"],
                   hand_pos_m=hand[0].tolist(),cube_pos_m=cube[0].tolist(),cube_quat_wxyz=scene.cube.data.root_quat_w[0].tolist(),
                   cube_held=bool(held),contact_substeps=scene.contact_substeps)
            trace.write(json.dumps(r)+"\n")
            rows.append(r)
    if video.returncode: raise RuntimeError("Rollout video encode failed")
    score_args=(scene.pad_center,scene.divider_center,scene.divider_size,CUBE_SIDE,PAD_SIZE,GOAL_SIDE)
    result=scored_trial(rows,*score_args)
    source=ROOT/"outputs/task1_pilot_100/episodes"/trial["episode_id"]
    expert=[json.loads(l) for l in (source/"trajectory.jsonl").read_text().splitlines()]
    expert_result=scored_trial(expert,*score_args)
    report=dict(layout=args.layout,seed=args.seed,ticks=len(rows),input="3 past/current workspace+wrist RGB pairs",
                mpc=True,annotation_perturbation_action_max_delta=float((perturbed-control).abs().max()),
                checkpoint_sha256=training["sha256"],result=result,scripted_reference=expert_result,reference_episode=trial["episode_id"])
    (out/"result.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("layout")
    parser.add_argument("--seed",type=int,required=True)
    args=parser.parse_args()
    from isaaclab.app import AppLauncher
    app=AppLauncher(headless=True,enable_cameras=True).app
    try:
        run(args)
    except Exception:
        import os,traceback
        traceback.print_exc();sys.stderr.flush();os._exit(1)
    app.close(wait_for_replicator=False,skip_cleanup=True)
