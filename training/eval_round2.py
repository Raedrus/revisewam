"""Closed-loop native MPC and behavior-prior ablation on the revised task cameras."""
import argparse,hashlib,json,os,sys,traceback,subprocess
from collections import deque
from contextlib import closing
from pathlib import Path
import numpy as np


def run(args):
    import torch
    from isaaclab.utils.math import quat_apply_inverse
    from sim.scene import CarryScene,CUBE_SIDE,PAD_SIZE,GOAL_SIDE
    from .eval_pilot import camera_pair,scored_trial
    from .round2 import CACHE,DATA,RUN,CAP,pack,decode,make
    from .rerender_pilot import apply_rig
    from .motion_prior import Prior
    selected=json.loads((RUN/"selected.json").read_text())
    trials=json.loads((DATA/"plan.json").read_text())
    if args.fold=="confirmation":
        from .confirmation_layouts import confirmation_layouts
        trials=confirmation_layouts()
    trial=next(t for t in trials if t["layout_id"]==args.layout)
    assert trial["split"]==args.fold
    out=RUN/args.mode/args.fold/args.layout
    out.mkdir(parents=True,exist_ok=True)
    meta=json.loads((CACHE/"manifest.json").read_text())
    agent=make(meta,256)
    checkpoint=RUN/selected["checkpoint"]
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==selected["sha256"]
    agent.load(str(checkpoint));agent.model.eval()
    native_score=agent._estimate_value
    def physical_score(z,actions,task):
        applied=actions.clone()
        applied[:,:,7]=torch.where(applied[:,:,7]>=0,1.,-1.)
        return native_score(z,applied,task)
    agent._estimate_value=physical_score
    scene=CarryScene(cube_offset_xy=trial["cube_offset_xy_m"],pad_offset_xy=trial["pad_offset_xy_m"],
                     wall_height=trial["wall_height_m"],record_contacts=True)
    apply_rig(scene)
    for _ in range(15):scene.step(scene.robot.data.default_joint_pos)
    for _ in range(8):scene.sim.render()
    obs=scene.observe()
    hist=deque([camera_pair(obs["rgb"])]*3,maxlen=3)
    prior=Prior(RUN/"prior.npz",obs["rgb"]["workspace"]) if args.mode!="native" else None
    rows=[];deltas=[]
    torch.manual_seed(args.seed)
    cmd=["ffmpeg","-v","error","-y","-nostdin","-f","rawvideo","-pix_fmt","rgb24","-s","1280x480","-framerate","30","-i","pipe:0","-an","-threads","2","-c:v","libx264","-pix_fmt","yuv420p",str(out/"video.mp4")]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as video,closing(video.stdin) as stream,torch.no_grad():
        for t in range(600):
            q=torch.tensor(obs["joint_positions"]); image=torch.from_numpy(np.concatenate(hist))
            inp=pack(image,q)
            if prior is None:
                act=agent.act(inp,t0=t==0,eval_mode=True)
            else:
                qref=q.clone();mean=[]
                for j in range(3):
                    u=torch.tensor(prior.target(t+j))
                    delta=((u[:7]-qref[:7])/CAP).clamp(-1,1)
                    direction=1. if u[7]>.02 else -1.
                    mean.append(torch.cat((delta,torch.tensor([direction]))))
                    qref[:7]+=.12*CAP*delta
                act=mean[0]
                if args.mode=="anchored":
                    n=agent.cfg.num_samples
                    center=torch.stack(mean).cuda()[:,None,:]
                    noise=torch.randn((3,n,8),device="cuda").clamp(-2,2)*.04
                    noise[:,:,7]=0;noise[:,0]=0
                    candidates=(center+noise).clamp(-1,1)
                    z=agent.model.encode(inp.cuda()[None],None).expand(n,-1)
                    vals=agent._estimate_value(z,candidates,None).reshape(n)
                    if not torch.isfinite(vals).all():raise RuntimeError("Invalid MPC values")
                    chosen=vals.argmax()
                    act=candidates[0,chosen].cpu()
                    deltas.append(float((act-mean[0]).abs().max()))
            target=decode(act,q)
            if not torch.isfinite(target).all(): raise ValueError(t)
            scene.step(target[None]);obs=scene.observe();hist.append(camera_pair(obs["rgb"]))
            stream.write(np.concatenate([obs["rgb"][k] for k in ("workspace","wrist")],axis=1).tobytes())
            arm=scene.robot;hand=arm.data.body_pos_w[:,scene.hand_index];cube=scene.cube.data.root_pos_w
            rel=quat_apply_inverse(arm.data.body_quat_w[:,scene.hand_index],cube-hand)[0].tolist()
            held=np.linalg.norm(np.array(rel)-[0,0,.103])<=.045 and max(obs["joint_positions"][-2:])<.035
            rows.append(dict(frame=t,joint_target_applied=target.tolist(),joint_pos=obs["joint_positions"],hand_pos_m=hand[0].tolist(),
                            cube_pos_m=cube[0].tolist(),cube_quat_wxyz=scene.cube.data.root_quat_w[0].tolist(),cube_held=bool(held),contact_substeps=scene.contact_substeps))
    if video.returncode:raise RuntimeError("Video encoding failed")
    score=scored_trial(rows,scene.pad_center,scene.divider_center,scene.divider_size,CUBE_SIDE,PAD_SIZE,GOAL_SIDE)
    (out/"trajectory.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    (out/"result.json").write_text(json.dumps(dict(result=score,mode=args.mode,split=args.fold,layout=args.layout,seed=args.seed,
                 checkpoint=selected["sha256"],ticks=len(rows),mean_planner_deviation=float(np.mean(deltas)) if deltas else None),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("layout");p.add_argument("fold");p.add_argument("mode",choices=("native","anchored","prior"));p.add_argument("--seed",type=int,default=101)
    args=p.parse_args()
    from isaaclab.app import AppLauncher
    app=AppLauncher(headless=True,enable_cameras=True).app
    try:run(args)
    except BaseException:traceback.print_exc();sys.stderr.flush();os._exit(1)
    app.close(wait_for_replicator=False,skip_cleanup=True)
