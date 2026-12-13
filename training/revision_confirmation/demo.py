"""Unscored live single-choice Isaac demonstration. No counterfactual jobs or grade access."""
import argparse,io,sys,os,time,traceback
from pathlib import Path
import cv2
import numpy as np
import torch
from .protocol import (ROOT,PARENT,BUNDLE,DEMO,read,write,hashes,publish,require,digest,verify)
from .policy import Policy


def settlement(joints,jaw):
    q=np.r_[joints[:7],jaw,jaw]
    require(q.shape==(9,) and np.isfinite(q).all(),"Invalid settling command")
    return q


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--seed",type=int,default=0)
    parser.add_argument("--scene",default="IO_16",choices=["IO_free","OI_free","IO_close","IO_16","OI_16","IO_4"])
    parser.add_argument("--mode",choices=["candidate","v3","default"],default="default")
    args=parser.parse_args()
    root=args.out.resolve()
    require(not root.exists(),"Output must be new")
    mode=args.mode
    if mode=="default":
        from .release import default_mode
        mode=default_mode()
    policy=Policy(args.seed)
    from training.fixture_b_zeroshot import scene_runner as engine
    from .setup import build_runner
    parent=read(PARENT/"manifest.json")
    template=next(x for x in parent["scenes"] if x["regime"]==args.scene)
    j=template|dict(scene_id="engineering",reset_jitter=[.5,0.,0.],jobs=[])
    from isaaclab.app import AppLauncher
    launch=AppLauncher(headless=True,enable_cameras=True,
        kit_args="--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false")
    runner=build_runner(engine,parent,j,root,"capture")
    views,q0=runner.reset()
    def frame(path,rgb):
        ok,image=cv2.imencode(".png",cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
        require(ok,"Frame error")
        if path.parent.name=="video":
            path.parent.mkdir(exist_ok=True)
            with path.open("xb") as f:
                f.write(image.tobytes())
        else:
            publish(path,image.tobytes())
    for name in ("workspace","wrist"):
        frame(root/"start"/f"start-{name}.png",views[name])
    buf=io.BytesIO()
    np.savez(buf,q_start=q0)
    publish(root/"start/encoders.npz",buf.getvalue())
    decision=policy.predict(views["workspace"],views["wrist"],q0,rollback=(mode=="v3"))
    action=decision["command"]
    write(root/"decision.json",dict(record=decision,issued=time.time_ns(),role="unscored"))
    print("Sealed command",action,"route",decision["route"],flush=True)
    loc=engine.localize_rack_scene(views["workspace"],views["wrist"],q0)
    history=[q0]
    commands=[]
    frames=[]
    phases=[]
    stage="GRASP"
    def tap(images):
        idx=len(commands)
        for k in ("workspace","wrist","comparison"):
            frame(root/"video"/f"{idx:04d}-{k}.png",images[k])
        frames.append(idx)
    tap(views)
    def step(cmd):
        commands.append(np.asarray(cmd).copy())
        phases.append(stage)
        runner.scene.step(torch.as_tensor(cmd,dtype=torch.float32,device=runner.rest.device).reshape(1,9),render=False)
        history.append(runner.scene.robot.data.joint_pos[0].detach().cpu().numpy().copy())
        if len(commands)%2==0:
            imgs,joints=runner.observe()
            require(np.array_equal(joints,history[-1]),"Video synchronization")
            tap(imgs)
    def sense():
        return None,None,history[-1]
    began=time.time_ns()
    g=runner.breakaway(sense,step,loc["tab_xyz"],loc["tab_axis"],action,
                        runner.cfg["stroke_mm"],runner.cfg["light_jaw_target_mm"])
    lift,ql=runner.observe()
    require(np.array_equal(ql,history[-1]),"Lift readback")
    frame(root/"lift-wrist.png",lift["wrist"])
    correction=None
    arrived=released=False
    if g["lifted"]:
        stage="CARRY"
        correction=float(runner.held_offset((None,lift["wrist"],ql)))
        c=engine.execute_carry(sense,step,loc["nest_xy"],loc["rack_axis"],correction)
        arrived=bool(c["arrived"])
    arrival,qa=runner.observe()
    frame(root/"arrival-wrist.png",arrival["wrist"])
    if arrived:
        stage="PLACE"
        placement=engine.execute_place(sense,step,loc["nest_xy"],loc["rack_axis"],correction)
        released=bool(placement["released"])
        stage="SETTLE"
        settle=settlement(placement["end_obs"][2],engine.JAW_OPEN_M if released else engine.JAW_CLOSED_M)
        for _ in range(runner.cfg["withdrawal_settle_ticks"]):
            step(settle)
    if frames[-1]!=len(commands):
        tap(runner.observe()[0])
    buf=io.BytesIO()
    np.savez(buf,q=np.stack(history),targets=np.stack(commands),phases=phases,frames=frames)
    publish(root/"motion.npz",buf.getvalue())
    summary=dict(mode=mode,scene=args.scene,seed=args.seed,command=action,started=began,ended=time.time_ns(),
                 lifted=bool(g["lifted"]),arrived=arrived,released=released,correction=correction,
                 ticks=len(commands),frames=len(frames),graded=False,decision=digest(root/"decision.json"))
    write(root/"demo.json",summary)
    write(root/"seal.json",hashes([p for p in root.rglob("*") if p.is_file()],root))
    verify(root,read(root/"seal.json"))
    print(summary,flush=True)


if __name__=="__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    os._exit(0)
