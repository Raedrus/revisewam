"""Matched 30 Hz Isaac pickup evaluation with isolated sensor inputs and post-action scoring."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "outputs/grasp_round3"
OUT = RUN / "eval"
OLD = ROOT / "outputs/task1_rig2"
TICKS = 300
HOLD = 15
SEEDS = {"dev": 62109753, "final": 309172663}
COUNTS = {"dev": 4, "final": 16}
POLICY_SEED = 91531
MODES = ("native", "outcome_mpc", "constant", "inverted")


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(tmp, path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def geometry(layout):
    return (*layout["cube_offset_xy_m"], *layout["pad_offset_xy_m"], layout["wall_height_m"])


def make_protocol():
    from .confirmation_layouts import confirmation_layouts
    layouts = {}
    old_geometries = {geometry(t) for t in read(OLD / "plan.json") + confirmation_layouts()}
    for split, seed in SEEDS.items():
        rng = random.Random(seed)
        panel = []
        for i in range(COUNTS[split]):
            layout = dict(layout_id=f"{split}_{i+1:02}",
                          cube_offset_xy_m=[rng.uniform(-.03, .03) for _ in range(2)],
                          pad_offset_xy_m=[rng.uniform(-.03, .03) for _ in range(2)],
                          wall_height_m=rng.uniform(.08, .14))
            assert geometry(layout) not in old_geometries
            old_geometries.add(geometry(layout))
            panel.append(layout)
        layouts[split] = panel
    unique = {}
    for e in read(OLD/"index.json"):
        if e["split"] == "validation" and e["result"]["success"]:
            unique.setdefault(e["layout_id"], e["episode_id"])
    old_trials = {t["episode_id"]:t for t in read(OLD/"plan.json")}
    layouts["aligned"] = [dict(layout_id=name,source_episode=eid,
                               **{key:old_trials[eid][key] for key in ("cube_offset_xy_m","pad_offset_xy_m","wall_height_m")})
                          for name,eid in unique.items()]
    protocol = dict(layout_seeds=SEEDS, policy_seed=POLICY_SEED, counts=COUNTS,
                    ticks=TICKS, fps=30, hold_ticks=HOLD, workspace_profile="front_oblique",
                    wrist_profile="symmetric_v2", layouts=layouts, geometry_overlap=0,
                    primary="Any 15 consecutive post-action ticks with actual cube-gripper contact, cube center z > 0.10 m, relative grasp-center error <= 0.045 m, measured finger apertures < 0.035 m, and no external support or wall contact in those ticks. Also report terminal 15-tick retention, and whether wall was contacted anywhere.",
                    final_video="final_01 on every frozen policy, regardless of outcome",
                    inputs="workspace and wrist RGB plus 9 measured joints; task-space actuator may use robot-only forward kinematics and Jacobian",
                    aligned_diagnostic="Privileged initialization via a recorded validation approach prefix, fresh policy instance at handoff; old validation geometry, excluded from untouched from-reset results")
    path = OUT/"protocol.json"
    if path.exists():
        assert read(path) == protocol, "Existing protocol differs"
    else:
        write(path,protocol)
    return protocol


def snapshot_files(mode, checkpoint):
    module_name = "grasp_native" if mode == "native" else "grasp_model"
    files = [checkpoint, ROOT / f"training/{module_name}.py", Path(__file__),
             ROOT/"training/round2.py", ROOT/"sim/scene.py", ROOT/"sim/cameras.py", ROOT/"sim/wrist_mount.py",
             ROOT/"sim/workspace_mount.py", ROOT/"sim/record.py", OUT/"protocol.json"]
    return {str(p.resolve()):sha(p) for p in files}


def freeze(mode, checkpoint, run_label):
    env = OUT / run_label / mode
    receipt = dict(mode=mode, run=run_label, files=snapshot_files(mode,checkpoint), policy_seed=POLICY_SEED)
    path = env / "freeze.json"
    if path.exists():
        assert read(path) == receipt, "Policy/code has changed since freeze"
    else:
        write(path, receipt)
    return receipt


def make_policy(mode,checkpoint):
    import torch
    torch.manual_seed(POLICY_SEED)
    if mode == "native":
        from .grasp_native import NativePolicy
        return NativePolicy(checkpoint)
    from .grasp_model import GraspPlanner
    return CartesianExecutor(GraspPlanner(checkpoint,POLICY_SEED,
                                          mode={"outcome_mpc":"learned", "constant":"constant", "inverted":"inverted"}[mode]))


class CartesianExecutor:
    """Common actuator for a model-selected Cartesian grasp. Uses only robot FK to track waypoints."""
    def __init__(self, planner):
        self.planner=planner
        self.selected=None
        self.stage=0
        self.ticks_at_target=0
        self.info={}
        self.no_detection=False

    def act(self,sensors,hand,hand_quat):
        from .grasp_model import MissingCubeObservation
        if self.no_detection:
            return None
        if self.selected is None:
            try:
                self.selected=self.planner.plan(sensors)
            except MissingCubeObservation:
                self.no_detection=True
                self.info={"no_detection":True}
                return None
            x,y=(float(x) for x in self.selected["target_xy_m"])
            aperture=0. if self.selected["close"] else .04
            z=float(self.selected["close_z_m"])
            lift=float(self.selected["lift_z_m"])
            self.sequence=(((x,y,.25), .04, 8), ((x,y,z), .04, 8),
                           ((x,y,z), aperture, 25), ((x,y,lift), aperture, 0))
            self.info={k:(v.tolist() if hasattr(v,"tolist") else v) for k,v in self.selected.items()}
        position,aperture,dwell=self.sequence[self.stage]
        if self.stage < len(self.sequence)-1:
            near=np.linalg.norm(np.asarray(position)-hand)<.0015 and abs(hand_quat[1])>.9997
            self.ticks_at_target=self.ticks_at_target+1 if near else 0
            if self.ticks_at_target >= dwell:
                self.stage+=1
                self.ticks_at_target=0
        self.info["last_servo_stage"]=self.stage
        return position,aperture


def policy_step(mode, policy, obs, scene):
    import torch
    # The policy sees a plain input object created afresh every tick.
    sensors = {"workspace":obs["rgb"]["workspace"], "wrist":obs["rgb"]["wrist"],
               "q":np.asarray(obs["joint_positions"],dtype=np.float32)}
    if mode == "native":
        target = policy.act({"workspace":sensors["workspace"], "wrist":sensors["wrist"]}, sensors["q"])
    else:
        from sim.record import joint_target
        hand = scene.robot.data.body_pos_w[0,scene.hand_index].detach().cpu().numpy().copy()
        quat = scene.robot.data.body_quat_w[0,scene.hand_index].detach().cpu().numpy().copy()
        setpoint = policy.act(sensors,hand,quat)
        if setpoint is None:
            target=sensors["q"]
        else:
            position,aperture=setpoint
            target=joint_target(scene,torch.as_tensor(position,dtype=torch.float32),float(aperture))[0]
    target = torch.as_tensor(target,dtype=torch.float32).detach().cpu().reshape(9)
    if not torch.isfinite(target).all():
        raise ValueError("Non-finite joint command")
    return target


def truth_after_step(scene, obs, tick, target):
    from isaaclab.utils.math import quat_apply_inverse
    arm = scene.robot
    hand = arm.data.body_pos_w[:,scene.hand_index]
    cube = scene.cube.data.root_pos_w
    relative = quat_apply_inverse(arm.data.body_quat_w[:,scene.hand_index],cube-hand)[0].cpu().tolist()
    relative_error = float(np.linalg.norm(np.asarray(relative)-[0.,0.,.103]))
    masks = list(scene.contact_substeps)
    gripper_contact = any(m & 4 for m in masks)
    external_support = any(m & (1|2|8|16) for m in masks)
    fingers = obs["joint_positions"][-2:]
    z = float(cube[0,2])
    retained = bool(z > .10 and gripper_contact and not external_support and relative_error <= .045 and max(fingers) < .035)
    return dict(tick=tick, retained=retained, cube_z_m=z, cube_pos_m=cube[0].cpu().tolist(),
                hand_pos_m=hand[0].cpu().tolist(), relative_error_m=relative_error,
                joint_pos=obs["joint_positions"], joint_target=target.tolist(), contact_substeps=masks)


def score(rows):
    longest = streak = 0
    first = None
    for r in rows:
        streak = streak+1 if r["retained"] else 0
        longest = max(longest, streak)
        if streak == HOLD and first is None:
            first = r["tick"] - HOLD + 1
    return dict(picked=first is not None, retained_at_end=streak>=HOLD, first_sustained_tick=first,
                longest_sustained_ticks=longest, peak_cube_z_m=max(r["cube_z_m"] for r in rows),
                terminal_cube_z_m=rows[-1]["cube_z_m"], cube_wall=any(m&1 for r in rows for m in r["contact_substeps"]),
                gripper_wall=any(m&2 for r in rows for m in r["contact_substeps"]))


@contextmanager
def video_stream(path):
    command = ["ffmpeg","-v","error","-y","-nostdin","-f","rawvideo","-pix_fmt","rgb24","-s","1280x480","-framerate","30",
               "-i","pipe:0","-an","-vf","pad=iw:ih+36:0:36:color=0x192832,drawtext=text='Workspace RGB':fontsize=20:fontcolor=white:x=12:y=6,drawtext=text='Wrist RGB':fontsize=20:fontcolor=white:x=652:y=6",
               "-threads","2","-c:v","libx264","-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(path)]
    with subprocess.Popen(command,stdin=subprocess.PIPE) as proc:
        try:
            yield proc.stdin
        finally:
            proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Video encoder failed")


def check_video(path):
    raw=subprocess.check_output(["ffprobe","-v","error","-threads","1","-count_frames","-select_streams","v:0",
                                 "-show_entries","stream=width,height,nb_read_frames","-of","json",str(path)],text=True)
    s=json.loads(raw)["streams"][0]
    assert (s["width"],s["height"],int(s["nb_read_frames"])) == (1280,516,TICKS)


def run_one(args,layout,receipt):
    import torch
    from sim.scene import CarryScene
    from training.rerender_pilot import apply_rig
    out=OUT/args.run/args.mode/args.split/layout["layout_id"]
    out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():
        previous=read(out/"result.json")
        assert previous["freeze"]==receipt and previous["layout"]==layout["layout_id"]
        check_video(out/"video.mp4")
        return previous
    scene=CarryScene(cube_offset_xy=layout["cube_offset_xy_m"],pad_offset_xy=layout["pad_offset_xy_m"],
                     wall_height=layout["wall_height_m"],record_contacts=True,
                     workspace_profile="front_oblique",wrist_profile="symmetric_v2")
    apply_rig(scene)
    for _ in range(15):
        scene.step(scene.robot.data.default_joint_pos)
    for _ in range(8):
        scene.sim.render()
    if args.split=="aligned":
        prefix=[json.loads(l) for l in (OLD/"episodes"/layout["source_episode"]/"trajectory.jsonl").open()]
        until=next(i for i,r in enumerate(prefix) if r["joint_target_applied"][7]<.02)
        for row in prefix[:until]:
            scene.step(torch.tensor([row["joint_target_applied"]]))
    policy=make_policy(args.mode,args.checkpoint)
    # A full counterfactual metadata audit on the designated review layout.
    audit=layout["layout_id"] in ("dev_01","final_01")
    if audit:
        mirror=make_policy(args.mode,args.checkpoint)
    diagnostic_max=0.
    obs=scene.observe()
    workspace=scene.cameras["workspace"].data
    rig=dict(workspace_pos_m=workspace.pos_w[0].tolist(),workspace_K=workspace.intrinsic_matrices[0].tolist(),
             wrist_profile=scene.wrist_profile,workspace_profile=scene.workspace_profile)
    np.testing.assert_allclose(rig["workspace_pos_m"],[.9791,-.2817,.4915],atol=1.e-5)
    np.testing.assert_allclose(rig["workspace_K"][0][0],515.55554,atol=.001)
    with tempfile.TemporaryDirectory(dir=out.parent,prefix=".building-") as tmp:
        folder=Path(tmp)
        rows=[]
        with torch.no_grad(),video_stream(folder/"video.mp4") as video:
            for tick in range(TICKS):
                if audit:
                    cpu_rng=torch.get_rng_state()
                    gpu_rng=torch.cuda.get_rng_state()
                target=policy_step(args.mode,policy,obs,scene)
                if audit:
                    poisoned=dict(obs, cube_pos_m=[99.,99.,99.], success=True,
                                  phase="Release", contact_substeps=[31]*4,
                                  future_action=[-1.]*9, skill="place")
                    with torch.random.fork_rng(devices=[0]):
                        torch.set_rng_state(cpu_rng)
                        torch.cuda.set_rng_state(gpu_rng)
                        comparison=policy_step(args.mode,mirror,poisoned,scene)
                    diagnostic_max=max(diagnostic_max,float((target-comparison).abs().max()))
                scene.step(target[None])
                obs=scene.observe()
                video.write(np.concatenate([obs["rgb"]["workspace"],obs["rgb"]["wrist"]],axis=1).tobytes())
                rows.append(truth_after_step(scene,obs,tick,target))
        check_video(folder/"video.mp4")
        with (folder/"trajectory.jsonl").open("w") as out_trace:
            for row in rows:
                out_trace.write(json.dumps(row,separators=(",",":"))+"\n")
        result=dict(layout=layout["layout_id"], split=args.split, mode=args.mode, ticks=TICKS, score=score(rows),
                    rig=rig,freeze=receipt,reference_prefix=args.split=="aligned")
        if audit:
            result["annotation_invariance"]=dict(compared_controls=TICKS,max_abs_joint_target_change=diagnostic_max,
                perturbation="False cube position, success, phase, contacts, future command and skill metadata at every control tick, same RGB, joints and planner RNG")
        if hasattr(policy,"info"):
            info=policy.info
            if isinstance(info,dict):
                result["planner"]=info
        write(folder/"result.json",result)
        os.rename(folder,out)
    return result


def panel(args,protocol,receipt):
    layouts=protocol["layouts"][args.split]
    parent=OUT/args.run/args.mode/args.split
    parent.mkdir(parents=True,exist_ok=True)
    def run(layout):
        out=parent/layout["layout_id"]
        for _ in range(2):
            if (out/"result.json").exists():
                break
            command=[sys.executable,"-u","-m","training.grasp_eval","one","--split",args.split,"--mode", args.mode,
                     "--run",args.run,"--checkpoint",str(args.checkpoint),"--layout",layout["layout_id"]]
            with (parent/(layout["layout_id"]+".log")).open("a") as log:
                try:
                    subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=360)
                except subprocess.TimeoutExpired:
                    pass
        row=read(out/"result.json")
        assert row["freeze"]==receipt and row["ticks"]==TICKS
        check_video(out/"video.mp4")
        print(row["layout"],row["score"],flush=True)
        return row
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows=list(pool.map(run,layouts))
    summary=dict(layouts=len(rows),mode=args.mode,split=args.split,
                 scored={k:sum(r["score"][k] for r in rows) for k in ("picked","retained_at_end","cube_wall","gripper_wall")},
                 representative_video=f"{layouts[0]['layout_id']}/video.mp4",individual=[dict(layout=r["layout"],**r["score"]) for r in rows])
    write(parent/"summary.json",summary)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("command",choices=("protocol","freeze","panel","one"))
    p.add_argument("--mode",choices=MODES)
    p.add_argument("--run",default="round3")
    p.add_argument("--split",choices=("dev","final","aligned"))
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--layout")
    p.add_argument("--workers",type=int,default=2,choices=(1,2))
    args=p.parse_args()
    protocol=make_protocol()
    if args.command=="protocol":
        return
    if not args.mode or not args.checkpoint:
        p.error("Specify --mode and --checkpoint")
    args.checkpoint=args.checkpoint.resolve()
    receipt=freeze(args.mode,args.checkpoint,args.run)
    if args.command=="freeze":
        return
    if not args.split:
        p.error("Specify --split")
    if args.command=="panel":
        panel(args,protocol,receipt)
        return
    layout=next(l for l in protocol["layouts"][args.split] if l["layout_id"]==args.layout)
    from isaaclab.app import AppLauncher
    app=AppLauncher(headless=True,enable_cameras=True).app
    try:
        result=run_one(args,layout,receipt)
        print(result["score"],flush=True)
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    app.close(wait_for_replicator=False,skip_cleanup=True)


if __name__=="__main__":
    main()
