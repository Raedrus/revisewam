"""Normal-reset simulation verification for the TD-MPC2 value repair."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import hashlib
import json
import os
import subprocess
import sys

from .tdmpc2_value_repair import OUT, BASE, setup
from .tdmpc2_matched_replay import read, write

MODES = ("native","prior","unadjusted","corrected")


def run(split,index,modes):
    import numpy as np
    import torch
    from isaaclab.utils.math import quat_apply_inverse
    from sim.scene import CarryScene
    from .eval_pilot import camera_pair
    from .grasp_eval import video_stream
    from .rerender_pilot import apply_rig
    from .tdmpc2_train import DELTA_LIMIT, hold_reward
    from .tdmpc2_value_repair import Policy

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    spec = setup()
    layout = spec["layouts"][split][index]
    scene = CarryScene(cube_offset_xy=layout["cube_offset_xy_m"],pad_offset_xy=layout["pad_offset_xy_m"],
                       wall_height=layout["wall_height_m"],record_contacts=True)
    apply_rig(scene)
    arm = scene.robot
    limits = arm.data.soft_joint_pos_limits[0,:7].cpu()
    for mode in modes:
        out = OUT/split/layout["layout_id"]/mode
        if (out/"score.json").exists():
            continue
        out.mkdir(parents=True,exist_ok=True)
        scene.reset()
        for _ in range(15):
            scene.step(arm.data.default_joint_pos,render=False)
        for _ in range(8):
            scene.sim.render()
        policy = Policy(mode)
        torch.manual_seed(spec["seed"]+index)
        rows, decisions = [],[]
        target = None
        video = video_stream(out/"rollout.mp4") if split=="test" or index==0 else nullcontext()
        with video as pipe,torch.no_grad():
            for tick in range(spec["ticks"]+1):
                obs = scene.observe()
                q = torch.tensor(obs["joint_positions"],dtype=torch.float32)
                if pipe is not None:
                    pipe.write(np.concatenate([obs["rgb"][key] for key in ("workspace","wrist")],axis=1).tobytes())
                if tick == 0:
                    target = q
                cube = scene.cube.data.root_pos_w
                rel = quat_apply_inverse(arm.data.body_quat_w[:,scene.hand_index],
                                         cube-arm.data.body_pos_w[:,scene.hand_index])[0]
                rows.append(dict(joint_pos=q.tolist(),joint_target_applied=target.tolist(),
                                 cube_pos_m=cube[0].tolist(),cube_pos_in_hand_m=rel.tolist(),
                                 contact_substeps=list(scene.contact_substeps)))
                if tick == spec["ticks"]:
                    break
                target = policy.act(camera_pair(obs["rgb"]),q)
                lo = torch.maximum(q[:7]-DELTA_LIMIT,limits[:,0])
                hi = torch.minimum(q[:7]+DELTA_LIMIT,limits[:,1])
                target[:7].clamp_(lo,hi)
                if policy.diagnostics:
                    decisions.append(policy.diagnostics)
                scene.step(target[None],render=False)
        contact = np.array([r["contact_substeps"] for r in rows])
        q = np.array([r["joint_pos"] for r in rows])
        command = np.array([r["joint_target_applied"] for r in rows])[1:]
        r = hold_reward(rows)
        first = np.flatnonzero((contact&4).any(1))
        aj = np.diff((command[:90,:7]-q[:90,:7])/DELTA_LIMIT,axis=0)
        fj = np.diff(command[:90,7:],axis=0)
        score = dict(layout=layout["layout_id"],mode=mode,hold=bool(r.any()),positive_ticks=int(r.sum()),
                     first_contact_tick=int(first[0]) if len(first) else None,
                     arm_jump_p95=float(np.quantile(np.abs(aj).max(1),.95)),
                     finger_jump_mm_p95=float(np.quantile(np.abs(fj).max(1),.95)*1000),
                     wall_contact=bool((contact&2).any()),
                     first_closed_target_tick=int(np.flatnonzero(command[:,7:].max(1)<.01)[0])
                     if (command[:,7:].max(1)<.01).any() else None,
                     candidate_choices={str(i):sum(p["candidate"]==i for p in decisions)
                                        for i in sorted({p["candidate"] for p in decisions})})
        (out/"trace.jsonl").write_text("".join(json.dumps(x)+"\n" for x in rows))
        if decisions:
            (out/"decisions.jsonl").write_text("".join(json.dumps(x)+"\n" for x in decisions))
        write(out/"score.json",score)
        print(score,flush=True)


def panel(args):
    layouts = setup()["layouts"][args.split]
    ids = args.ids if args.ids is not None else list(range(len(layouts)))
    def one(index):
        log = OUT/f"{args.split}-{index:02}.log"
        command = [sys.executable,"-u","-m","training.eval_tdmpc2_value_repair",args.split,
                   "--index",str(index),"--modes",*args.modes]
        with log.open("a") as f:
            subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=600)
        name = layouts[index]["layout_id"]
        values = [read(OUT/args.split/name/mode/"score.json") for mode in args.modes]
        print(name,[(r["mode"],r["hold"],r["first_contact_tick"]) for r in values],flush=True)
        return values
    with ThreadPoolExecutor(max_workers=2) as pool:
        scores = list(pool.map(one,ids))
    write(OUT/f"{args.split}-panel-{'-'.join(args.modes)}.json",
          dict(scores=scores,mode=args.modes,indices=ids,checkpoints={
              k:hashlib.sha256(p.read_bytes()).hexdigest()
              for k,p in (("base",BASE),("trajectory",OUT/"trajectory-ridge.pt"),("correction",OUT/"correction-paired.pt")) if p.is_file()}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("split",choices=("pilot","test"))
    p.add_argument("--index",type=int)
    p.add_argument("--ids",type=int,nargs="+")
    p.add_argument("--modes",choices=(*MODES,"value_only"),nargs="+",default=MODES)
    args=p.parse_args()
    if args.index is None:
        panel(args)
    else:
        from isaaclab.app import AppLauncher
        app=AppLauncher(headless=True,enable_cameras=True,
            kit_args="--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false").app
        try:
            run(args.split,args.index,args.modes)
        except BaseException:
            import traceback
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        app.close(wait_for_replicator=False,skip_cleanup=True)
