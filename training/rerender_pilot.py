"""Replay Task 1 actions under the round-2 rig; reject any physical or contact drift."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/"outputs/task1_pilot_100"
DATA = ROOT/"outputs/task1_rig2"
EYE = (.9791,-.2817,.4915)
LOOK = (.44,.005,.11)


def apply_rig(scene):
    from sim.cameras import aim_workspace
    aim_workspace(scene.cameras["workspace"], EYE, LOOK)


def replay(eid):
    import numpy as np
    import torch
    from sim.record import make_preview
    from sim.scene import CarryScene
    from sim.wrist_mount import WRIST_MOUNTS, DEFAULT_WRIST
    src=SOURCE/"episodes"/eid
    meta=json.loads((src/"episode.json").read_text())
    trial=meta["trial"]
    scene=CarryScene(cube_offset_xy=trial["cube_offset_xy_m"],pad_offset_xy=trial["pad_offset_xy_m"],
                    wall_height=trial["wall_height_m"],record_contacts=True,wrist_profile=DEFAULT_WRIST)
    apply_rig(scene)
    for _ in range(15): scene.step(scene.robot.data.default_joint_pos)
    for _ in range(8): scene.sim.render()
    folder=DATA/"episodes"
    with tempfile.TemporaryDirectory(dir=folder,prefix="."+eid+"-") as tmp:
        out=Path(tmp)
        cmd=["ffmpeg","-v","error","-nostdin","-f","rawvideo","-pix_fmt","rgb24","-s","1280x480","-framerate","30","-i","pipe:0",
             "-an","-c:v","libx264rgb","-threads","3","-preset","ultrafast","-crf","0",str(out/"rgb.mkv")]
        max_error=0.
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc, closing(enc.stdin) as stream,(out/"trajectory.jsonl").open("w") as trace:
            for i,line in enumerate((src/"trajectory.jsonl").open()):
                r=json.loads(line)
                scene.step(torch.tensor([r["joint_target_applied"]]))
                obs=scene.observe()
                for actual,key in [(obs["joint_positions"],"joint_pos"),(scene.cube.data.root_quat_w[0].tolist(),"cube_quat_wxyz"),
                                   (scene.cube.data.root_pos_w[0].tolist(),"cube_pos_m")]:
                    max_error=max(max_error,float(np.max(np.abs(np.asarray(actual)-r[key]))))
                if max_error>1e-6 or list(scene.contact_substeps)!=r["contact_substeps"] or obs["step"]!=r["sim_step"]:
                    raise RuntimeError(f"Replay drift in {eid} at {i}, {max_error}")
                wrist=scene.cameras["wrist"].data
                r.update(wrist_pos_m=wrist.pos_w[0].tolist(),wrist_quat_ros_wxyz=wrist.quat_w_ros[0].tolist())
                trace.write(json.dumps(r,separators=(",",":"))+"\n")
                stream.write(np.concatenate([obs["rgb"][k] for k in ("workspace","wrist")],axis=1).tobytes())
        if enc.returncode or i+1!=meta["frames"]: raise RuntimeError("Incomplete recording")
        workspace=scene.cameras["workspace"].data
        pos,rot=WRIST_MOUNTS[DEFAULT_WRIST]
        meta.update(workspace_pos_m=workspace.pos_w[0].tolist(),workspace_quat_ros_wxyz=workspace.quat_w_ros[0].tolist(),
                    workspace_look_at_m=LOOK,workspace_profile="front_oblique",wrist_mount=dict(profile=DEFAULT_WRIST,
                    parent="panda_hand",position_hand_m=pos,orientation_hand_ros_wxyz=rot,focal_length_mm=19,horizontal_aperture_mm=36),
                    K={k:c.data.intrinsic_matrices[0].tolist() for k,c in scene.cameras.items()},
                    replay_max_abs_state_error=max_error,contact_masks_exact=True)
        (out/"episode.json").write_text(json.dumps(meta,indent=2)+"\n")
        make_preview(out,640,meta["phases"])
        out.rename(folder/eid)


def batch():
    for sub in ("episodes","logs"): (DATA/sub).mkdir(exist_ok=True,parents=True)
    plan=json.loads((SOURCE/"plan.json").read_text())
    def one(t):
        eid=t["episode_id"]
        dest=DATA/"episodes"/eid
        for _ in range(3):
            if (dest/"episode.json").is_file():break
            with (DATA/"logs"/(eid+".log")).open("a") as log:
                try: subprocess.run([sys.executable,"-u","-m","training.rerender_pilot","--episode",eid],stdout=log,stderr=subprocess.STDOUT,timeout=210)
                except subprocess.TimeoutExpired: pass
        if not dest.is_dir(): raise RuntimeError(eid)
        print(eid,flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool: list(pool.map(one,plan))
    for f in ("plan.json","index.json","phases.csv","segments.csv","summary.json"):
        shutil.copyfile(SOURCE/f,DATA/f)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--episode");args=p.parse_args()
    if args.episode:
        from isaaclab.app import AppLauncher
        app=AppLauncher(headless=True,enable_cameras=True).app
        try: replay(args.episode)
        except BaseException:
            import traceback
            traceback.print_exc();sys.stderr.flush();os._exit(1)
        app.close(wait_for_replicator=False,skip_cleanup=True)
    else: batch()
