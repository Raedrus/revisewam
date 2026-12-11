"""Validation-only grasp forks. Recorded commands position the hand for diagnosis."""
import argparse
from collections import deque
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "outputs/task1_rig2"
OUT = BASE / "outputs/task1_tdmpc2_round2/native_diagnosis"


def fork(episode, mode, seed):
    import numpy as np
    import torch
    from sim.scene import CarryScene
    from training.eval_pilot import camera_pair
    from training.rerender_pilot import apply_rig
    from training.round2 import CACHE, RUN, make, pack, decode

    raw = DATA / "episodes" / episode
    meta = json.loads((raw/"episode.json").read_text())
    trial = meta["trial"]
    assert trial["split"] == "validation" and meta["result"]["success"]
    trace = [json.loads(line) for line in (raw/"trajectory.jsonl").read_text().splitlines()]
    start = next(i for i,r in enumerate(trace) if r["joint_target_applied"][7] < .02)
    end = next(p["last_frame"] for p in meta["phases"] if p["name"]=="Lift")
    assert trace[start]["phase"]=="Grasp" and start > 3
    scene = CarryScene(cube_offset_xy=trial["cube_offset_xy_m"],pad_offset_xy=trial["pad_offset_xy_m"],
                       wall_height=trial["wall_height_m"],record_contacts=True)
    apply_rig(scene)
    if mode == "native":
        manifest = json.loads((CACHE/"manifest.json").read_text())
        selected = json.loads((RUN/"selected.json").read_text())
        agent = make(manifest,256)
        agent.load(str(RUN/selected["checkpoint"]))
        agent.model.eval()
        score = agent._estimate_value
        def quantized(z,actions,task):
            u = actions.clone()
            u[:,:,7] = torch.where(u[:,:,7]>=0,1.,-1.)
            return score(z,u,task)
        agent._estimate_value = quantized
    for _ in range(15):
        scene.step(scene.robot.data.default_joint_pos)
    for _ in range(8):
        scene.sim.render()
    history = deque(maxlen=3)
    obs = None
    prefix_error = 0.
    max_height = 0.
    closed = 0
    torch.manual_seed(seed)
    for i in range(end+1):
        command = torch.tensor(trace[i]["joint_target_applied"])
        if i >= start:
            if mode == "open":
                command[7:] = .04
            elif mode == "native":
                q = torch.tensor(obs["joint_positions"])
                act = agent.act(pack(torch.from_numpy(np.concatenate(history)),q),t0=(i==start),eval_mode=True)
                command = decode(act,q)
            closed += int(command[7] < .02)
        scene.step(command[None])
        obs = scene.observe()
        if mode == "native" and i >= start-3:
            history.append(camera_pair(obs["rgb"]))
        cube = scene.cube.data.root_pos_w[0].tolist()
        if i < start or mode == "recorded":
            err = max(np.max(np.abs(np.subtract(obs["joint_positions"],trace[i]["joint_pos"]))),
                      np.max(np.abs(np.subtract(cube,trace[i]["cube_pos_m"]))))
            assert err<1e-6
            if i < start:
                prefix_error = max(prefix_error,float(err))
        if i >= start:
            max_height = max(max_height,cube[2])
    return dict(episode=episode,layout=trial["layout_id"],mode=mode,seed=seed,first_close_frame=start,
                last_lift_frame=end,ticks=end-start+1,max_prebranch_state_error=prefix_error,
                closed_ticks=closed,peak_cube_z_m=max_height,end_cube_z_m=cube[2])


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    entries = json.loads((DATA/"index.json").read_text())
    unique = {}
    for e in entries:
        if e["split"]=="validation" and e["result"]["success"]:
            unique.setdefault(e["layout_id"],e["episode_id"])
    jobs = [(e,m,101+i) for i,e in enumerate(unique.values()) for m in ("recorded","open","native")]
    def run(job):
        episode,mode,seed = job
        path = OUT / f"{episode}_{mode}.json"
        with (OUT/f"{episode}_{mode}.log").open("w") as log:
            subprocess.run([sys.executable,"-m","training.diagnose_native_forks",episode,mode,str(seed)],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=240)
        return json.loads(path.read_text())
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(run,jobs))
    (OUT/"forks.json").write_text(json.dumps(rows,indent=2)+"\n")


if __name__=="__main__":
    if len(sys.argv)==1:
        main()
    else:
        from isaaclab.app import AppLauncher
        app = AppLauncher(headless=True,enable_cameras=True).app
        episode, mode, seed=sys.argv[1:]
        try:
            row=fork(episode,mode,int(seed))
            (OUT/f"{episode}_{mode}.json").write_text(json.dumps(row,indent=2)+"\n")
        except BaseException:
            import traceback
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        app.close(wait_for_replicator=False,skip_cleanup=True)
