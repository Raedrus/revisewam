"""Secondary paired near-grasp evaluation of already frozen native checkpoints."""
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
import os
import random
import subprocess
import sys

import numpy as np
from .online_pickup import OUT, ROUNDS, UPDATES, read, sha, write


def one(arm,index):
    import torch
    from . import grasp_eval as ev
    from .rerender_pilot import apply_rig
    from sim.scene import CarryScene,CUBE_START
    from sim.record import joint_target
    frozen=read(OUT/"frozen.json")
    checkpoint=OUT/arm/f"step_{ROUNDS*UPDATES:05}.pt"
    assert frozen[arm]==sha(checkpoint)
    policy=ev.make_policy("native",checkpoint)
    layout=read(OUT/"protocol.json")["final_layouts"][index]
    near=read(OUT/"near_protocol.json")
    rng=random.Random(near["offset_seed"]+index)
    x=CUBE_START[0]+layout["cube_offset_xy_m"][0]+rng.uniform(-.014,.014)
    y=CUBE_START[1]+layout["cube_offset_xy_m"][1]+rng.uniform(-.014,.014)
    desired_z=rng.uniform(.13,.15)
    s=CarryScene(cube_offset_xy=layout["cube_offset_xy_m"],pad_offset_xy=layout["pad_offset_xy_m"],
                 wall_height=layout["wall_height_m"],record_contacts=True,workspace_profile="front_oblique",wrist_profile="symmetric_v2")
    apply_rig(s)
    for _ in range(15):s.step(s.robot.data.default_joint_pos,render=False)
    for z in (.25,desired_z):
        pos=torch.tensor([x,y,z])
        for _ in range(170):
            s.step(joint_target(s,pos,.04),render=False)
            if torch.linalg.vector_norm(s.robot.data.body_pos_w[0,s.hand_index]-pos)<.002 and abs(s.robot.data.body_quat_w[0,s.hand_index,1])>.9997:break
        else:raise RuntimeError("Near initialization did not converge")
    for _ in range(8):s.sim.render()
    obs=s.observe()
    start=dict(joints=obs["joint_positions"],cube=s.cube.data.root_pos_w[0].tolist())
    assert start["cube"][2]<.035
    rows=[]
    dest=OUT/"near"/arm
    dest.mkdir(parents=True,exist_ok=True)
    with ev.video_stream(dest/"first.mp4") if index==0 else nullcontext() as video:
        for t in range(near["ticks"]):
            u=ev.policy_step("native",policy,obs,s)
            s.step(u[None]);obs=s.observe()
            rows.append(ev.truth_after_step(s,obs,t,u))
            if video is not None:
                video.write(np.concatenate([obs["rgb"]["workspace"],obs["rgb"]["wrist"]],axis=1).tobytes())
    result=dict(score=ev.score(rows),layout=layout["layout_id"],start=start,checkpoint=frozen[arm],
                controls=len(rows),arm=arm)
    write(OUT/"near"/arm/f"{index:02}.json",result)


def run():
    near=read(OUT/"near_protocol.json")
    def task(job):
        arm,index=job
        path=OUT/"near"/arm/f"{index:02}.json"
        if not path.exists():
            with (OUT/"logs"/f"near_{arm}_{index:02}.log").open("a") as f:
                subprocess.run([sys.executable,"-u","-m","training.online_pickup_near",arm,str(index)],stdout=f,stderr=subprocess.STDOUT,timeout=360,check=True)
        return read(path)
    jobs=[(a,i) for i in near["layout_indices"] for a in ("online","offline")]
    with ThreadPoolExecutor(max_workers=2) as pool:rows=list(pool.map(task,jobs))
    for i in range(0,len(rows),2):
        assert rows[i]["layout"]==rows[i+1]["layout"] and rows[i]["start"]==rows[i+1]["start"]
    summary={a:{k:sum(r["score"][k] for r in rows if r["arm"]==a) for k in ("picked","retained_at_end","cube_wall","gripper_wall")} for a in ("online","offline")}
    write(OUT/"near/results.json",dict(summary=summary,rows=rows))
    print(summary)

if __name__=="__main__":
    if len(sys.argv)==1:run()
    else:
        from isaaclab.app import AppLauncher
        app=AppLauncher(headless=True,enable_cameras=True).app
        try:one(sys.argv[1],int(sys.argv[2]))
        except BaseException:
            import traceback
            traceback.print_exc();sys.stderr.flush();os._exit(1)
        app.close(wait_for_replicator=False,skip_cleanup=True)
