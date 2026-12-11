"""Record matched grasp interventions on train layouts with the round-2 RGB rig."""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs/task1_rig2"
CACHE = ROOT / "outputs/task1_tdmpc2_rig2_cache"
OUT = ROOT / "outputs/grasp_round3/data"
BRANCHES = ("nominal", "open", "late", "lateral", "miss", "no_lift")
CAP = .055


def dump(path, content):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(content, indent=2)+"\n")
    tmp.replace(path)


def plan():
    entries = json.loads((DATA/"index.json").read_text())
    excluded = {e["layout_id"] for e in entries if e["split"] != "train"}
    rng = np.random.default_rng(66109)
    eligible = [e for e in entries if e["split"]=="train" and e["cohort"]=="demonstration"
                and e["result"]["success"] and e["layout_id"] not in excluded]
    rng.shuffle(eligible)
    layouts = set()
    result = []
    for entry in eligible:
        if entry["layout_id"] in layouts:
            continue
        layouts.add(entry["layout_id"])
        i = len(result)
        angle = i*np.pi*(3.-np.sqrt(5.))
        def shift(radius, angle):
            return [float(radius*np.cos(angle)), float(radius*np.sin(angle))]
        result.append(dict(episode=entry["episode_id"], layout=entry["layout_id"],
                           late=int([4,12,22,32,42,52,65,80][i%8]),
                           lateral=shift(.003+(i%9)*.0035,angle),
                           miss=shift(.043+(i%5)*.004,angle+2.5)))
        if len(result)==32:
            break
    assert len(result)==32
    return result


def record(item, modes=None):
    import torch
    from isaaclab.utils.math import quat_apply_inverse
    from sim.scene import CarryScene
    from sim.record import joint_target
    from .rerender_pilot import apply_rig
    from .eval_pilot import camera_pair

    eid = item["episode"]
    raw = DATA/"episodes"/eid
    report = json.loads((raw/"episode.json").read_text())
    trial = report["trial"]
    assert trial["split"]=="train" and trial["layout_id"]==item["layout"]
    phases = {p["name"]:p for p in report["phases"]}
    descend,grasp,lift = [phases[p]["first_frame"] for p in ("Descend","Grasp","Lift")]
    end = phases["Lift"]["last_frame"]
    trace = [json.loads(line) for line in (raw/"trajectory.jsonl").read_text().splitlines()][:end+1]
    original_q = np.array([r["joint_pos"] for r in trace],np.float32)
    original_u = np.array([r["joint_target_applied"] for r in trace],np.float32)
    heights = np.array([r["cube_pos_m"][2] for r in trace],np.float32)
    held = np.array([r["cube_held"] for r in trace],bool)
    frames = np.load(CACHE/eid/"rgb.npy",mmap_mode="r")[:end+1]
    # These are the commanded collection waypoints of the instrumented teacher.
    # They are action labels for fitting; no evaluated scene coordinates are needed by the learner.
    nominal_xy = np.array(report["initial_cube_xy_m"]) + [0.,trial.get("grasp_offset_y_m",0.)]
    scene = CarryScene(cube_offset_xy=trial["cube_offset_xy_m"],pad_offset_xy=trial["pad_offset_xy_m"],
                       wall_height=trial["wall_height_m"],record_contacts=True)
    apply_rig(scene)
    dest = OUT/eid
    dest.mkdir(parents=True,exist_ok=True)
    for k,mode in enumerate(modes or BRANCHES):
        if (dest/(mode+".npz")).exists():
            with np.load(dest/(mode+".npz")) as previous:
                if "cube_pos_m" in previous:
                    continue
        offset = np.array(item.get(mode,[0.,0.]) if mode in ("lateral","miss") else [0.,0.])
        xy = (nominal_xy + offset).astype(np.float32)
        delay = -1 if mode=="open" else item["late"] if mode=="late" else 0
        fork = descend if mode in ("lateral","miss") else grasp
        if mode=="no_lift":
            fork=lift
        label_cube = np.array([r["cube_pos_m"] for r in trace],np.float32)
        label_hand = np.array([r["hand_pos_m"] for r in trace],np.float32)
        label_quat = np.array([r["hand_quat_wxyz"] for r in trace],np.float32)
        image = np.array(frames,copy=True)
        q = original_q.copy()
        u = original_u.copy()
        height = heights.copy()
        held_mask = held.copy()
        prefix_error = 0.
        if mode!="nominal":
            if k>0:
                scene.reset()
            for _ in range(15):
                scene.step(scene.robot.data.default_joint_pos,render=False)
            for _ in range(8):
                scene.sim.render()
            for i,r in enumerate(trace):
                prevq = scene.robot.data.joint_pos.clone()
                cmd = torch.from_numpy(original_u[i:i+1].copy())
                if i>=fork:
                    aperture = .04 if delay<0 or i<grasp+delay else 0.
                    if mode in ("lateral","miss","no_lift"):
                        z = .32 if i>=lift and mode!="no_lift" else .127
                        cmd = joint_target(scene,torch.tensor([float(xy[0]),float(xy[1]),z]),aperture)
                    else:
                        cmd[:,7:] = aperture
                        cmd[:,:7] = prevq[:,:7]+(cmd[:,:7]-prevq[:,:7]).clamp(-CAP,CAP)
                scene.step(cmd,render=False)
                measured = scene.robot.data.joint_pos[0].numpy()
                cube = scene.cube.data.root_pos_w
                if i<fork:
                    prefix_error = max(prefix_error,float(np.max(np.abs(measured-original_q[i]))),
                                       float(np.max(np.abs(cube[0].numpy()-np.asarray(r["cube_pos_m"])))))
                    if prefix_error>1e-5:
                        raise RuntimeError(f"{eid} {mode} frame {i} physical prefix differs {prefix_error}")
                else:
                    obs=scene.observe()
                    q[i]=measured
                    u[i]=cmd[0].numpy()
                    image[i]=camera_pair(obs["rgb"])
                    arm=scene.robot
                    rel=quat_apply_inverse(arm.data.body_quat_w[:,scene.hand_index],cube-arm.data.body_pos_w[:,scene.hand_index])[0].numpy()
                    label_cube[i]=cube[0].numpy()
                    label_hand[i]=arm.data.body_pos_w[0,scene.hand_index].numpy()
                    label_quat[i]=arm.data.body_quat_w[0,scene.hand_index].numpy()
                    held_mask[i]=np.linalg.norm(rel-[0,0,.103])<=.045 and q[i,-2:].max()<.035
                    height[i]=float(cube[0,2])
        a=np.column_stack(((u[1:,:7]-q[:-1,:7])/CAP,np.where(u[1:,7]>=.02,1.,-1.))).astype(np.float32)
        assert float(np.abs(a).max())<1.00005
        a=np.clip(a,-1.,1.)
        picked=bool(held_mask[-1] and height[-1]>.10)
        tmp=dest/(mode+".partial.npz")
        np.savez_compressed(tmp,rgb=image,q=q,actions=a,frame=np.arange(len(q)),outcome_height=height,outcome_held=held_mask,
                            hand_pos_m=label_hand,hand_quat_wxyz=label_quat,cube_pos_m=label_cube,
                            picked=picked,split="train",layout_id=item["layout"],episode_id=eid,mode=mode,
                            target_xy_m=xy,offset_xy_m=offset.astype(np.float32),close_z_m=np.float32(.127),lift_target_z_m=np.float32(.127 if mode=="no_lift" else .32),
                            close_delay_ticks=delay,grasp_frame=grasp,lift_frame=lift,fork_frame=fork,
                            max_prefix_error=prefix_error,reused_round2_nominal=mode=="nominal")
        tmp.replace(dest/(mode+".npz"))
        print(eid, mode, picked, float(height[-1]), prefix_error,flush=True)


def summarize(item):
    rows=[]
    for mode in BRANCHES:
        p=OUT/item["episode"]/(mode+".npz")
        with np.load(p) as f:
            assert f["split"].item()=="train" and f["layout_id"].item()==item["layout"] and f["q"].shape[0]==f["actions"].shape[0]+1
            rows.append(dict(episode_id=item["episode"],layout_id=item["layout"],split="train",mode=mode,
                             path=str(p.relative_to(OUT)),picked=bool(f["picked"]),end_height=float(f["outcome_height"][-1]),
                             target_xy_m=f["target_xy_m"].tolist(),offset_xy_m=f["offset_xy_m"].tolist(),
                             ticks=len(f["q"]),max_prefix_error=float(f["max_prefix_error"])))
    assert rows[0]["picked"] and not rows[1]["picked"]
    dump(OUT/item["episode"]/"done.json",rows)
    return rows


def audit():
    """Independently validate branch alignment, leak-sensitive split integrity and physical labels."""
    rows=json.loads((OUT/"index.json").read_text())
    items=json.loads((OUT/"plan.json").read_text())
    traces={e["episode_id"]:e for e in json.loads((DATA/"index.json").read_text())}
    episodes={i["episode"] for i in items}
    assert len(episodes)==32 and len(rows)==len(episodes)*len(BRANCHES)
    excluded={e["layout_id"] for e in traces.values() if e["split"]!="train"}
    layouts={r["layout_id"] for r in rows}
    assert len(layouts)==32 and layouts.isdisjoint(excluded)
    geometries=json.loads((DATA/"plan.json").read_text())
    physical=lambda t: (*t["cube_offset_xy_m"],*t["pad_offset_xy_m"],t["wall_height_m"])
    included={physical(t) for t in geometries if t["episode_id"] in episodes}
    held_out={physical(t) for t in geometries if t["split"]!="train"}
    assert len(included)==len(layouts) and included.isdisjoint(held_out)
    totals={m:{"attempts":0,"picked":0} for m in BRANCHES}
    states=0
    for eid in episodes:
        assert traces[eid]["split"]=="train"
        with np.load(OUT/eid/"nominal.npz") as f:
            original={k:f[k] for k in ("rgb","q","actions","hand_pos_m","hand_quat_wxyz","cube_pos_m")}
        for mode in BRANCHES:
            with np.load(OUT/eid/(mode+".npz")) as f:
                fork=int(f["fork_frame"])
                im=f["rgb"]; pos=f["q"]; actions=f["actions"]
                assert im.dtype==np.uint8 and im.shape==(len(pos),6,64,64) and pos.shape[1]==9
                assert actions.shape==(len(pos)-1,8)
                assert float(abs(actions).max())<=1 and set(np.unique(actions[:,7])).issubset({-1.,1.})
                assert np.isfinite(pos).all() and np.isfinite(actions).all() and float(im[:,0].std())>5
                verify = {"rgb":im,"q":pos,"actions":actions,"hand_pos_m":f["hand_pos_m"],
                          "hand_quat_wxyz":f["hand_quat_wxyz"],"cube_pos_m":f["cube_pos_m"]}
                for k,v in verify.items():
                    n=fork-1 if k=="actions" else fork
                    assert np.array_equal(v[:n],original[k][:n]),(eid,mode,k)
                np.testing.assert_array_equal(f["outcome_height"],f["cube_pos_m"][:,2])
                picked=bool(f["outcome_held"][-1] and f["outcome_height"][-1]>.10)
                assert picked==bool(f["picked"])
                assert float(f["max_prefix_error"])<=1e-5
                totals[mode]["attempts"]+=1
                totals[mode]["picked"]+=int(picked)
                states+=len(pos)
    summary=dict(train_layouts=len(layouts),excluded_layout_overlap=0,excluded_physical_geometry_overlap=len(included & held_out),attempts=len(rows),total_states=states,
                 picked=sum(v["picked"] for v in totals.values()),by_branch=totals,
                 causal_alignment="actions[t] maps rgb/q[t] to rgb/q[t+1]",
                 sensor_measurements=["workspace RGB 64x64","wrist RGB 64x64","nine measured joints"],
                 supervision_only=["hand_pos_m","hand_quat_wxyz","cube_pos_m","outcome_height","outcome_held","picked"],
                 prefix_camera_source="unmodified round-2 frames up to first intervention; actual rendered branch frames thereafter",
                 provenance="32 nominal branches reused from verified round-2 scripted recordings; five new physical interventions per layout")
    dump(OUT/"audit.json",summary)
    print(json.dumps(summary))

def collect(workers):
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"logs").mkdir(exist_ok=True)
    items=plan()
    dump(OUT/"plan.json",items)
    def worker(item):
        if not (OUT/item["episode"]/"done.json").exists():
            for attempt in range(2):
                with (OUT/"logs"/(item["episode"]+".log")).open("a") as stream:
                    result=subprocess.run([sys.executable,"-u","-m","training.grasp_collect","--episode",item["episode"]],
                                          stdout=stream,stderr=subprocess.STDOUT,timeout=750)
                if result.returncode==0:
                    break
            if result.returncode:
                raise RuntimeError(item["episode"])
        return summarize(item)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows=[r for variants in pool.map(worker,items) for r in variants]
    dump(OUT/"index.json",rows)
    print("verified",len(rows),"branches",sum(r["picked"] for r in rows),"pickups",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--episode")
    parser.add_argument("--audit",action="store_true")
    args=parser.parse_args()
    if args.audit:
        audit()
    elif args.episode:
        from isaaclab.app import AppLauncher
        app=AppLauncher(headless=True,enable_cameras=True).app
        try:
            record(next(item for item in plan() if item["episode"]==args.episode))
        except BaseException:
            import traceback
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        app.close(wait_for_replicator=False,skip_cleanup=True)
    else:
        collect(args.workers)
