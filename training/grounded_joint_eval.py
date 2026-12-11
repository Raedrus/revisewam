"""Dev selection and physically scored normal-reset evaluation for the grounded joint model."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs/grasp_grounded_round5"
DEFAULT=dict(cost_scale=28000.,effort=.00005,native_weight=.12)

def read(p):return json.loads(p.read_text())

def protocol():
    from .online_pickup import write
    from .grasp_eval import geometry
    from .confirmation_layouts import confirmation_layouts
    old=read(ROOT/"outputs/task1_rig2/plan.json")+confirmation_layouts()+read(ROOT/"outputs/grasp_online_round4/protocol.json")["final_layouts"]
    for group in read(ROOT/"outputs/grasp_round3/eval/protocol.json")["layouts"].values():old+=group
    used={geometry(i) for i in old}
    layouts={}
    for stage,n,seed in (("dev",6,72704001),("final",16,92483017)):
        rng=random.Random(seed);items=[]
        for i in range(n):
            item=dict(layout_id=f"{stage}_{i+1:02}",cube_offset_xy_m=[rng.uniform(-.03,.03) for _ in range(2)],
                      pad_offset_xy_m=[rng.uniform(-.03,.03) for _ in range(2)],wall_height_m=rng.uniform(.08,.14))
            assert geometry(item) not in used
            used.add(geometry(item));items.append(item)
        layouts[stage]=items
    obj=dict(layouts=layouts,ticks=300,hz=30,primary="sustained pickup and held during final 15 ticks",threshold=12,
             selection="Tune only on development. Compare frozen policy and original round4 online model on same 16 reset layouts. Show layout 01.",
             sensor_inputs="two camera histories and measured joint positions; robot kinematics computed exclusively from joint angles")
    p=OUT/"protocol.json"
    if p.exists():assert read(p)==obj
    else:write(p,obj)

def receipt(tag,split,cfg):
    from .grounded_joint_model import BASE,VIS
    from .online_pickup import sha,write
    p=OUT/"runs"/tag/"model.json"
    files=[BASE,VIS,OUT/"physical_head.npz",ROOT/"training/grounded_joint_model.py",ROOT/"training/grounded_joint_eval.py",
           ROOT/"training/grasp_native.py",ROOT/"training/grasp_eval.py",ROOT/"training/grasp_model.py",OUT/"protocol.json",ROOT/"training/round2.py",ROOT/"sim/cameras.py",ROOT/"sim/workspace_mount.py",ROOT/"sim/wrist_mount.py"]
    val=dict(tag=tag,config=cfg,files={str(f.relative_to(ROOT)):sha(f) for f in files})
    if p.exists():assert read(p)==val,"frozen files changed"
    else:
        write(p,val)
        (p.parent/"model_source.py.txt").write_bytes((ROOT/"training/grounded_joint_model.py").read_bytes())
    return val

def one(tag,split,index,cfg,rec):
    from . import grasp_eval as ev
    from .grounded_joint_model import GroundedJointPolicy,BASE
    import torch
    layout=read(OUT/"protocol.json")["layouts"][split][index]
    args=SimpleNamespace(run=tag,mode="native",split=split,checkpoint=BASE)
    orig=ev.make_policy
    def factory(mode,ck):
        if cfg.get("baseline"):return orig(mode,ck)
        torch.manual_seed(ev.POLICY_SEED)
        return GroundedJointPolicy(cfg)
    with patch.object(ev,"OUT",OUT/"evaluation"),patch.object(ev,"make_policy",factory):
        return ev.run_one(args,layout,rec)

def run():
    p=argparse.ArgumentParser()
    p.add_argument("command",choices=("protocol","panel","one"));p.add_argument("--tag",default="v1")
    p.add_argument("--split",default="dev");p.add_argument("--ids",default="0,1,2,3,4,5")
    p.add_argument("--index",type=int);p.add_argument("--config",default="{}");p.add_argument("--workers",type=int,default=2)
    a=p.parse_args()
    if a.command=="protocol":protocol();return
    cfg=DEFAULT|json.loads(a.config)
    if a.command=="one":
        from isaaclab.app import AppLauncher
        app=AppLauncher(headless=True,enable_cameras=True).app
        try:one(a.tag,a.split,a.index,cfg,read(OUT/"runs"/a.tag/"model.json"))
        except BaseException:
            import traceback
            traceback.print_exc();sys.stderr.flush();os._exit(1)
        app.close(wait_for_replicator=False,skip_cleanup=True)
        return
    rec=receipt(a.tag,a.split,cfg)
    layouts=read(OUT/"protocol.json")["layouts"][a.split]
    ids=list(range(len(layouts))) if a.ids=="all" else [int(i) for i in a.ids.split(",")]
    dest=OUT/"evaluation"/a.tag/"native"/a.split;dest.mkdir(parents=True,exist_ok=True)
    def work(i):
        label=layouts[i]["layout_id"];f=dest/label/"result.json"
        if not f.is_file():
            with (dest/(label+".log")).open("a") as log:
                subprocess.run([sys.executable,"-u","-m","training.grounded_joint_eval","one","--tag",a.tag,"--split",a.split,"--index",str(i),"--config",a.config],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=600)
        r=read(f)
        assert r["freeze"]==rec and not r["reference_prefix"]
        if "annotation_invariance" in r:assert r["annotation_invariance"]["max_abs_joint_target_change"]==0
        print(label,r["score"],flush=True)
        return r
    with ThreadPoolExecutor(max_workers=a.workers) as pool:list(pool.map(work,ids))

if __name__=="__main__":run()
