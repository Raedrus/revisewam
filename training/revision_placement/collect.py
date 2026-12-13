"""Precommitted matched placement practice, isolated from upstream policy commands."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback
from unittest.mock import patch

from training.fixture_b_zeroshot.common import ENV, PYTHON, GOAL, seal
from training.revision_study.receipts import write, publish, verify, digest
from training.revision_discovery.data import ROOT, require, read

OUT = ROOT/"outputs/revision-placement-20261212-v1"
REPORT = ROOT/"reports/revision-placement-20261212"
PLAN = ROOT/"plans/revision-placement.md"
CODE = Path(__file__).resolve().parent
PARENT = ROOT/"outputs/revision-grip-20261212-v1"
STAGES = {"qualify":(477001,3),"train":(477002,6),"development":(477003,3)}
HOLDS = (-21,2,-12,12)


def key(*parts):
    return sha256(repr((OUT.name,*parts)).encode()).hexdigest()[:20]


def design():
    parent = read(PARENT/"manifest.json")
    stages = {}
    for phase,(seed,n) in STAGES.items():
        rng = random.Random(seed)
        jobs = []
        for b in range(n):
            jitter = [round(rng.uniform(-v,v),4) for v in (2,3,4)]
            fixtures = ["A","B"]
            rng.shuffle(fixtures)
            for f in fixtures:
                sid = key(phase,b,f)
                order = list(HOLDS)
                rng.shuffle(order)
                jobs.append(dict(scene_id=sid,session_id=key(phase,b),fixture=f,reset=b,
                    reset_jitter=jitter,carry_goal_pose=GOAL["left"],pickup_condition="free",stop_gap_mm=None,
                    side="left",lip="near",order=order,branches={str(h):key(sid,h) for h in HOLDS}))
        stages[phase] = jobs
    return dict(stages=stages,capture=parent["capture"],breakaway=parent["breakaway"])


def precommit():
    verify(PARENT,{"closed.json":"0b7f6af9f728928412e7b70385ebb1476094aa277e6edc4b02300c7ec3197c18"})
    verify(PARENT,read(PARENT/"precommit.sha256.json"))
    sources = read(PARENT/"precommit.json")["sources"]
    verify(ROOT,sources)
    files = [CODE/"collect.py",CODE/"grade.py",PLAN,PARENT/"manifest.json",PARENT/"closed.json",
             ROOT/"training/rack_skills.py",ROOT/"sim/rack_scene.py",ROOT/"training/fixture_b_zeroshot/scene_runner.py",
             ROOT/"training/revision_qualification/record.py",ROOT/"training/fixture_seat_evaluation/terminal.py",
             REPORT/"parent-v1.11.sha256"]
    sources = sources|seal(ROOT,[p.relative_to(ROOT) for p in files])
    plan = design()
    old = set()
    for path in (PARENT/"manifest.json",*list((ROOT/"outputs").glob("revision-*/manifest.json"))):
        for r in read(path).get("scenes",[]):
            if "reset_jitter" in r:
                old.add(tuple(r["reset_jitter"]))
    jitters = {tuple(j["reset_jitter"]) for items in plan["stages"].values() for j in items}
    require(len(jitters)==12 and not old.intersection(jitters),"Overlapping reset")
    OUT.mkdir(exist_ok=False)
    write(OUT/"manifest.json",plan)
    publish(OUT/"master.md",(ROOT/"REVISEWAM_ARCHITECTURE_MASTER.md").read_bytes())
    write(OUT/"precommit.json",dict(sources=sources,architecture=digest(OUT/"master.md"),
          manifest=digest(OUT/"manifest.json"),time_ns=time.time_ns(),seeds=STAGES))
    write(OUT/"lock.json",seal(OUT,["manifest.json","master.md","precommit.json"]))


def load(phase):
    verify(OUT,read(OUT/"lock.json"))
    verify(ROOT,read(OUT/"precommit.json")["sources"])
    plan = read(OUT/"manifest.json")
    require(plan==design(),"Plan drift")
    if phase!="qualify":
        require(read(OUT/"qualify/grade.json")["passed"],"Qualification failed")
        verify(OUT/"qualify",read(OUT/"qualify/closed.json"))
    if phase=="development":
        verify(OUT,read(OUT/"fit.json"))
    return plan,plan["stages"][phase]


def make_runner(engine,plan,j):
    from sim import rack_scene
    from pxr import Usd,UsdGeom
    from training.rack_skills import execute_grasp
    original_spawn = rack_scene.RackScene._spawn_fixture
    original_box = rack_scene.fixed_box
    def spawn(scene):
        scene.fixture = j["fixture"]
        original_spawn(scene)
    def box(path,size,center,color):
        if j["fixture"]=="A" and path.rsplit("/",1)[-1] in ("LipPost","LipLedge"):
            center = (.348,*center[1:])
        original_box(path,size,center,color)
    with patch.object(rack_scene.RackScene,"_spawn_fixture",spawn),patch.object(rack_scene,"fixed_box",box):
        runner = engine.FixtureBRunner(plan,j)
    # Use the original straight pickup for preparation, with no slide. CARRY and PLACE are unchanged.
    runner.breakaway = lambda sense,step,xyz,axis,h,stroke,jaw: execute_grasp(sense,step,xyz,axis,h)
    stage = runner.scene.sim.get_initial_stage()
    geom = {}
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(),[UsdGeom.Tokens.default_],useExtentsHint=False)
    for k in ("Body","Seat","LipPost","LipLedge","GuideNearL","GuideFarR"):
        bounds = cache.ComputeWorldBound(stage.GetPrimAtPath("/World/Fixture/"+k)).ComputeAlignedRange()
        geom[k] = [list(bounds.GetMin()),list(bounds.GetMax())]
    check_geometry(j,geom)
    return runner,geom


def check_geometry(j,geom):
    a = j["fixture"]=="A"
    for k,x in (("LipPost",8 if a else 12),("LipLedge",8 if a else 12),("GuideNearL",35 if a else 38),
                ("GuideFarR",-35 if a else -38),("Seat",0)):
        require(abs(1000*(sum(p[0] for p in geom[k])*.5-.340)-x)<.01,"Geometry drift "+k)
    low,high = geom["Body"]
    require(abs(1000*(high[0]-low[0])-(132 if a else 142))<.01,"Body mismatch")


def worker(phase,index):
    import torch
    import cv2
    from training.fixture_b_zeroshot import scene_runner as engine
    from training.revision_qualification.record import traced_branch
    plan,jobs = load(phase)
    j = jobs[index]
    folder = OUT/phase
    engine.OUT = folder
    engine.write = engine.atomic_write = write
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    from isaaclab.app import AppLauncher
    launcher = AppLauncher(headless=True,enable_cameras=True,
        kit_args="--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false")
    runner,geom = make_runner(engine,plan,j)
    sid = j["scene_id"]
    start = folder/"starts"/sid
    write(folder/"layout"/f"{sid}.json",geom)
    runner.capture_start(start)
    for h in j["order"]:
        traced_branch(runner,j,h,start,digest(OUT/"lock.json"),folder)
    print("complete",sid,flush=True)


def run(phase):
    _,jobs = load(phase)
    folder = OUT/phase
    (folder/"logs").mkdir(parents=True,exist_ok=True)
    def launch(i):
        job = jobs[i]
        paths = [folder/"audit/instrumentation"/tid/"trace.json" for tid in job["branches"].values()]
        if all(x.is_file() for x in paths):
            return
        require(not any(x.parent.exists() for x in paths),"An attempt already exists")
        log = folder/"logs"/f"{i:02d}-{time.time_ns()}.log"
        with log.open("xb") as stream:
            proc = subprocess.run([PYTHON,"-B","-u","-m","training.revision_placement.collect",phase,str(i)],
                    env=os.environ|ENV,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        require(proc.returncode==0,f"Worker failed. See {log}")
        print(phase,i,"complete",flush=True)
    launch(0)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(launch,range(1,len(jobs))))


if __name__=="__main__":
    arg = sys.argv[1]
    if arg=="plan":
        precommit()
    elif len(sys.argv)==2:
        run(arg)
    else:
        try:
            worker(arg,int(sys.argv[2]))
        except BaseException:
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(1)
        sys.stdout.flush()
        os._exit(0)
