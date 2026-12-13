"""Isolated pose readback, strictly upstream of the first PLACE step."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

import cv2
import numpy as np
import torch

from training.fixture_b_zeroshot import scene_runner as engine
from training.fixture_b_zeroshot.common import ENV, PYTHON, seal
from training.revision_clearance.panel import Panel, PARENTS, ROOT, digest, read, require, verify, write
from training.revision_clearance.replicate import Replication
from training.revision_qualification.protocol import Study
from training.revision_qualification.record import traced_branch

OUT = ROOT / "outputs/revision-arrival-audit-20261212-v1"
REPORT = ROOT / "reports/revision-arrival-20261212"
STUDIES = {"coverage": Study("coverage"), "guide": Study("guide"),
           "design": Panel(), "replication": Replication()}
PINS = {**PARENTS, "design":"b4697523c059c6c25c632150c968375a4ef44a7ccc6a9862fed1332d061e2f57",
        "replication":"d4bf37538e55f12dc336a286193956978ecd16129e57243020eb43e987dd4c75"}


def parent(name):
    study = STUDIES[name]
    src = study.out
    verify(src, {"closed.json":PINS[name]})
    verify(src, {"evaluated.sha256.json":read(src/"closed.json")["evaluation"]})
    verify(src, read(src/"evaluated.sha256.json"))
    return study


def jobs():
    items = []
    for name in STUDIES:
        study = parent(name)
        for j in study.plan()["scenes"]:
            if (j["side"], j["lip"])==("left","far"):
                items.append([name,j["scene_id"]])
    require(len(items)==len(set(s for _,s in items))==21, "Unexpected inventory")
    return items


def compare(src, dest, tid):
    trace = Path("audit/instrumentation")/tid
    gt = Path("audit/trials")/tid/"ground-truth.json"
    before, after = [read(p/trace/"trace.json") for p in (src,dest)]
    require(before["place"]==after["place"] and before["decision_hash"]==after["decision_hash"],
            "PLACE mismatch")
    ticks = [v["tick"] for v in before["frames"]]
    require(len(ticks)==4 and ticks==[v["tick"] for v in after["frames"]], "Misaligned frames")
    require(read(src/gt)["verdict"]==read(dest/gt)["verdict"], "Verdict mismatch")
    for file in (trace/"sensors.npz",Path("trials")/tid/"encoders.npz"):
        with np.load(src/file) as a, np.load(dest/file) as b:
            require(set(a.files)==set(b.files) and all(np.array_equal(a[k],b[k]) for k in a),"Joint drift")
    with np.load(src/trace/"sensors.npz") as log, np.load(src/"trials"/tid/"encoders.npz") as enc:
        require(ticks[2]==log["ticks"][0] and np.array_equal(enc["q_arrival_hist"][-1],log["q_place"][0]),
                "Arrival must precede the first PLACE command")
    return ticks[2]


def worker(index):
    verify(OUT,read(OUT/"plan.sha256.json"))
    plan = read(OUT/"plan.json")
    verify(ROOT,plan["sources"])
    name,sid = plan["jobs"][index]
    study = parent(name)
    src = study.out
    schedule = study.plan()
    decision,_ = study.choices(schedule)
    job, = [j for j in schedule["scenes"] if j["scene_id"]==sid]
    dest = OUT/sid
    dest.mkdir()
    (dest/"interventions").mkdir()
    for filename in [f"capture-{sid}.json",f"screws-capture-{sid}.json"]:
        f = src/"interventions"/filename
        if f.exists():
            shutil.copyfile(f,dest/"interventions"/filename)
    engine.OUT = dest
    engine.write = engine.atomic_write = write
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    from isaaclab.app import AppLauncher
    launcher = AppLauncher(headless=True,enable_cameras=True,
        kit_args="--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false")
    runner = (engine.FixtureBRunner(schedule,job) if name=="coverage" else
              study.config.build_runner(engine,schedule,job,dest,"execute"))
    raw = runner.observe
    data = {}
    for cmd in job["order"]:
        tid = job["branches"][str(cmd)]
        a = src/"audit/instrumentation"/tid
        verify(a,read(a/"trace.json")["files"])
        verify(src,read(src/"audit/attempts"/tid/"receipt.json")["files_sha256"])
        def image(file):
            return cv2.cvtColor(cv2.imread(str(file)),cv2.COLOR_BGR2RGB)
        reset = {v:image(a/f"reset-{v}.png") for v in ("workspace","wrist")}
        lift = image(src/"trials"/tid/"lift-wrist.png")
        events = []
        def observe():
            rgb,q = raw()
            events.append(runner.scene.step_index)
            if len(events)==1:
                rgb.update(reset)
            elif len(events)==2:
                rgb["wrist"] = lift
            elif len(events)==3:
                state = runner.scene.payload.data.root_link_state_w[0,:7]
                data[tid] = dict(tick=events[-1],pose=state.detach().cpu().tolist())
            return rgb,q
        runner.observe = observe
        traced_branch(runner,job,cmd,study.start(job),decision,dest)
        require(data[tid]["tick"]==compare(src,dest,tid),"Wrong tick")
        if name!="coverage":
            file = Path("interventions")/f"grasp-{tid}.json"
            require(read(src/file)==read(dest/file),"Pickup samples changed")
    write(dest/"arrival.json",data)


def launch(i):
    with (OUT/f"{i}.log").open("xb") as log:
        proc = subprocess.run([PYTHON,"-B","-u","-m","training.revision_arrival.replay",str(i)],
                              cwd=ROOT,env=os.environ|ENV,stdout=log,stderr=subprocess.STDOUT)
    require(proc.returncode==0, f"Failed index {i}")
    print("Matched",i,flush=True)


def run():
    items = jobs()
    sources = [Path(__file__).resolve().relative_to(ROOT),Path("plans/revision-arrival-audit.md"),
               Path("training/rack_skills.py"),Path("training/fixture_b_zeroshot/scene_runner.py"),
               Path("training/world_model/models.py"),Path("training/guide_reversal/model_eval.py")]
    OUT.mkdir()
    write(OUT/"plan.json",dict(jobs=items,sources=seal(ROOT,sources),parents={k:PINS[k] for k in STUDIES}))
    write(OUT/"plan.sha256.json",seal(OUT,["plan.json"]))
    launch(0)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for k in range(1,len(items),2):
            list(pool.map(launch,[k,k+1]))
    write(OUT/"complete.json",seal(OUT,["plan.sha256.json",*(sid+"/arrival.json" for _,sid in items)]))


if __name__=="__main__":
    if len(sys.argv)==1:
        run()
    else:
        try:
            worker(int(sys.argv[1]))
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        sys.stdout.flush()
        os._exit(0)
