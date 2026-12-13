"""One fresh simulator per start and phase. No replacement of attempted commands."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
import subprocess
import sys
import time
import traceback

from training.fixture_b_zeroshot.common import ENV, PYTHON
from training.revision_study.receipts import write
from .protocol import ROOT, Study, read, require


def worker(study, phase, index):
    import cv2
    import torch
    from training.fixture_b_zeroshot import scene_runner as engine
    from .record import traced_branch
    out = study.out
    plan = study.plan()
    job = plan["scenes"][index]
    scene = job["scene_id"]
    if phase == "capture":
        require(not (out/"decisions-issued.json").exists() and not (out/"starts"/scene).exists(),
                "Capture closed")
    else:
        decision_hash, _ = study.choices(plan)
        check = read(out/"independent-readback.json")
        require(check["decision_hash"]==decision_hash and check["exact"], "Missing readback")
        for tid in job["branches"].values():
            require(not any((out/k/tid).exists() for k in ("audit/attempts","audit/instrumentation","trials")),
                    "Ambiguous previous attempt")
    # A private interpreter redirects only the runner's output and receipt writer.
    engine.OUT = out
    engine.write = engine.atomic_write = write
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    from isaaclab.app import AppLauncher
    launcher = AppLauncher(headless=True, enable_cameras=True,
        kit_args="--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false")
    if study.name == "coverage":
        runner = engine.FixtureBRunner(plan,job)
    else:
        runner = study.config.build_runner(engine,plan,job,out,phase)
    if phase == "capture":
        runner.capture_start(out/"starts"/scene)
        study.start(job)
    else:
        for cmd in job["order"]:
            traced_branch(runner,job,cmd,study.start(job),decision_hash,out)
    print(phase,scene,"complete",flush=True)


def launch(study, phase, index):
    started = time.time_ns()
    path = study.out/"logs"/f"{phase}-{index:02d}-{started}.log"
    with path.open("xb") as stream:
        proc = subprocess.run([PYTHON,"-B","-u","-m",__spec__.name,study.name,phase,str(index)],
                              env=os.environ | ENV,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
    write(path.with_suffix(".json"), dict(phase=phase,index=index,start_ns=started,end_ns=time.time_ns(),
                                           returncode=proc.returncode,log=path.name))
    if proc.returncode:
        raise RuntimeError(f"{path} failed\n"+'\n'.join(path.read_text(errors="replace").splitlines()[-22:]))
    print(phase,index,"complete",flush=True)


def batch(study,phase):
    plan = study.plan()
    if phase=="execute":
        study.choices(plan)
    pending=[]
    for i,job in enumerate(plan["scenes"]):
        if phase=="capture":
            if (study.out/"starts"/job["scene_id"]).exists():
                study.start(job)
                continue
        else:
            traces = [study.out/"audit/instrumentation"/tid for tid in job["branches"].values()]
            if all((p/"trace.json").is_file() for p in traces):
                continue
            require(not any(p.exists() for p in traces), "Incomplete attempt, do not repeat")
        pending.append(i)
    if pending:
        launch(study,phase,pending[0])
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i in range(1,len(pending),2):
            tasks=[pool.submit(launch,study,phase,j) for j in pending[i:i+2]]
            for task in tasks:
                task.result()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study")
    parser.add_argument("phase", choices=["plan","capture","execute"])
    parser.add_argument("index",type=int,nargs="?")
    args=parser.parse_args()
    study=Study(args.study)
    if args.phase=="plan":
        print("Precommitted",len(study.precommit()["scenes"]),"starts")
    elif args.index is None:
        batch(study,args.phase)
    else:
        try:
            worker(study,args.phase,args.index)
        except BaseException:
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(1)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
