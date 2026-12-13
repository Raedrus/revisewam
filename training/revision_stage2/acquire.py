"""Independent simulator processes. Redirect only the historical runner's output paths."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
import subprocess
import sys
import time
import traceback

from training.fixture_b_zeroshot.common import ENV, PYTHON
from training.revision_study.receipts import write
from .protocol import OUT, ROOT, precommit, read, verified_choices, verify_plan, verify_start


def worker(phase, index):
    import cv2
    import torch
    from training.fixture_b_zeroshot import scene_runner as engine
    manifest = verify_plan()
    job = manifest["scenes"][index]
    scene = job["scene_id"]
    if phase == "capture":
        if (OUT / "decisions-issued.json").exists() or (OUT/"starts"/scene).exists():
            raise ValueError("Start capture closed or already present")
    else:
        decision_hash, _ = verified_choices(manifest)
        if read(OUT/"independent-readback.json")["decision_hash"] != decision_hash:
            raise ValueError("Independent readback required")
        if any((OUT/"audit/attempts"/tid).exists() for tid in job["branches"].values()):
            raise ValueError("Execution already attempted")
    # All file-writing methods resolve these globals in this private interpreter only.
    engine.OUT = OUT
    engine.write = engine.atomic_write = write
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    from isaaclab.app import AppLauncher
    launcher = AppLauncher(headless=True, enable_cameras=True,
        kit_args="--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false")
    runner = engine.FixtureBRunner(manifest, job)
    if phase == "capture":
        runner.capture_start(OUT/"starts"/scene)
        verify_start(job)
    else:
        start = verify_start(job)
        for cmd in job["order"]:
            runner.execute(cmd, start, decision_hash)
    print(phase, scene, "complete", flush=True)


def launch(phase, index):
    name = f"{phase}-{index:02d}-{time.time_ns()}"
    log = OUT/"logs"/(name+".log")
    started = time.time_ns()
    with log.open("xb") as stream:
        result = subprocess.run([PYTHON, "-B", "-u", "-m", "training.revision_stage2.acquire", phase, str(index)],
                        env=os.environ | ENV, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    write(log.with_suffix(".json"), dict(phase=phase, index=index, start_ns=started, end_ns=time.time_ns(),
                                         returncode=result.returncode, log=log.name))
    if result.returncode:
        raise RuntimeError(f"{log} failed\n"+'\n'.join(log.read_text(errors="replace").splitlines()[-20:]))
    print(phase,index,"complete",flush=True)


def batch(phase):
    manifest = verify_plan()
    if phase == "execute":
        verified_choices(manifest)
    indices = []
    for i, job in enumerate(manifest["scenes"]):
        if phase == "capture":
            if (OUT/"starts"/job["scene_id"]).exists():
                verify_start(job)
                continue
        else:
            attempts = [OUT/"audit/attempts"/t for t in job["branches"].values()]
            if all((a/"receipt.json").is_file() for a in attempts):
                continue
            if any(a.exists() for a in attempts):
                raise ValueError("Ambiguous execution, do not repeat")
        indices.append(i)
    if indices:
        launch(phase,indices[0])
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i in range(1,len(indices),2):
            futures = [pool.submit(launch,phase,j) for j in indices[i:i+2]]
            for future in futures:
                future.result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["plan","capture","execute"])
    parser.add_argument("index",type=int,nargs="?")
    args=parser.parse_args()
    if args.phase == "plan":
        print("Fresh starts:",len(precommit()["scenes"]))
    elif args.index is None:
        batch(args.phase)
    else:
        try:
            worker(args.phase,args.index)
        except BaseException:
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(1)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
