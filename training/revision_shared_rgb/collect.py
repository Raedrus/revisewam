"""Paired sensor-input intervention. All skills and later observations stay live."""
import os,sys,subprocess,time,traceback
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
from training.fixture_b_zeroshot.common import ENV,PYTHON
from .protocol import ROOT,OUT,checked,branch,verify,read,write,digest,require,publish,hashes


def first_view(original,start,mode,folder):
    import cv2
    from training.revision_sliding.audit import camera
    supplied={k:camera(start/f"start-{k}.png") for k in ("workspace","wrist")}
    def observe():
        rgb,q=original()
        if observe.count==0:
            for k in supplied:
                success,data=cv2.imencode(".png",cv2.cvtColor(rgb[k],cv2.COLOR_RGB2BGR))
                require(success,"Live capture failed")
                publish(folder/(k+".png"),data.tobytes())
            if mode=="shared":
                rgb=rgb|supplied
            write(folder/"receipt.json",hashes(folder.glob("*.png"),folder))
        observe.count+=1
        return rgb,q
    observe.count=0
    return observe


def worker(phase,index):
    import cv2,torch
    from training.fixture_b_zeroshot import scene_runner as engine
    from training.revision_io_repeat.study import build_runner
    from training.revision_qualification.record import traced_branch
    m=checked()
    j=m["scenes"][index]
    engine.OUT=OUT
    engine.write=engine.atomic_write=write
    start=OUT/"starts"/j["scene_id"]
    if phase=="execute":
        verify(OUT,read(OUT/"decisions.sha256.json"))
        sha=digest(OUT/"decisions.sha256.json")
        require(read(OUT/"readback.json")["seal"]==sha,"Missing replay")
        verify(start,read(start/"receipt.json"))
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    from isaaclab.app import AppLauncher
    launcher=AppLauncher(headless=True,enable_cameras=True,
        kit_args="--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false")
    runner=build_runner(engine,m,j,OUT,phase)
    if phase=="capture":
        runner.capture_start(start)
        return
    for job in j["jobs"]:
        tid=job["trial"]
        require(not (OUT/"audit/attempts"/tid).exists(),"Already attempted")
        runner.job=branch(j,job)
        observe=first_view(runner.observe,start,job["mode"],OUT/"live"/tid)
        with patch.object(runner,"observe",observe):
            traced_branch(runner,runner.job,job["command"],start,sha,OUT)
        require(observe.count==4,"Unexpected frame count")
        print("recorded",tid,flush=True)


def batch(phase,n):
    require(phase in ("capture","execute"),"Wrong phase")
    m=checked()
    pending=[]
    for j in m["scenes"]:
        if phase=="capture":
            files=[OUT/"starts"/j["scene_id"]/"receipt.json"]
        else:
            files=[OUT/"audit/instrumentation"/job["trial"]/"trace.json" for job in j["jobs"]]
        if all(p.is_file() for p in files):
            continue
        require(not any(p.parent.exists() for p in files),"Preserve partial session")
        pending.append(j["reset"])
    def launch(i):
        t=time.time_ns()
        path=OUT/"logs"/f"{phase}-{i:02d}-{t}.log"
        path.parent.mkdir(exist_ok=True)
        with path.open("xb") as f:
            r=subprocess.run([PYTHON,"-B","-u","-m",__spec__.name,"worker",phase,str(i)],
                             cwd=ROOT,env=os.environ|ENV,stdout=f,stderr=subprocess.STDOUT)
        write(path.with_suffix(".json"),dict(index=i,phase=phase,start=t,end=time.time_ns(),code=r.returncode))
        require(r.returncode==0,str(path))
        print(phase,i,"finished",flush=True)
    with ThreadPoolExecutor(max_workers=n) as pool:
        for i in range(0,len(pending),n):
            list(pool.map(launch,pending[i:i+n]))


if __name__=="__main__":
    if sys.argv[1]=="worker":
        try:
            worker(sys.argv[2],int(sys.argv[3]))
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)
    else:
        batch(sys.argv[1],int(sys.argv[2]))
