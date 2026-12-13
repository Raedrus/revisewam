"""Fresh reliability probes. Stop immediately after CARRY. No grade channel."""
import sys,subprocess,time,traceback,os
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from training.fixture_b_zeroshot.common import PYTHON,ENV
from training.revision_adaptation.practice import save_arrays,save_rgb
from training.revision_adaptation.guard import camera,no_files
from .protocol import (CAL,ROOT,calibration,require,read,write,hashes,verify,digest)


def control(views,q,move,sense,lift,cmd,grasp,offset,config):
    from training.rack_skills import localize_rack_scene,execute_carry
    loc=localize_rack_scene(*views,q)
    g=grasp(sense,move,loc["tab_xyz"],loc["tab_axis"],cmd,config["stroke_mm"],config["light_jaw_target_mm"])
    require(g["lifted"],"Calibration pickup failed")
    img,joints=lift()
    corr=offset((None,img,joints))
    carry=execute_carry(sense,move,loc["nest_xy"],loc["rack_axis"],corr)
    require(carry["arrived"],"Calibration transport failed")
    return float(corr)


def record(runner,start,job):
    import torch
    folder=CAL/"trials"/job["trial"]
    folder.mkdir(parents=True)
    write(folder/"begin.json",dict(started=time.time_ns(),seal=digest(CAL/"issued.json"),job=job))
    live,q=runner.reset()
    save_rgb(folder,"live",live)
    with np.load(start/"encoders.npz") as z:
        require(np.array_equal(q,z["q_start"]),"Joint mismatch")
    views=[camera(start/f"start-{k}.png") for k in ("workspace","wrist")]
    history=[q]
    targets=[]
    boundary=[]
    def step(a):
        targets.append(np.asarray(a).copy())
        runner.scene.step(torch.as_tensor(a,dtype=torch.float32,device=runner.rest.device).reshape(1,9),render=False)
        history.append(runner.scene.robot.data.joint_pos[0].detach().cpu().numpy().copy())
    def sense():
        return None,None,history[-1]
    def lift():
        frames,x=runner.observe()
        require(np.array_equal(x,history[-1]),"Lift timing")
        save_rgb(folder,"lift",frames)
        boundary.append(len(targets))
        return frames["wrist"],x
    corr=control(views,q,step,sense,lift,job["command"],runner.breakaway,runner.held_offset,runner.cfg)
    arrival,qa=runner.observe()
    require(np.array_equal(qa,history[-1]),"Arrival timing")
    save_rgb(folder,"arrival",arrival)
    save_arrays(folder/"encoders.npz",q_start=q,history=np.stack(history),targets=np.stack(targets),
                q_arrival_hist=np.stack(history[-4:]))
    write(folder/"end.json",dict(ended=time.time_ns(),lift=boundary,correction=corr))
    write(folder/"receipt.json",hashes(folder.glob("*"),folder))


def worker(phase,i):
    import torch,cv2
    from training.fixture_b_zeroshot import scene_runner as engine
    from .setup import build_runner
    m=calibration()
    j=m["scenes"][i]
    folder=CAL/"starts"/j["scene_id"]
    if phase=="execute":
        verify(CAL,read(CAL/"issued.json"))
        verify(folder,read(folder/"receipt.json"))
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    from isaaclab.app import AppLauncher
    launcher=AppLauncher(headless=True,enable_cameras=True,
        kit_args="--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false")
    runner=build_runner(engine,m,j,CAL,phase)
    if phase=="capture":
        views,q=runner.reset()
        folder.mkdir(parents=True)
        save_rgb(folder,"start",views)
        save_arrays(folder/"encoders.npz",q_start=q)
        write(folder/"receipt.json",hashes(folder.glob("*"),folder))
        return
    for job in j["jobs"]:
        record(runner,folder,job)


def batch(phase):
    spec=calibration()
    require(phase in ("capture","execute"),"Phase")
    if phase=="execute":
        verify(CAL,read(CAL/"issued.json"))
    def launch(i):
        t=time.time_ns()
        path=CAL/"logs"/f"{phase}-{i:02d}-{t}.log"
        path.parent.mkdir(exist_ok=True)
        with path.open("xb") as f:
            run=subprocess.run([PYTHON,"-B","-u","-m",__spec__.name,"worker",phase,str(i)],
                               cwd=ROOT,env=os.environ|ENV,stdout=f,stderr=subprocess.STDOUT)
        write(path.with_suffix(".json"),dict(index=i,phase=phase,start=t,end=time.time_ns(),code=run.returncode))
        require(run.returncode==0,str(path))
        print(phase,i,"complete",flush=True)
    todo=[]
    for j in spec["scenes"]:
        dirs=[CAL/"starts"/j["scene_id"]] if phase=="capture" else [CAL/"trials"/x["trial"] for x in j["jobs"]]
        if all((p/"receipt.json").exists() for p in dirs):
            continue
        require(not any(p.exists() for p in dirs),"Partial session")
        todo.append(j["reset"])
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i in range(0,len(todo),2):
            list(pool.map(launch,todo[i:i+2]))
    if phase=="capture":
        files=[]
        for j in spec["scenes"]:
            sid=j["scene_id"]
            folder=CAL/"starts"/sid
            verify(folder,read(folder/"receipt.json"))
            files.extend([folder/"receipt.json",CAL/"interventions"/f"capture-{sid}.json",
                          CAL/"audit/support"/f"capture-{sid}.json"])
        write(CAL/"issued.json",hashes(files,CAL))


def replay(start,folder,job,config,grasp,offset):
    verify(folder,read(folder/"receipt.json"))
    log=read(folder/"end.json")
    views=[camera(start/f"start-{k}.png") for k in ("workspace","wrist")]
    wrist=camera(folder/"lift-wrist.png")
    with np.load(folder/"encoders.npz") as x,np.load(start/"encoders.npz") as y:
        h,t=x["history"],x["targets"]
        require(np.array_equal(h[0],y["q_start"]) and np.array_equal(h[-4:],x["q_arrival_hist"])
            and len(t)+1==len(h),"Replay timing")
    i=0
    def sense():
        return None,None,h[i]
    def step(cmd):
        nonlocal i
        require(np.array_equal(cmd,t[i]),"Motor mismatch")
        i+=1
    def lift():
        require([i]==log["lift"],"Lift timing")
        return wrist,h[i]
    with no_files():
        corr=control(views,h[0],step,sense,lift,job["command"],grasp,offset,config)
    require(i==len(t) and corr==log["correction"],"Calibration replay mismatch")
    return log["lift"][0],i-log["lift"][0]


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
        batch(sys.argv[1])
