"""One-time continuation of never-started dev commands following a SIGTERM."""
import os,sys,subprocess,traceback
from .collect import checked,ENV,PYTHON
from .common import OUT,ROOT,HERE,read,write,require,verify,hashes,digest
root=OUT/"dev"


def register():
    m=checked("dev")
    interrupted=[]
    pending=[]
    preserved=[]
    for j in m["scenes"]:
        for c in j["order"]:
            t=j["branches"][str(c)]
            a=root/"audit/attempts"/t
            d=root/"audit/instrumentation"/t
            if not a.exists():
                require(not d.exists() and j["replica"]==3 and j["reset"]>=3,"Unexpected gap")
                pending.append(t)
            elif not (d/"trace.json").exists():
                interrupted.append(t)
            for folder in (a,d,root/"trials"/t,root/"audit/trials"/t,root/"scoring"/t):
                preserved.extend(p for p in folder.glob("*") if p.is_file())
    require((len(interrupted),len(pending))==(3,6),"Different interruption")
    write(root/"continuation.json",dict(interrupted=interrupted,pending=pending,
          files=hashes(preserved+[HERE/"continuation.py",root/"decisions.sha256.json",OUT/"ablations.json"]),
          reason="SIGTERM 143. Keep incomplete attempts. Execute only six unstarted IDs in new sessions."))


def worker(i):
    import cv2,torch
    from training.fixture_b_zeroshot import scene_runner as engine
    from training.revision_io_repeat.study import build_runner
    from training.revision_qualification.record import traced_branch
    m=checked("dev")
    spec=read(root/"continuation.json")
    verify(ROOT,spec["files"])
    verify(root,read(root/"decisions.sha256.json"))
    sha=digest(root/"decisions.sha256.json")
    require(read(root/"readback.json")["seal"]==sha,"Ranking readback")
    jobs=[j for j in m["scenes"] if j["reset"]==i]
    engine.OUT=root
    engine.write=engine.atomic_write=write
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    from isaaclab.app import AppLauncher
    launcher=AppLauncher(headless=True,enable_cameras=True,
        kit_args="--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false")
    j=jobs[-1]
    runner=build_runner(engine,m,jobs[0],root,"continuation")
    name=jobs[0]["scene_id"]+".json"
    require(read(root/"interventions"/("capture-"+name))==read(root/"interventions"/("continuation-"+name)),"Geometry")
    runner.job=j
    start=root/"starts"/j["scene_id"]
    verify(start,read(start/"receipt.json"))
    for c in j["order"]:
        t=j["branches"][str(c)]
        if t in spec["pending"]:
            require(not (root/"audit/attempts"/t).exists(),"Already attempted")
            traced_branch(runner,j,c,start,sha,root)


if __name__=="__main__":
    if len(sys.argv)==1:
        register()
        for i in (3,4,5):
            with (root/f"logs/continuation-{i}.log").open("xb") as f:
                subprocess.run([PYTHON,"-B","-u","-m",__spec__.name,str(i)],check=True,cwd=ROOT,
                        env=os.environ|ENV,stdout=f,stderr=subprocess.STDOUT)
    else:
        try:
            worker(int(sys.argv[1]))
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)
