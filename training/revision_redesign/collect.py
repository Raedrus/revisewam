"""Fresh sessions per condition. The motor engine is imported unchanged."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from unittest.mock import patch
import random, os, sys, subprocess, time, traceback
from .common import HERE, ROOT, OUT, PRIOR, REF, PLAN, CONTRACT, COMMANDS, read, write, verify, digest, require, hashes
from training.revision_qualification.protocol import key
from training.fixture_b_zeroshot.common import ENV,PYTHON

SUBJECTS=(2,12,13,21)


def schedule(stage):
    prev=read(REF/"manifest.json")
    ref={r["reset"]+1:r for r in prev["scenes"]}
    seed={"diag":478100,"train":478101,"dev":478102}[stage]
    rng=random.Random(seed)
    cells=[("IO","close"),("IO","free"),("OI","close"),("OI","free")]
    if stage=="diag":
        conditions=[(k,mode) for k in SUBJECTS for mode in ("cached","fresh")]
    else:
        conditions=cells*3 if stage=="train" else cells+[cells[0],cells[3]]
        rng.shuffle(conditions)
    jobs=[]
    for i,(layout,stop) in enumerate(conditions):
        diagnostic=stage=="diag"
        if diagnostic:
            orig=ref[layout]
            mode=stop
            jitter=orig["reset_jitter"]
            order_rng=random.Random(seed+layout)
            layout,stop=orig["layout"],orig["pickup_condition"]
        else:
            orig=ref[1]
            mode="fresh"
            jitter=[round(rng.uniform(-b,b),4) for b in (2,3,4)]
            order_rng=rng
        session=key(OUT.name,stage,i)
        for rep in range(3 if diagnostic else 4):
            sid=key(session,rep)
            order=[12,32] if diagnostic else list(COMMANDS)
            order_rng.shuffle(order)
            jobs.append(orig|dict(reset=i,group=sid,session_id=session,scene_id=sid,
                reset_jitter=jitter,order=order,branches={str(c):key(sid,c) for c in order},
                layout=layout,guide_mm=[24,35] if layout=="IO" else [35,24],
                pickup_condition=stop,stop_gap_mm=.8 if stop=="close" else None,
                replica=rep,repeat=rep>0,mode=mode,cache_id=orig["scene_id"] if diagnostic else None))
    return prev|dict(scenes=jobs,count=sum(len(j["order"]) for j in jobs),randomization_seed=seed,
            dataset=OUT.name+"-"+stage,reset_blocks=len(conditions),commands=sorted(order),purpose=stage)


def register():
    verify(PRIOR,read(PRIOR/"precommit.sha256.json"))
    sources=read(PRIOR/"precommit.json")["sources"]
    verify(ROOT,sources)
    paths=[PLAN,CONTRACT,HERE/"common.py",HERE/"collect.py",REF/"manifest.json",
           PRIOR/"precommit.sha256.json",PRIOR/"shadow-lock.json",ROOT/"training/revision_io_repeat/study.py"]
    old=set()
    for file in (ROOT/"outputs").glob("revision-*/manifest.json"):
        old.update(tuple(r["reset_jitter"]) for r in read(file).get("scenes",[]) if "reset_jitter" in r)
    for stage in ("diag","train","dev"):
        m=schedule(stage)
        offsets={tuple(r["reset_jitter"]) for r in m["scenes"]}
        if stage!="diag":
            require(len(offsets)==m["reset_blocks"] and not old&offsets,"Nonfresh reset")
            old|=offsets
        require(len({t for j in m["scenes"] for t in j["branches"].values()})==m["count"],"Reused ID")
        root=OUT/stage
        write(root/"manifest.json",m)
        write(root/"precommit.json",dict(sources=sources|hashes(paths),stage=stage,count=m["count"]))
        write(root/"precommit.sha256.json",hashes([root/"manifest.json",root/"precommit.json"],root))
        print(stage,m["count"],flush=True)


def checked(stage):
    root=OUT/stage
    verify(root,read(root/"precommit.sha256.json"))
    verify(ROOT,read(root/"precommit.json")["sources"])
    m=read(root/"manifest.json")
    require(m==schedule(stage),"Schedule mismatch")
    return m


def worker(stage,phase,index):
    import cv2,torch,numpy as np
    from training.fixture_b_zeroshot import scene_runner as engine
    from training.revision_io_repeat.study import build_runner
    from training.revision_qualification.record import traced_branch
    from training.revision_sliding.audit import camera
    m=checked(stage)
    root=OUT/stage
    jobs=[j for j in m["scenes"] if j["reset"]==index]
    engine.OUT=root
    engine.write=engine.atomic_write=write
    if phase=="execute":
        verify(root,read(root/"decisions.sha256.json"))
        sha=digest(root/"decisions.sha256.json")
        require(read(root/"readback.json")["seal"]==sha,"Missing ranking readback")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    from isaaclab.app import AppLauncher
    launcher=AppLauncher(headless=True,enable_cameras=True,
        kit_args="--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false")
    runner=build_runner(engine,m,jobs[0],root,phase)
    for j in jobs:
        runner.job=j
        start=root/"starts"/j["scene_id"]
        if phase=="capture":
            runner.capture_start(start)
            continue
        verify(start,read(start/"receipt.json"))
        for c in j["order"]:
            tid=j["branches"][str(c)]
            require(not (root/"audit/attempts"/tid).exists(),"Already attempted")
            ctx=nullcontext()
            if j["mode"]=="cached":
                cached=REF/"starts"/j["cache_id"]
                verify(cached,read(cached/"receipt.json"))
                rgb={k:camera(cached/f"start-{k}.png") for k in ("workspace","wrist")}
                original=runner.observe
                first=[True]
                def observe():
                    live,q=original()
                    if first[0]:
                        first[0]=False
                        return live|rgb,q
                    return live,q
                ctx=patch.object(runner,"observe",observe)
            with ctx:
                traced_branch(runner,j,c,start,sha,root)
    print("finished",stage,phase,index,flush=True)


def diag_lock():
    root=OUT/"diag"
    m=checked("diag")
    write(root/"decisions.json",dict(scenes={j["scene_id"]:j["order"] for j in m["scenes"]}))
    write(root/"decisions.sha256.json",hashes([root/"decisions.json",root/"precommit.sha256.json",
            *sorted((root/"starts").glob("*/receipt.json"))],root))
    write(root/"readback.json",dict(seal=digest(root/"decisions.sha256.json")))


def batch(stage,phase,concurrency):
    m=checked(stage)
    root=OUT/stage
    pending=[]
    for k in range(m["reset_blocks"]):
        jobs=[j for j in m["scenes"] if j["reset"]==k]
        if phase=="capture":
            receipts=[root/"starts"/j["scene_id"]/"receipt.json" for j in jobs]
        else:
            receipts=[root/"audit/instrumentation"/t/"trace.json" for j in jobs for t in j["branches"].values()]
        if all(p.exists() for p in receipts):
            continue
        require(not any(p.parent.exists() for p in receipts),"Partial session, preserve existing evidence")
        pending.append(k)
    def launch(k):
        now=time.time_ns()
        path=root/"logs"/f"{phase}-{k:02d}-{now}.log"
        path.parent.mkdir(exist_ok=True)
        with path.open("xb") as f:
            result=subprocess.run([PYTHON,"-B","-u","-m",__spec__.name,"worker",stage,phase,str(k)],
                    cwd=ROOT,env=os.environ|ENV,stdout=f,stderr=subprocess.STDOUT)
        write(path.with_suffix(".json"),dict(index=k,phase=phase,code=result.returncode,start=now,end=time.time_ns()))
        require(result.returncode==0,str(path))
        print(stage,phase,k,"complete",flush=True)
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for i in range(0,len(pending),concurrency):
            list(pool.map(launch,pending[i:i+concurrency]))


if __name__=="__main__":
    args=sys.argv[1:]
    if args[0]=="worker":
        try:
            worker(args[1],args[2],int(args[3]))
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)
    elif args[0]=="register":
        register()
    elif args[0]=="diag_lock":
        diag_lock()
    else:
        batch(args[0],args[1],int(args[2]))
