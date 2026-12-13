"""Isolated video replay. Only archived RGB at the controller's observation points is reused."""
from pathlib import Path
import sys, os, traceback, shutil
import cv2, numpy as np, torch
from training.revision_qualification.protocol import Study, read, verify, digest, ROOT, write
from training.revision_qualification.record import traced_branch
from training.revision_qualification.guide import movement
from training.fixture_b_zeroshot import scene_runner as engine

def run(layout, block, dest):
    coverage=layout in ("chosen","alternative")
    study=Study("coverage" if coverage else "guide")
    src=study.out
    plan=study.plan()
    seal,choices=study.choices(plan)
    verify(src,{"closed.json":"54db5f03dc1f04762238fcf07db76bc94c2ec15f91a1a2b73000462652d8543b" if coverage else "fcbeef7e0ebde2e37ff5c22f4c0be17a10e80f6fbd1e692f95fbdc1797bf0154"})
    verify(src,{"evaluated.sha256.json":read(src/"closed.json")["evaluation"]})
    verify(src,read(src/"evaluated.sha256.json"))
    job,=[j for j in plan["scenes"] if j["reset"]==block and ((j["side"]=="left" and j["lip"]=="far") if coverage else j["layout"]==layout)]
    sid=job["scene_id"]
    dest.mkdir(parents=True)
    (dest/"interventions").mkdir()
    name=f"capture-{sid}.json"
    if not coverage: shutil.copyfile(src/"interventions"/name,dest/"interventions"/name)
    engine.OUT=dest
    engine.write=engine.atomic_write=write
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    from isaaclab.app import AppLauncher
    launcher=AppLauncher(headless=True,enable_cameras=True,kit_args="--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false")
    from sim.cameras import aim_workspace
    runner=engine.FixtureBRunner(plan,job) if coverage else study.config.build_runner(engine,plan,job,dest,"execute")
    scene=runner.scene
    raw=runner.observe
    orig_step=scene.step
    primary=32 if layout=="alternative" else 12
    for cmd in job["order"]:
        tid=job["branches"][str(cmd)]
        a=src/"audit/instrumentation"/tid
        trace=read(a/"trace.json")
        verify(a,trace["files"])
        verify(src,read(src/"audit/attempts"/tid/"receipt.json")["files_sha256"])
        def im(path):
            return cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
        # Reproduce the original start localization and lift offset estimator input.
        reset={v:im(a/f"reset-{v}.png") for v in ("workspace","wrist")}
        lift=im(src/"trials"/tid/"lift-wrist.png")
        events=[]
        samples=[]
        recording=False
        images=dest/"frames"
        def save():
            rgb,q=raw()
            tick=scene.step_index-30
            for key in ("workspace","comparison","wrist"):
                frame=rgb[key]
                if not cv2.imwrite(str(images/f"{key}-{tick:04d}.jpg"),cv2.cvtColor(frame,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,96]):
                    raise RuntimeError("frame write")
            samples.append([tick,*q.tolist(),*scene.payload.data.root_link_state_w[0,:7].detach().cpu().tolist()])
            if tick%100==0: print(layout,cmd,tick,flush=True)
        def observe():
            nonlocal recording
            rgb,q=raw()
            events.append(scene.step_index)
            if len(events)==1:
                rgb.update(reset)
                if cmd==primary:
                    images.mkdir()
                    aim_workspace(scene.cameras["comparison"],(.405,-.430,.189),(.398,-.11,.066))
                    aim_workspace(scene.cameras["workspace"],(.785,-.704,.448),(.376,-.095,.131))
                    runner.warm(12)
                    recording=True
                    save()
            elif len(events)==2:
                rgb["wrist"]=lift
            return rgb,q
        def step(target,*,render=True):
            orig_step(target,render=render)
            if recording:
                save()
        runner.observe=observe
        scene.step=step
        traced_branch(runner,job,cmd,study.start(job),seal,dest)
        print(layout,cmd,events,flush=True)
        if cmd!=primary: continue
        np.save(dest/"poses.npy",np.array(samples))
        def truth(d):
            return read(d/"audit/trials"/tid/"ground-truth.json")["verdict"]
        def grasp(d):
            return read(d/"interventions"/f"grasp-{tid}.json")
        def row(d):
            return read(d/"audit/instrumentation"/tid/"trace.json")
        def diffs(x,y):
            with np.load(x) as a,np.load(y) as b:
                return {k:float(np.max(np.abs(a[k]-b[k]))) if a[k].shape==b[k].shape else None for k in a}
        old,new=(None,None) if coverage else (grasp(src),grasp(dest))
        info=dict(layout=layout,scene=sid,trial=tid,block=block,command=cmd,frame_count=len(samples),events=events,
                  source_events=[f["tick"] for f in trace["frames"]],markers=old["markers"] if old else None,
                  stroke=movement(dest,job,cmd) if old else None,original_stroke=movement(src,job,cmd) if old else None,
                  pickup_samples_identical=(old==new) if old else None,source_seal=seal,
                  delta_enc=diffs(src/"trials"/tid/"encoders.npz",dest/"trials"/tid/"encoders.npz"),
                  delta_place=diffs(a/"sensors.npz",dest/"audit/instrumentation"/tid/"sensors.npz"),
                  terminal_identical=truth(src)==truth(dest),old_status=truth(src)["status"],
                  new_status=truth(dest)["status"],place_identical=row(src)["place"]==row(dest)["place"])
        write(dest/"comparison.json", info)
        print(info,flush=True)
        break

if __name__=="__main__":
    try:
        run(sys.argv[1],int(sys.argv[2]),Path(sys.argv[3]))
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    os._exit(0)
