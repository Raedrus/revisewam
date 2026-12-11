"""Add fresh randomized training layouts to the re-rendered pilot without modifying the holdouts."""
from concurrent.futures import ThreadPoolExecutor
import json,sys,subprocess,os,tempfile,time
import random
from .rerender_pilot import DATA,SOURCE,apply_rig
from sim.collect import validate,publish_indexes,write_json
from sim.audit_collection import write_phase_index

def plan():
    r=random.Random(20360411)
    trials=[]
    def add(i,**kwargs):
        trials.append(dict(episode_id=f"episode_{101+len(trials):03}",layout_id=f"extra_{i:02}",split="train",wrist_profile="symmetric_v2",
                           workspace_profile="front_oblique",**kwargs))
    for i in range(44):
        offsets=lambda: [round(r.uniform(-.03,.03),6) for _ in range(2)]
        common=dict(cube_offset_xy_m=offsets(),pad_offset_xy_m=offsets(),wall_height_m=r.uniform(.08,.14),place_offset_xy_m=[0.,0.])
        if i<40:
            add(i,**common,cohort="demonstration",grasp_offset_y_m=0.,carry_height_m=r.uniform(.31,.34))
        else:
            for h in (.215,.32):
                add(i,**common,cohort="consequence",grasp_offset_y_m=.008,carry_height_m=h)
    return trials

def record(t):
    from sim.scene import CarryScene
    from sim.record import capture
    s=CarryScene(cube_offset_xy=t["cube_offset_xy_m"],pad_offset_xy=t["pad_offset_xy_m"],wall_height=t["wall_height_m"],record_contacts=True)
    apply_rig(s)
    with tempfile.TemporaryDirectory(dir=DATA/"episodes",prefix=".extra-") as raw:
        from pathlib import Path
        d=Path(raw); capture(s,d,640,480,t["place_offset_xy_m"],t)
        d.rename(DATA/"episodes"/t["episode_id"])

def collect():
    while not (DATA/"summary.json").exists():time.sleep(4)
    ts=plan()
    def one(t):
        dest=DATA/"episodes"/t["episode_id"]
        for _ in range(3):
            if dest.exists():break
            with (DATA/"logs"/(t["episode_id"]+".log")).open("a") as log:
                try:subprocess.run([sys.executable,"-u","-m","training.expand_rig2",t["episode_id"]],stdout=log,stderr=subprocess.STDOUT,timeout=210)
                except subprocess.TimeoutExpired:pass
        validate(dest,t)
    with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(one,ts))
    all_trials=json.loads((SOURCE/"plan.json").read_text())+ts
    write_json(DATA/"plan.json",all_trials)
    entries=[validate(DATA/"episodes"/t["episode_id"],t) for t in all_trials]
    publish_indexes(DATA,entries,len(entries));write_phase_index(DATA,all_trials)
if __name__=="__main__":
    if len(sys.argv)==1:collect()
    else:
        from isaaclab.app import AppLauncher
        app=AppLauncher(headless=True,enable_cameras=True).app
        try:record(next(t for t in plan() if t["episode_id"]==sys.argv[1]))
        except BaseException:
            import traceback
            traceback.print_exc();sys.stderr.flush();os._exit(1)
        app.close(wait_for_replicator=False,skip_cleanup=True)
