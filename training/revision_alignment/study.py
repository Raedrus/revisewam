"""Fresh within-fixture development contrasts with passive arrival measurements."""
from itertools import permutations, product
from pathlib import Path
import random

import numpy as np
from scipy.spatial.transform import Rotation

from training.revision_clearance import panel
from training.revision_clearance.panel import Panel, COMMANDS, ROOT, read, require, verify, write, cli
from training.revision_clearance.replicate import Replication
from training.revision_arrival.replay import PINS
from training.revision_qualification import protocol

PRIMARY = {142:32,104:12}
X = (-3.38,-3.08,-2.,0.)
YAW = (-5.,-1.,5.)


def build_runner(engine,plan,job,out,phase):
    runner = panel.build_runner(engine,plan,job,out,phase)
    if phase=="capture":
        return runner
    original = runner.observe
    count = 0

    def observe():
        nonlocal count
        rgb,q = original()
        branch,frame = divmod(count,4)
        count += 1
        if frame==2:
            tid = job["branches"][str(job["order"][branch])]
            state = runner.scene.payload.data.root_link_state_w[0,:7].detach().cpu().tolist()
            write(out/"interventions"/f"arrival-{tid}.json",dict(trial=tid,pose=state,
                  tick=int(runner.scene.step_index),joints=q.tolist(),use="evaluation_only"))
        return rgb,q
    runner.observe = observe
    return runner


def validate_capture(out,plan):
    paths = panel.validate_capture(out,plan)
    for body in PRIMARY:
        same = [read(out/"interventions"/f"capture-{j['scene_id']}.json")
                for j in plan["scenes"] if j["body_mm"]==body]
        require(len(same)==len(X)*len(YAW) and all(g==same[0] for g in same),"Fixture drift")
    return paths


def arrival(out,tid):
    data = read(out/"interventions"/f"arrival-{tid}.json")
    log = out/"audit/instrumentation"/tid
    trace = read(log/"trace.json")
    require(data["trial"]==tid and data["use"]=="evaluation_only"
            and trace["frames"][2]["tick"]==data["tick"],"Arrival frame mismatch")
    with np.load(out/"trials"/tid/"encoders.npz") as enc, np.load(log/"sensors.npz") as a:
        require(np.array_equal(data["joints"],enc["q_arrival_hist"][-1]),"Arrival joint mismatch")
        if trace["place"] is not None:
            require(a["ticks"][0]==data["tick"] and np.array_equal(data["joints"],a["q_place"][0]),
                    "Not at PLACE entry")
    pose = data["pose"]
    geom = read(out/"audit/trials"/tid/"ground-truth.json")["seat_geometry"]
    center = (geom["lower_xy_m"][0]+geom["upper_xy_m"][0])/2
    return dict(dx_mm=1000*(pose[0]-center),
                pitch_deg=float(Rotation.from_quat(pose[4:]+pose[3:4]).as_euler("xyz",degrees=True)[1]))


def assess(out,rows):
    records = []
    for job in rows:
        sid = job["scene_id"]
        for prefix in ("","screws-"):
            path = out/"interventions"
            require(read(path/f"{prefix}capture-{sid}.json")==read(path/f"{prefix}execute-{sid}.json"),
                    "Changed fixture during execution")
        for i,c in enumerate(COMMANDS):
            tid = job["branches"][str(c)]
            trace = job["traces"][i]
            records.append(dict(trial=tid,body=job["body_mm"],command=c,reset=job["reset"],
                         arrived=job["outcomes"][i]["arrived"],released=bool(trace.get("released")),
                         seated=job["status"][i]=="seated",**arrival(out,tid)))
    require(len(records)==len({v["trial"] for v in records})==72,"Incomplete cohort")
    groups = {}
    for b,c in PRIMARY.items():
        selected = [r for r in records if r["body"]==b and r["command"]==c and r["released"]]
        wins = sum(r["seated"] for r in selected)
        groups[str(b)] = dict(seated=wins,misses=len(selected)-wins,repeated=min(wins,len(selected)-wins)>=2)
    return dict(groups=groups,records=records)


class Alignment(Panel):
    NAME = "revision-alignment-dev-20261212-v1"
    SEED = 476501
    BLOCKS = len(X)*len(YAW)
    PLAN = "plans/revision-alignment.md"
    CELLS = Replication.CELLS
    build_runner = staticmethod(build_runner)
    validate_capture = staticmethod(validate_capture)
    assess = staticmethod(assess)

    def schedule(self):
        plan = protocol.design(self)
        rng = random.Random(self.SEED)
        offsets = [[round(x+rng.uniform(-.1,.1),4),round(rng.uniform(-6.,6.),4),
                    round(yaw+rng.uniform(-.55,.55),4)] for x,yaw in product(X,YAW)]
        orders = list(permutations(COMMANDS))*2
        rng.shuffle(orders)
        for j in plan["scenes"]:
            b = j["reset"]
            j.update(reset_jitter=offsets[b],order=list(orders[b]),repeat=False)
        return plan

    def extra_files(self):
        files = [Path(__file__).resolve(),ROOT/"training/revision_alignment/__init__.py",
                 ROOT/"training/revision_clearance/replicate.py",ROOT/"training/revision_arrival/replay.py",
                 ROOT/"training/revision_arrival/metrics.py",ROOT/"training/revision_arrival/audit.py",
                 ROOT/"reports/revision-arrival-20261212/verification.json"]
        for name,s in (("design",Panel()),("replication",Replication())):
            verify(s.out,{"closed.json":PINS[name]})
            verify(s.out,read(s.out/"precommit.sha256.json"))
            files += [s.out/"manifest.json",s.out/"closed.json"]
        return files

    def runner_module(self):
        return "training.revision_alignment.study"


if __name__=="__main__":
    cli(Alignment())
