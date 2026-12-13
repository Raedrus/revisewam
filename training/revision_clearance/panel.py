"""Isolated clearance panel using the verified qualification runner and evaluator."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback

import cv2
import numpy as np
import torch

from training.fixture_b_zeroshot.common import ENV, PYTHON, seal
from training.revision_qualification import protocol as base, campaign, acquire, guide
from training.revision_qualification.geometry import build_runner as build_scene, verify_geometry
from training.revision_qualification.protocol import ROOT, read, require, verify, digest, write, publish, COMMANDS

CODE = Path(__file__).resolve().parent
PARENTS = {"coverage":"54db5f03dc1f04762238fcf07db76bc94c2ec15f91a1a2b73000462652d8543b",
           "guide":"fcbeef7e0ebde2e37ff5c22f4c0be17a10e80f6fbd1e692f95fbdc1797bf0154",
           "nuisance":"0b5e1563fa82e514f73534af6e330d6d242bdccc59ead96d9955e3457a3bf122"}


def cells():
    return [dict(side="left",lip="far",layout=layout,variant="base",body_mm=length,
                 lip_mm=-12,guide_mm=[38,38]) for layout,length in (("tight",154),("open",104))]


def build_runner(engine,plan,job,out,phase):
    runner=build_scene(engine,plan,job,out,phase)
    stage=runner.scene.sim.get_initial_stage()
    screws={}
    for i,dx in enumerate((-.044,.044)):
        for j in (0,1):
            name=f"Fastener{i}{j}"
            attr=stage.GetPrimAtPath("/World/Fixture/"+name).GetAttribute("xformOp:translate")
            screws[name]=[float(x) for x in attr.Get()]
            require(abs(screws[name][0]-(.34+dx))<1e-6,"Unexpected fastener position")
    directory=out/"interventions"
    if phase=="execute":
        require(screws==read(directory/f"screws-capture-{job['scene_id']}.json"),"Fastener drift")
    write(directory/f"screws-{phase}-{job['scene_id']}.json",screws)
    return runner


def validate_capture(out,plan):
    paths=[]
    for job in plan["scenes"]:
        p=out/"interventions"/f"capture-{job['scene_id']}.json"
        verify_geometry(job,read(p))
        paths.append(p)
    check_fixed([read(p) for p in paths])
    screws=[out/"interventions"/f"screws-capture-{j['scene_id']}.json" for j in plan["scenes"]]
    require(all(read(p)==read(screws[0]) for p in screws),"Fasteners differ")
    return paths+screws


def check_fixed(geometries):
    # The only changed prim is the base. Its center, finish, width and height stay fixed.
    ref=geometries[0]
    for obj in geometries:
        require(set(obj)==set(ref) and all(obj[k]==ref[k] for k in ref if k!="Body"),"Non-base geometry drift")
        body=obj["Body"]
        require(all(body[k]==ref["Body"][k] for k in ("center","color"))
                and body["size"][1:]==ref["Body"]["size"][1:],"Unexpected body intervention")


def passes(blocks):
    return len(blocks)==3 and sum(b["reversal"] for b in blocks)>=2 and blocks[2]["reversal"]


def assess(out, rows):
    blocks=[]
    diagnostics={}
    for job in rows:
        sid=job["scene_id"]
        folder=out/"interventions"
        geom=read(folder/f"capture-{sid}.json")
        require(geom==read(folder/f"execute-{sid}.json"),"Execution geometry changed")
        verify_geometry(job,geom)
        diagnostics[sid]=dict(motion=[guide.movement(out,job,c) for c in COMMANDS],
            wins=[c for c,status in zip(COMMANDS,job["status"],strict=True) if status=="seated"],
            arrived=all(e["lifted"] and e["arrived"] for e in job["outcomes"]))
    for b in range(3):
        a,z=[next(j for j in rows if j["layout"]==tag and j["reset"]==b) for tag in ("tight","open")]
        require(a["reset_jitter"]==z["reset_jitter"] and a["session_id"]==z["session_id"],"Unmatched reset")
        t,w=(diagnostics[j["scene_id"]] for j in (a,z))
        full=t["arrived"] and w["arrived"]
        shifts=[float(1000*np.linalg.norm(np.subtract(x["nest_xy"],y["nest_xy"])))
                for x,y in zip(a["traces"],z["traces"]) if "nest_xy" in x and "nest_xy" in y]
        blocks.append(dict(reset=b,repeat=b==2,tight=t["wins"],open=w["wins"],all_arrived=full,
                           nest_shift_mm=shifts,reversal=full and t["wins"]==[32] and w["wins"]==[12]))
    return dict(passed=passes(blocks),blocks=blocks,execution=diagnostics)


class Panel(base.Study):
    SEED=476401
    BLOCKS=3
    NAME="revision-clearance-design-20261212-v1"
    PLAN="plans/revision-clearance-design.md"
    CELLS=cells()
    BOUNDS=(.6,6.,1.5)
    build_runner=staticmethod(build_runner)
    validate_capture=staticmethod(validate_capture)
    assess=staticmethod(assess)

    def __init__(self):
        self.name=self.NAME
        self.config=self
        self.out=ROOT/"outputs"/self.NAME

    def schedule(self):
        plan=base.design(self)
        rng=random.Random(self.SEED)
        draws=[[round(rng.uniform(-d,d),4) for d in self.BOUNDS] for _ in range(self.BLOCKS)]
        for j in plan["scenes"]:
            j["reset_jitter"]=draws[j["reset"]]
        plan["jitter_bounds"]=list(self.BOUNDS)
        return plan

    def extra_files(self):
        return []

    def precommit(self):
        verify(base.S2,{"precommit.sha256.json":base.PARENT})
        verify(base.S2,read(base.S2/"precommit.sha256.json"))
        prior=read(base.S2/"precommit.json")["sources"]
        verify(ROOT, prior)
        verify(base.PILOT,{"complete.json":base.PILOT_HASH})
        verify(base.PILOT,read(base.PILOT/"complete.json")["files"])
        verify(ROOT,read(base.PILOT/"sources.json"))
        paths=[ROOT/p for p in prior if p.endswith(".json")]+[base.S2/"manifest.json"]
        files=[CODE/"__init__.py",CODE/"panel.py",ROOT/self.PLAN,
               *sorted(base.CODE.glob("*.py")),*sorted((ROOT/"training/revision_stage2").glob("*.py")),
               *self.extra_files()]
        for name,sha in PARENTS.items():
            src=base.Study(name).out
            verify(src,{"closed.json":sha})
            verify(src,read(src/"precommit.sha256.json"))
            paths.append(src/"manifest.json")
            files.append(src/"closed.json")
        paths.extend(p for p in files if p.name=="manifest.json")
        plan=self.schedule()
        base.check_history(plan,paths)
        sources=prior | seal(ROOT,sorted({p.relative_to(ROOT) for p in [*paths,*files]}))
        self.out.mkdir(exist_ok=False)
        (self.out/"logs").mkdir()
        publish(self.out/"master.md",base.MASTER.read_bytes())
        write(self.out/"manifest.json",plan)
        write(self.out/"precommit.json",dict(sources=sources,history_count=len(paths),pilot=base.PILOT_HASH,
            architecture=digest(base.MASTER),budget=dict(starts=len(plan["scenes"]),executions=plan["count"],
            blocks=self.BLOCKS),plan=self.PLAN,scope="development only"))
        write(self.out/"precommit.sha256.json",seal(self.out,["manifest.json","precommit.json"]))
        return self.plan()

    def plan(self):
        hashes=read(self.out/"precommit.sha256.json")
        require(set(hashes)=={"manifest.json","precommit.json"},"Incomplete precommit")
        verify(self.out,hashes)
        p=read(self.out/"precommit.json")
        verify(ROOT,p["sources"])
        verify(self.out,{"master.md":p["architecture"]})
        m=read(self.out/"manifest.json")
        require(m==self.schedule(),"Changed plan")
        return m

    def runner_module(self):
        return "training.revision_clearance.panel"

    def launch(self,phase,index):
        started=time.time_ns()
        path=self.out/"logs"/f"{phase}-{index:02d}-{started}.log"
        with path.open("xb") as stream:
            proc=subprocess.run([PYTHON,"-B","-u","-m",self.runner_module(),phase,str(index)],
                    env=os.environ|ENV,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        write(path.with_suffix(".json"),dict(phase=phase,index=index,start_ns=started,end_ns=time.time_ns(),
                                              returncode=proc.returncode,log=path.name))
        require(proc.returncode==0,f"{path} failed. See simulator log.")
        print(phase,index,"complete",flush=True)

    def batch(self,phase):
        plan=self.plan()
        if phase=="execute":
            self.choices(plan)
        pending=[]
        for i,j in enumerate(plan["scenes"]):
            if phase=="capture" and (self.out/"starts"/j["scene_id"]).exists():
                self.start(j)
                continue
            if phase=="execute":
                attempts=[self.out/"audit/instrumentation"/tid for tid in j["branches"].values()]
                if all((p/"trace.json").exists() for p in attempts):
                    continue
                require(not any(p.exists() for p in attempts),"Ambiguous branch")
            pending.append(i)
        if pending:
            self.launch(phase,pending[0])
        with ThreadPoolExecutor(max_workers=2) as pool:
            for i in range(1,len(pending),2):
                jobs=[pool.submit(self.launch,phase,k) for k in pending[i:i+2]]
                for task in jobs:
                    task.result()

    def phase(self,step):
        if step=="plan":
            print(self.precommit()["count"],"branches precommitted")
        elif step in ("capture","execute"):
            self.batch(step)
        elif step=="lock":
            campaign.lock(self)
        elif step in ("issue","replay"):
            campaign.issue(self,step=="replay")
        elif step in ("evaluate","close","audit"):
            campaign.evaluate(self,step)
        else:
            raise ValueError(step)


def cli(study):
    parser=argparse.ArgumentParser()
    parser.add_argument("phase")
    parser.add_argument("index",type=int,nargs="?")
    args=parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if args.index is None:
        study.phase(args.phase)
    else:
        try:
            require(args.phase in ("capture","execute"),"Invalid worker phase")
            acquire.worker(study,args.phase,args.index)
        except BaseException:
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(1)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


if __name__=="__main__":
    cli(Panel())
