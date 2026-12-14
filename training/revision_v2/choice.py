"""One-time K=0 development choice panel. No confirmation access or fitting."""
import argparse
import json
from multiprocessing import Pipe
from pathlib import Path
import os
import sys
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from .contracts import (HERE,ROOT,OUT,REPORT,GOALS,check,publish,serial,load,digest)
from .cohorts import Register,source_files,tag,locked,path,pin_source,receipt,audit_registration
from .registry import preflight
from .effects import ARCHIVE,approved
from .compact import COMPACT,validate as compact_folder
from .study import STUDY
from .bundle import Start,code_files
from .planning_worker import packet
from .executor import Broker,run_policy
from .collect import lease,active
from .supplement import record
from .replay import audit
from .probes import observed
from .visual_judge import restore,pair

NAME="k0_choice"


class PlanBroker:
    def __init__(self,folder,seeds,cutoff):
        self.ch,child=Pipe()
        proc=[sys.executable,"-u","-B","-m","training.revision_v2.planning_worker",
              str(child.fileno()),str(folder),str(cutoff)]+list(map(str,seeds))
        self.proc=subprocess.Popen(proc,pass_fds=(child.fileno(),),cwd=ROOT)
        child.close()
        self.meta=[load(folder/str(k)/"core.json")["signature"] for k in seeds]
        check(self.ch.poll(180) and json.loads(self.ch.recv_bytes())==self.meta,"Planning startup")

    def choose(self,start):
        raw=packet(start)
        sent=time.time_ns()
        self.ch.send_bytes(raw)
        check(self.ch.poll(60),"Plan deadline")
        response=json.loads(self.ch.recv_bytes())
        elapsed=time.time_ns()-sent
        check(response["models"]==self.meta and response["observation"]==digest(raw) and
              response["goals"]==[list(g) for g in GOALS[:3]],"Changed query")
        return response|dict(issued=time.time_ns(),request_ns=elapsed)

    def close(self):
        if self.proc.poll() is None:
            self.ch.send_bytes(b"")
        self.ch.close()
        check(self.proc.wait(timeout=20)==0,"Planning worker exit")


def register():
    from .domains import require_scope
    chosen=approved()
    plan=load(ARCHIVE)
    for cohort in ("archive","interventions"):
        data=locked(cohort)
        require_scope(cohort,data)
        if cohort=="archive":
            check(all((OUT/"slots"/r["slot"]/"seal.json").is_file() for r in data["rows"]),
                  "Incomplete archive")
    from .recovered_cache import evidence,INTERRUPTED
    evidence()
    effects=load(REPORT/"action-effects.json")
    check(effects["registry"]==digest(path("interventions")) and
          effects["archive"]==digest(path("archive")) and
          effects["attempts"]==plan["intervention"]["attempts"] and effects["sealed"]==52 and
          effects["missing"]==sorted(INTERRUPTED) and
          effects["observations"]==digest(REPORT/"intervention-inputs.json"),"Wrong action study")
    seed=plan["seed"]+2
    bank=Register(NAME,seed)
    c=plan["selection"]
    for layout in c["layouts"]:
        for i in range(c["draws"]):
            goals=plan["goals"][:3]
            bank.rng.shuffle(goals)
            for g in goals:
                bank.add("select",i,layout,g,job=layout,match=tag(NAME,i,layout))
    files=code_files()+[HERE/n for n in ("choice.py","planning_worker.py","matching.py","probes.py",
        "domains.py","fit.py","dynamics.py","targets.py","interventions.py","quarantine.py","recovered_cache.py")]+[
        REPORT/"interruption.json",REPORT/"recovery.json",REPORT/"intervention-inputs.json",
        ARCHIVE,REPORT/"actor-qualified.json",REPORT/"action-effects.json",REPORT/"probe-exit.json",
        path("archive"),path("interventions"),STUDY/"identity.json",REPORT/"judge.json",
        OUT/"actors"/chosen["name"]/"bundle.json"]
    seeds=plan["train"]["seeds"]
    for s in seeds:
        root=compact_folder(s)
        p=load(root/"core.json")
        check(p["actor"]==chosen["bundle"] and p["meta"]["seed"]==s and
              p["signature"]==effects["seeds"][str(s)]["model"] and
              p["meta"]["campaign"]==digest(STUDY/"identity.json") and
              digest(root/"core.pt")==p["payload"],"Changed model or actor")
        files.extend([root/"core.json",STUDY/str(s)/"core.json",REPORT/f"compact-{s}.json",HERE/"compact.py"])
    return bank.seal(dict(seeds=seeds,actor=chosen["bundle"],model=chosen["name"],cutoff=time.time_ns()),
                       source_files(files),c["attempts"])


def issued(row):
    return OUT/"decisions"/NAME/(row["match"]+".json")


def decision_driver(planner,broker,row):
    def run(trace,intent):
        p=issued(row)
        start=Start(*trace.views,trace.initial,trace.rest)
        if not p.exists():
            result=planner.choose(start)
            publish(p,result)
        trace.info["decision"]=digest(p)
        trace.info["shared"]=digest(packet(start))==load(p)["observation"]
        return run_policy(trace,intent,broker)
    return run


def work(layout):
    cfg=preflight()
    schedule=locked(NAME)
    data=schedule["description"]
    seal=digest(serial(schedule["inputs"]))
    check(digest(OUT/"sources"/(seal+".json"))==seal,"Missing source pin")
    planner=PlanBroker(COMPACT,data["seeds"],data["cutoff"])
    b=Broker(OUT/"actors"/data["model"])
    check(data["actor"]==b.identity,"Actor drift")
    cv2.setNumThreads(1)
    with lease(cfg["workers"]):
        from isaaclab.app import AppLauncher
        launcher=AppLauncher(headless=True,enable_cameras=True,
              kit_args="--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false")
        from sim.revisewam_v2.scene import make
        env=make(layout)
        for row in schedule["rows"]:
            if row["layout"]!=layout:
                continue
            f=OUT/"slots"/row["slot"]
            if f.exists():
                check((f/"seal.json").exists(),"Interrupted choice")
                continue
            active(cfg)
            record(NAME,env,row,"actor",decision_driver(planner,b,row),seal)
    b.close()
    planner.close()


def run():
    if not path(NAME).exists():
        register()
    data=locked(NAME)
    pin_source(data)
    def one(k):
        log=OUT/"logs"/f"{NAME}-{k}-{time.time_ns()}.log"
        with log.open("xb") as f:
            subprocess.run([sys.executable,"-B","-u","-m","training.revision_v2.choice","worker",k],
                           cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(max_workers=2) as p:
        list(p.map(one,["IO","OI"]))


def summarize(panels):
    arms=panels[0]["indices"].keys()
    counts={}
    for arm in arms:
        y=[r["y"][r["indices"][arm]] if r["matched"] else None for r in panels]
        counts[arm]=dict(positive=sum(a is True for a in y),unknown=sum(a is None for a in y),attempts=len(y))
    return counts


def close():
    judge=restore()
    trials=[]
    groups={}
    for r in locked(NAME)["rows"]:
        f=audit_registration(NAME,r)
        m,_,o=audit(r,False)
        d=load(issued(r))
        check(o["decision"]==digest(issued(r)) and d["issued"]<o["finished"],"Decision drift")
        visual=judge.predict(*pair(f))[0] if o["status"]=="withdrawn" else "u"
        y=observed(m,o,visual)
        t=dict(**r,trial_seal=digest(f/"seal.json"),**y,visual=visual,
               shared=o["shared"] and load(f/"match.json")["eligible"],decision=o["decision"])
        trials.append(t)
        groups.setdefault(r["match"],[]).append(t)
    panels=[]
    for key,items in groups.items():
        d=load(issued(items[0]))
        by={tuple(r["goal"]):r for r in items}
        check(len(items)==len(by)==3 and set(by)==set(GOALS[:3]),"Missing command")
        panel=dict(draw=items[0]["draw"],layout=items[0]["layout"],decision=items[0]["decision"],
            matched=all(x["shared"] for x in items),slots=[by[k]["slot"] for k in GOALS[:3]],
            y=[by[k]["task"] for k in GOALS[:3]],
            indices={k:v["index"] for k,v in d["decisions"].items()},
            scores={k:v["values"] for k,v in d["decisions"].items() if "values" in v},
            latency_ms=d["request_ns"]/1e6)
        panels.append(panel)
    result=dict(role="select",cohort=digest(path(NAME)),rows=trials,panels=panels,
                metrics=dict(attempts=len(trials)),counts=summarize(panels))
    receipt(REPORT/"choice.json",result)
    print(result["counts"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("operation",choices=("worker","run","close"))
    p.add_argument("layout",nargs="?")
    args=p.parse_args()
    if args.operation=="worker":
        import traceback
        try:
            work(args.layout)
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)
    if args.operation=="run":
        run()
    close()
