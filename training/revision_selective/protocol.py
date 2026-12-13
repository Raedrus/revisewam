"""3C setup custodian and lock checks. Uses 3A templates and the pre-evaluation 3B fit only."""
import random,time
from pathlib import Path
from training.revision_adaptation.protocol import (ROOT,COMMANDS,ARMS as PRIOR,FIXED,REGIMES as CORE,
    RUN as PREVIOUS,FIT,PARENT,POOL,read,write,require,verify,hashes,publish,digest,ledger,
    key,branch,jobs,locked)
from training.revision_panel.protocol import draws
HERE=Path(__file__).resolve().parent
PLAN=ROOT/"plans/revision-selective.md"
REPORT=ROOT/"reports/revision-selective-20261213"
RUN=ROOT/"outputs/revision-selective-20261213-v1"
CAL=RUN/"calibration"
OUT=RUN/"evaluation"
REGIMES=(*CORE,"IO_10")
EXPERTS=("v3","matched_knn","primary")
ROUTES=("selector","support_retrieval","support_G","local_only","support_reuse")
ARMS=(*PRIOR,*ROUTES)
PROTECT=("IO_free","OI_free","IO_close","IO_4")


def schedule(cal):
    seed=478901 if cal else 478902
    jitter=draws(seed,6 if cal else 8)
    role="calibration" if cal else "evaluation"
    parent=read(PARENT/"manifest.json")
    rng=random.Random(seed+100)
    cells=["IO_16","OI_16"] if cal else list(REGIMES)
    rng.shuffle(cells)
    scenes=[]
    for d,jit in enumerate(jitter):
        k=d%len(cells)
        for name in cells[k:]+cells[:k]:
            template=next(j for j in parent["scenes"] if j["regime"]==("IO_16" if name=="IO_10" else name))
            sid=key(RUN.name,role,len(scenes))
            tasks=jobs(rng,sid)
            scenes.append(template|dict(scene_id=sid,regime=name,group=key(RUN.name,role,"draw",d),
                block=d,reset=len(scenes),reset_jitter=jit,session_id=key(sid,"execute"),
                jobs=tasks[:3] if cal else tasks,stop_gap_mm=10 if name=="IO_10" else template["stop_gap_mm"]))
    return dict(split=role,scenes=scenes,seed=seed,order_seed=seed+100,count=36 if cal else 504,
                commands=list(COMMANDS),capture=parent["capture"],breakaway=parent["breakaway"])


def split(a,b):
    roles=read(PARENT/"roles.json")
    old={tuple(d) for item in roles.values() for d in item["draws"]}
    for name in ("revision-replication-20261213-v1","revision-attribution-20261213-v1",
            "revision-forecast-20261212-v1","revision-isolation-20261213-v1","revision-pool-a2-20261213-v1",
            "revision-shared-rgb-20261213-v1","revision-io-step90-20261213-v1"):
        spec=read(ROOT/"outputs"/name/"manifest.json")
        old.update(tuple(j["reset_jitter"]) for j in spec.get("scenes",[]))
        old.update(tuple(j["jitter"]) for j in spec.get("blocks",[]))
    old.update(tuple(j["reset_jitter"]) for s in read(POOL/"audit/jobs.json") for j in s["jobs"])
    groups=set()
    ids=set()
    for spec,n,cells in ((a,6,2),(b,8,7)):
        require(len(spec["scenes"])==n*cells,"Schedule size")
        for i in range(n):
            part=[x for x in spec["scenes"] if x["block"]==i]
            keys={tuple(x["reset_jitter"]) for x in part}
            require(len(keys)==1 and not (keys&old or keys&groups),"Cross-role draw")
            require(len({j["regime"] for j in part})==cells,"Repeated cell")
            groups.update(keys)
            for x in part:
                ids.add(x["scene_id"])
                ids.update(t["trial"] for t in x["jobs"])
    require(len(ids)==608 and len(groups)==14,"Lineage collision")


def register():
    require(not RUN.exists(),"Closed registration")
    locked()
    verify(ROOT,ledger(REPORT/"parent-v1.29.sha256"))
    verify(ROOT,ledger(REPORT/"design.sha256"))
    a,b=schedule(True),schedule(False)
    split(a,b)
    require("passed" in (REPORT/"preflight.txt").read_text(),"Missing tests")
    files=[*HERE.rglob("*.py"),PLAN,REPORT/"preflight.txt",REPORT/"design.sha256",
           REPORT/"parent-v1.29.sha256",PARENT/"manifest.json",PARENT/"roles.json",
           PREVIOUS/"precommit.json",FIT/"lock.json",FIT/"artifacts.json",
           ROOT/"training/revision_panel/protocol.py"]
    write(RUN/"calibration.json",a)
    write(RUN/"evaluation.json",b)
    write(RUN/"protocol.json",dict(sources=hashes(files),experts=EXPERTS,arms=ARMS,
          cost=[36,504],created_ns=time.time_ns(),parent_model_lock=digest(FIT/"lock.json"),
          no_fitting=True,confirmation=False,ordered_roles=["calibration","evaluation"],
          cutoff="Only fresh calibration cameras and past grips. No grades. Start RGB and measured joints for all actions."))
    write(RUN/"precommit.json",hashes(RUN.glob("*.json"),RUN))
    CAL.mkdir()


def registered():
    verify(RUN,read(RUN/"precommit.json"))
    verify(ROOT,read(RUN/"protocol.json")["sources"])
    locked()
    verify(FIT,read(FIT/"artifacts.json"))


def calibration():
    registered()
    require(not OUT.exists() and not (RUN/"lock.json").exists(),"Calibration closed")
    return read(RUN/"calibration.json")


def checked():
    registered()
    verify(RUN,read(RUN/"lock.json"))
    spec=read(RUN/"evaluation.json")
    require(spec["count"]==504 and spec["split"]=="evaluation","Wrong split")
    return spec


if __name__=="__main__":
    register()
