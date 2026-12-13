"""Fixed Phase 2E allocation, enrollment and integrity checks."""
import random
from pathlib import Path
from training.revision_qualification.protocol import key
from training.revision_redesign.common import (ROOT, OUT as PREV, REF, COMMANDS, read, write, verify,
                                              digest, require, hashes, publish)
HERE=Path(__file__).resolve().parent
OUT=ROOT/"outputs/revision-replication-20261213-v1"
REPORT=ROOT/"reports/revision-replication-20261213"
PLAN=ROOT/"plans/revision-replication.md"
PARENT=ROOT/"outputs/revision-attribution-20261213-v1"
SEED=478701


def schedule():
    right=read(REF/"manifest.json")
    template=next(j for j in right["scenes"] if j["layout"]=="IO")
    require(template["side"]=="right" and template["guide_mm"]==[24,35],"Wrong fixture")
    require(tuple(right["commands"])==COMMANDS,"Wrong command order")
    rng=random.Random(SEED)
    scenes=[]
    for block in range(8):
        jitter=[round(rng.uniform(-v,v),4) for v in (2,3,4)]
        cells=[(g,v) for g in (4,16) for v in ("flat2",)]
        rng.shuffle(cells)
        for g,v in cells:
            i=len(scenes)
            sid=key(OUT.name,i)
            order=list(COMMANDS)
            rng.shuffle(order)
            jobs=[dict(rep=r,command=c,mode="shared",position=k,trial=key(sid,r,c))
                  for r in range(3) for k,c in enumerate(order[r:]+order[:r])]
            scene={k:v for k,v in template.items() if k not in ("branches","order")}
            scenes.append(scene|dict(scene_id=sid,reset=i,block=block,session_id=key(sid,"execute"),
                        group=key(OUT.name,"draw",block),reset_jitter=jitter,repeat=False,jobs=jobs,
                        support=v,stop_gap_mm=g,pickup_condition="supported"))
    return dict(scenes=scenes,count=144,randomization_seed=SEED,dataset=OUT.name,split="development",
                commands=list(COMMANDS),capture=right["capture"],breakaway=right["breakaway"])


def branch(j,job):
    return j|dict(branches={str(job["command"]):job["trial"]})


def register():
    m=schedule()
    old=set()
    from training.revision_pool_a_audit.common import ledger
    verify(ROOT,ledger(REPORT/"parent-v1.25.sha256"))
    for name in (PARENT.name,"revision-isolation-20261213-v1","revision-pool-a2-20261213-v1",
                 "revision-shared-rgb-20261213-v1","revision-io-step90-20261213-v1"):
        spec=read(ROOT/"outputs"/name/"manifest.json")
        old.update(tuple(j["reset_jitter"]) for j in spec.get("scenes",[]))
        old.update(tuple(j["jitter"]) for j in spec.get("blocks",[]))
    new={tuple(j["reset_jitter"]) for j in m["scenes"]}
    require(len(new)==8 and not old&new,"Reused jitter")
    require(len({a["trial"] for j in m["scenes"] for a in j["jobs"]})==144,"Duplicate")
    verify(PREV/"dev",read(PREV/"dev/precommit.sha256.json"))
    sources={k:v for k,v in read(PREV/"dev/precommit.json")["sources"].items()
             if k.startswith(("training/","sim/")) or k.endswith(".py")}
    sources.update(read(PARENT/"precommit.json")["sources"])
    verify(ROOT,sources)
    sources.update(hashes([ROOT/"training"/path for path in ("fixture_b_zeroshot/scene_runner.py",
        "revision_qualification/geometry.py","revision_qualification/record.py","revision_io_repeat/study.py",
        "revision_sliding/sensors.py","revision_study/decide.py","fixture_seat_evaluation/terminal.py")]))
    files=[HERE/"gates.py",HERE/"sensors.py",HERE/"boundary.py",HERE/"evaluate.py",PLAN,REPORT/"parent-v1.25.sha256",HERE/"protocol.py",HERE/"collect.py",HERE/"rank.py",
           REF/"manifest.json",PARENT/"closed.json",HERE/"setup.py",HERE/"record.py",HERE/"decision.py",ROOT/"training/revision_redesign/common.py",
           PREV/"closed.json",ROOT/"training/fixture_b_zeroshot/common.py"]
    write(OUT/"manifest.json",m)
    write(OUT/"precommit.json",dict(sources=sources|hashes(files),count=144,draws=8))
    write(OUT/"precommit.sha256.json",hashes([OUT/"manifest.json",OUT/"precommit.json"],OUT))


def checked():
    verify(OUT,read(OUT/"precommit.sha256.json"))
    verify(ROOT,read(OUT/"precommit.json")["sources"])
    m=read(OUT/"manifest.json")
    require(m==schedule(),"Changed design")
    return m


if __name__=="__main__":
    register()
