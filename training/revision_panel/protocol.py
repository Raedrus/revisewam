"""Fixed Phase 3A allocation, enrollment and integrity checks."""
import random
from pathlib import Path
from training.revision_qualification.protocol import key
from training.revision_redesign.common import (ROOT, OUT as PREV, REF, COMMANDS, read, write, verify,
                                              digest, require, hashes, publish)
HERE=Path(__file__).resolve().parent
OUT=ROOT/"outputs/revision-panel-20261213-v1"
REPORT=ROOT/"reports/revision-panel-20261213"
PLAN=ROOT/"plans/revision-panel.md"
PARENT=ROOT/"outputs/revision-replication-20261213-v1"
SEED=478801
REFERENCE=ROOT/"outputs/revision-forecast-20261212-v1/manifest.json"
REGIMES={"IO_free":("IO",None),"OI_free":("OI",None),"IO_close":("IO",.8),
         "IO_16":("IO",16),"OI_16":("OI",16),"IO_4":("IO",4)}
N=6
COUNT=N*len(REGIMES)*9


def allocation():
    return {role:dict(seed=seed,draws=draws(seed,n),status=status) for role,seed,n,status in (
        ("qualification",SEED,N,"active"),("adaptation",478802,6,"reserved"),
        ("evaluation",478803,8,"reserved"))}


def draws(seed,n):
    rng=random.Random(seed)
    return [[round(rng.uniform(-v,v),4) for v in (2,3,4)] for _ in range(n)]



def schedule():
    right=read(REF/"manifest.json")
    ref=read(REFERENCE)
    require(all(ref[k]==right[k] for k in ("capture","breakaway","commands")),"Reference settings")
    templates={(j["layout"],j["pickup_condition"]):j for j in ref["scenes"] if j["side"]=="right"}
    require(tuple(right["commands"])==COMMANDS,"Wrong command order")
    rng=random.Random(SEED+100)
    cells=list(REGIMES)
    rng.shuffle(cells)
    scenes=[]
    for block,jitter in enumerate(allocation()["qualification"]["draws"]):
        for regime in cells[block:]+cells[:block]:
            layout,g=REGIMES[regime]
            supported=g in (4,16)
            pickup="free" if g is None else "close"
            template=templates[layout,pickup]
            require(template["guide_mm"]==([24,35] if layout=="IO" else [35,24]) and
                    template["body_mm"]==142 and template["lip_mm"]==32 and
                    template["stop_gap_mm"]==(None if g is None else .8),"Changed template")
            i=len(scenes)
            sid=key(OUT.name,i)
            order=list(COMMANDS)
            rng.shuffle(order)
            jobs=[dict(rep=r,command=c,mode="shared",position=k,trial=key(sid,r,c))
                  for r in range(3) for k,c in enumerate(order[r:]+order[:r])]
            scene={k:v for k,v in template.items() if k not in ("branches","order")}
            scenes.append(scene|dict(scene_id=sid,reset=i,block=block,session_id=key(sid,"execute"),
                        group=key(OUT.name,"draw",block),reset_jitter=jitter,repeat=False,jobs=jobs,
                        regime=regime,support="flat2" if supported else "center",stop_gap_mm=g,
                        pickup_condition="supported" if supported else pickup))
    return dict(scenes=scenes,count=COUNT,randomization_seed=SEED,dataset=OUT.name,split="qualification",order_seed=SEED+100,
                commands=list(COMMANDS),capture=right["capture"],breakaway=right["breakaway"])


def branch(j,job):
    return j|dict(branches={str(job["command"]):job["trial"]})


def register():
    m=schedule()
    old=set()
    from training.revision_pool_a_audit.common import ledger
    verify(ROOT,ledger(REPORT/"parent-v1.26.sha256"))
    for name in (PARENT.name,"revision-attribution-20261213-v1","revision-forecast-20261212-v1","revision-isolation-20261213-v1","revision-pool-a2-20261213-v1",
                 "revision-shared-rgb-20261213-v1","revision-io-step90-20261213-v1"):
        spec=read(ROOT/"outputs"/name/"manifest.json")
        old.update(tuple(j["reset_jitter"]) for j in spec.get("scenes",[]))
        old.update(tuple(j["jitter"]) for j in spec.get("blocks",[]))
    new={tuple(j["reset_jitter"]) for j in m["scenes"]}
    full=allocation()
    all_draws=[tuple(v) for split in full.values() for v in split["draws"]]
    old.update(tuple(j["reset_jitter"]) for s in read(ROOT/"outputs/pool-a-v1/audit/jobs.json") for j in s["jobs"])
    require(len(set(all_draws))==len(all_draws)==20 and not old.intersection(all_draws),"Split collision")
    require(new==set(map(tuple,full["qualification"]["draws"])) and len(new)==N,"Wrong role")
    require(len({a["trial"] for j in m["scenes"] for a in j["jobs"]})==COUNT,"Duplicate")
    verify(PREV/"dev",read(PREV/"dev/precommit.sha256.json"))
    sources={k:v for k,v in read(PREV/"dev/precommit.json")["sources"].items()
             if k.startswith(("training/","sim/")) or k.endswith(".py")}
    sources.update(read(PARENT/"precommit.json")["sources"])
    verify(ROOT,sources)
    sources.update(hashes([ROOT/"training"/path for path in ("fixture_b_zeroshot/scene_runner.py",
        "revision_qualification/geometry.py","revision_qualification/record.py","revision_io_repeat/study.py",
        "revision_sliding/sensors.py","revision_study/decide.py","fixture_seat_evaluation/terminal.py")]))
    files=[REFERENCE,HERE/"gates.py",HERE/"sensors.py",HERE/"boundary.py",HERE/"evaluate.py",PLAN,REPORT/"parent-v1.26.sha256",HERE/"protocol.py",HERE/"collect.py",HERE/"rank.py",
           REF/"manifest.json",PARENT/"closed.json",HERE/"setup.py",HERE/"record.py",HERE/"decision.py",ROOT/"training/revision_redesign/common.py",
           PREV/"closed.json",ROOT/"training/fixture_b_zeroshot/common.py"]
    write(OUT/"roles.json",full)
    write(OUT/"manifest.json",m)
    write(OUT/"precommit.json",dict(sources=sources|hashes(files),count=COUNT,draws=N))
    write(OUT/"precommit.sha256.json",hashes([OUT/"roles.json",OUT/"manifest.json",OUT/"precommit.json"],OUT))


def checked():
    verify(OUT,read(OUT/"precommit.sha256.json"))
    verify(ROOT,read(OUT/"precommit.json")["sources"])
    m=read(OUT/"manifest.json")
    require(m==schedule() and read(OUT/"roles.json")==allocation(),"Changed design or split")
    return m


if __name__=="__main__":
    register()
