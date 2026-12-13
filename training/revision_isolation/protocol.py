"""Read-only parents, assignment, and write-once acquisition."""
from pathlib import Path
import random
from training.revision_qualification.protocol import key
from training.revision_redesign.common import ROOT,read,write,publish,require,verify,digest,hashes
from training.revision_pool_a_audit.common import POOL,ledger
HERE=Path(__file__).resolve().parent
OUT=ROOT/"outputs/revision-isolation-20261213-v1"
REPORT=ROOT/"reports/revision-isolation-20261213"
PLAN=ROOT/"plans/revision-isolation.md"
PARENT=ROOT/"outputs/revision-pool-a2-20261213-v1"
MODES=("center","color","raised","flat1","flat2","flat3")
GAPS=(4,16)
SEED=478501
CMD=12
GOAL=[.34,.115,0.]
FROZEN=ROOT/"outputs/full-pool-collection-v2"


def schedule():
    m=read(POOL/"manifest.json")
    rng=random.Random(SEED)
    blocks=[]
    for b in range(4):
        jitter=[round(rng.uniform(-v,v),4) for v in (2,3,4)]
        starts=[dict(scene=key(OUT.name,b,g,v),gap=g,mode=v) for g in GAPS for v in MODES]
        rng.shuffle(starts)
        arms=[]
        for a in starts:
            # Cross actual and captured finish only for the identical bare supports.
            for src in starts:
                if a["gap"]==src["gap"] and (a==src or {a["mode"],src["mode"]}=={"center","color"}):
                    arms.append(a|dict(source=src["scene"],donor=src["mode"]))
        trials=[]
        for rep in range(3):
            for a in rng.sample(arms,len(arms)):
                trials.append(a|dict(rep=rep,trial=key(a["scene"],a["source"],rep)))
        blocks.append(dict(index=b,jitter=jitter,starts=starts,trials=trials))
    return dict(name=OUT.name,blocks=blocks,seed=SEED,count=192,command=CMD,goal=GOAL,
                split="development",capture=m["capture"],breakaway=m["breakaway"])


def register():
    verify(ROOT,ledger(REPORT/"parent-v1.23.sha256"))
    verify(POOL,ledger(POOL/"manifest.sha256"))
    m=read(POOL/"manifest.json")
    frozen=m["skill_sha256"]|m["collection_sha256"]
    verify(ROOT,frozen)
    allocation=schedule()
    old={tuple(j["reset_jitter"]) for s in read(POOL/"audit/jobs.json") for j in s["jobs"]}
    old.update(tuple(b["jitter"]) for b in read(PARENT/"manifest.json")["blocks"])
    require(len({a["trial"] for b in allocation["blocks"] for a in b["trials"]})==192,"Bad count")
    draws={tuple(b["jitter"]) for b in allocation["blocks"]}
    require(len(draws)==4 and not old&draws,"Duplicate reset")
    paths=[PLAN,REPORT/"parent-v1.23.sha256",PARENT/"closed.json",POOL/"manifest.json",
           HERE/"protocol.py",HERE/"collect.py",HERE/"forecast.py",HERE/"motor.py",HERE/"integrity.py",HERE/"measure.py",
           *[ROOT/"training"/p for p in ("revision_pool_a_audit/geometry.py","revision_pool_a_audit/neighbors.py",
              "revision_stage2/predict.py","revision_encoders/features.py","revision_study/registry.py",
              "world_model/models.py","world_model/dataset.py","revision_study/contracts.py","revision_sliding/audit.py")]]
    write(OUT/"manifest.json",allocation)
    write(OUT/"precommit.json",dict(sources=frozen|hashes(paths),count=192))
    write(OUT/"precommit.sha256.json",hashes([OUT/"manifest.json",OUT/"precommit.json"],OUT))


def checked():
    verify(OUT,read(OUT/"precommit.sha256.json"))
    verify(ROOT,read(OUT/"precommit.json")["sources"])
    m=read(OUT/"manifest.json")
    require(m==schedule(),"Schedule drift")
    return m


if __name__=="__main__":
    register()
