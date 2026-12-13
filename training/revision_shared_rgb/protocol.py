"""Fixed Phase 1 allocation, enrollment and integrity checks."""
import random
from pathlib import Path
from training.revision_qualification.protocol import key
from training.revision_redesign.common import (ROOT, OUT as PREV, REF, COMMANDS, read, write, verify,
                                              digest, require, hashes, publish)
HERE=Path(__file__).resolve().parent
OUT=ROOT/"outputs/revision-shared-rgb-20261213-v1"
REPORT=ROOT/"reports/revision-shared-rgb-20261213"
LEFT=ROOT/"outputs/revision-clearance-replication-20261212-v1"
PLAN=ROOT/"plans/revision-shared-rgb.md"
MODES=("shared","recaptured")
SEED=478201


def schedule():
    right,left=[read(folder/"manifest.json") for folder in (REF,LEFT)]
    require(all(right[k]==left[k] for k in ("breakaway","capture","commands")),"Different settings")
    templates={j["layout"]:j for j in right["scenes"]+left["scenes"]}
    rng=random.Random(SEED)
    conditions=[]
    for block in range(9):
        ctr,half,layouts=((0,0,0),(2,3,4),["IO"]) if block<6 else (
            (-3.15,0,-2.95),(.18,5,2.3),["tight","open"])
        jitter=[round(x+rng.uniform(-w,w),4) for x,w in zip(ctr,half)]
        conditions.extend((block,k,jitter) for k in layouts)
    extra=[0,1]*6
    rng.shuffle(extra)
    scenes=[]
    for i,(block,layout,jitter) in enumerate(conditions):
        sid=key(OUT.name,i)
        order=list(COMMANDS)
        rng.shuffle(order)
        first=[True]*(4+extra[i])+[False]*(5-extra[i])
        rng.shuffle(first)
        jobs=[]
        for rep in range(3):
            for pos,c in enumerate(order[rep:]+order[:rep]):
                for slot,mode in enumerate(MODES if first[rep*3+pos] else MODES[::-1]):
                    jobs.append(dict(rep=rep,command=c,mode=mode,slot=slot,position=pos,
                                     trial=key(sid,rep,c,mode)))
        scene={k:v for k,v in templates[layout].items() if k not in ("branches","order")}
        scenes.append(scene|dict(scene_id=sid,reset=i,block=block,session_id=key(sid,"execute"),
                         group=key(OUT.name,"draw",block),reset_jitter=jitter,repeat=False,jobs=jobs))
    return dict(scenes=scenes,count=216,randomization_seed=SEED,dataset=OUT.name,split="development",
                commands=list(COMMANDS),capture=right["capture"],breakaway=right["breakaway"])


def branch(j,job):
    return j|dict(branches={str(job["command"]):job["trial"]})


def register():
    m=schedule()
    old=set()
    for path in [*(ROOT/"outputs").glob("revision-*/manifest.json"),*(PREV).glob("*/manifest.json")]:
        if path.parent==OUT:
            continue
        old.update(tuple(j["reset_jitter"]) for j in read(path).get("scenes",[]) if "reset_jitter" in j)
    new={tuple(j["reset_jitter"]) for j in m["scenes"]}
    require(len(new)==9 and not old&new,"Reused jitter")
    require(len({a["trial"] for j in m["scenes"] for a in j["jobs"]})==216,"Duplicate")
    verify(PREV/"dev",read(PREV/"dev/precommit.sha256.json"))
    sources={k:v for k,v in read(PREV/"dev/precommit.json")["sources"].items()
             if k.startswith(("training/","sim/")) or k.endswith(".py")}
    verify(ROOT,sources)
    files=[PLAN,REPORT/"parent-v1.20.sha256",HERE/"protocol.py",HERE/"collect.py",HERE/"rank.py",
           REF/"manifest.json",LEFT/"manifest.json",ROOT/"training/revision_redesign/common.py",
           PREV/"closed.json",ROOT/"training/fixture_b_zeroshot/common.py"]
    write(OUT/"manifest.json",m)
    write(OUT/"precommit.json",dict(sources=sources|hashes(files),count=216,draws=9))
    write(OUT/"precommit.sha256.json",hashes([OUT/"manifest.json",OUT/"precommit.json"],OUT))


def checked():
    verify(OUT,read(OUT/"precommit.sha256.json"))
    verify(ROOT,read(OUT/"precommit.json")["sources"])
    m=read(OUT/"manifest.json")
    require(m==schedule(),"Changed design")
    return m


if __name__=="__main__":
    register()
