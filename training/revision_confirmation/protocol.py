"""Prospective custodian. No test captures or grades during packaging or registration."""
import time,random,platform
from pathlib import Path
from training.revision_adaptation.protocol import (COMMANDS,PARENT,POOL,ROOT,FIT,ARMS as PRIOR,
    REGIMES,FIXED,read,write,verify,hashes,digest,ledger,publish,require,branch,jobs,key,locked)
from training.revision_selective.protocol import (RUN as HIST,CAL,REPORT as PREV_REPORT,PROTECT,
    split as old_split)
from training.revision_panel.protocol import draws

HERE=Path(__file__).resolve().parent
PLAN=ROOT/"plans/revision-confirmation.md"
REPORT=ROOT/"reports/revision-confirmation-20261213"
RUN=ROOT/"outputs/revision-confirmation-20261213-v1"
OUT=RUN/"evaluation"
BUNDLE=ROOT/"outputs/revisewam-passive-20261213-v1"
INCIDENT=ROOT/"outputs/revisewam-demo-20261213-v1"
DEMO=ROOT/"outputs/revisewam-demo-20261213-v2"
CANDIDATE="support_retrieval"
ROUTES={CANDIDATE:"matched_knn","support_G":"primary","support_local_ridge":"no_replay",
        "support_mean":"mean","support_reuse":"reuse_forecast"}
STUDENTS=("structured","direct","direct_aux")
ARMS=(*PRIOR,*ROUTES,"loo","loo_scaled",*STUDENTS)
DRAWS=36
N=DRAWS*len(REGIMES)
COUNT=N*9
SEED=479301
RADIUS=.02148059784368298
PARENT_SHA="443fcf71ebd2dd2b0bbc3bdd20ce0d595acbc7e8146d6f93bd3e5dac12274d94"


def schedule():
    parent=read(PARENT/"manifest.json")
    rng=random.Random(SEED+100)
    cells=list(REGIMES)
    rng.shuffle(cells)
    scenes=[]
    for b,jitter in enumerate(draws(SEED,DRAWS)):
        k=b%6
        for r in cells[k:]+cells[:k]:
            j=next(x for x in parent["scenes"] if x["regime"]==r)
            idx=len(scenes)
            sid=key(RUN.name,"final",idx)
            scenes.append(j|dict(scene_id=sid,block=b,reset=idx,reset_jitter=jitter,jobs=jobs(rng,sid),
                session_id=key(sid,"execute"),group=key(RUN.name,"draw",b)))
    return dict(split="final-confirmation",scenes=scenes,count=COUNT,seed=SEED,order_seed=SEED+100,
                commands=list(COMMANDS),capture=parent["capture"],breakaway=parent["breakaway"])


def check_roles(m):
    from collections import Counter
    require(len(m["scenes"])==N and m["count"]==1944,"Wrong sample")
    a,b=[read(HIST/(s+".json")) for s in ("calibration","evaluation")]
    old_split(a,b)
    prior={tuple(v) for item in read(PARENT/"roles.json").values() for v in item["draws"]}
    for prev in (a,b):
        prior.update(tuple(x["reset_jitter"]) for x in prev["scenes"])
    prior.update(tuple(j["reset_jitter"]) for s in read(POOL/"audit/jobs.json") for j in s["jobs"])
    for name in ("revision-replication-20261213-v1","revision-attribution-20261213-v1",
                 "revision-forecast-20261212-v1","revision-isolation-20261213-v1",
                 "revision-pool-a2-20261213-v1","revision-shared-rgb-20261213-v1","revision-io-step90-20261213-v1",
                 "revision-study-stage2-dev-20261212-v1","revision-study-coverage-dev-20261212-v1",
                 "revision-study-guide-dev-20261212-v1","revision-study-nuisance-dev-20261212-v1"):
        path=ROOT/"outputs"/name/"manifest.json"
        if not path.exists():
            continue
        spec=read(path)
        prior.update(tuple(j["reset_jitter"]) for j in spec.get("scenes",[]) if "reset_jitter" in j)
        prior.update(tuple(j["jitter"]) for j in spec.get("blocks",[]) if "jitter" in j)
    prior.add((0.,0.,0.))
    prior.add((.5,0.,0.))
    ids=set()
    for i in range(DRAWS):
        rows=m["scenes"][6*i:6*i+6]
        jit={tuple(x["reset_jitter"]) for x in rows}
        require(len(jit)==1 and not prior.intersection(jit),"Cross-role collision")
        prior.update(jit)
        require({x["regime"] for x in rows}==set(REGIMES) and {x["block"] for x in rows}=={i},"Unbalanced draw")
        for j in rows:
            ids.add(j["scene_id"])
            require(len(j["jobs"])==9 and
                all(sorted(t["command"] for t in j["jobs"] if t["rep"]==r)==list(COMMANDS) for r in range(3))
                and all(sorted(t["position"] for t in j["jobs"] if t["command"]==c)==[0,1,2] for c in COMMANDS),
                "Incomplete rotation")
            ids.update(t["trial"] for t in j["jobs"])
    require(len(ids)==N+COUNT,"Repeated key")
    for k in range(6):
        require(set(Counter(x["regime"] for x in m["scenes"][k::6]).values())=={6},"Order")


def parents():
    locked()
    require(digest(PREV_REPORT/"SHA256SUMS")==PARENT_SHA,"Previous study changed")
    verify(ROOT,ledger(PREV_REPORT/"SHA256SUMS"))
    verify(HIST,read(HIST/"lock.json"))
    verify(FIT,read(FIT/"artifacts.json"))


def register():
    import torch,numpy,cv2,scipy
    from training.revision_study.registry import verify_parents
    from training.revision_encoders import features as enc
    require(not RUN.exists(),"Registration exists")
    parents()
    m=schedule()
    check_roles(m)
    verify(BUNDLE,read(BUNDLE/"seal.json"))
    verify(DEMO,read(DEMO/"seal.json"))
    require("passed" in (REPORT/"preflight.txt").read_text() and read(BUNDLE/"proof.json")["exact"],
            "Preflight required")
    require(digest(enc.CKPT)==enc.SHA,"Encoder mismatch")
    verify(enc.REPO,read(enc.OUT/"protocol.json")["repo"])
    sources=read(FIT.parent/"protocol.json")["sources"]|read(HIST/"protocol.json")["sources"]
    verify(ROOT,sources)
    files=[PLAN,*HERE.rglob("*.py"),BUNDLE/"seal.json",DEMO/"seal.json",REPORT/"preflight.txt",
           PREV_REPORT/"SHA256SUMS",HIST/"lock.json",HIST/"protocol.json",HIST/"closed.json",
           HIST/"calibration.json",HIST/"evaluation.json",FIT/"artifacts.json",
           ROOT/"REVISEWAM_ARCHITECTURE_MASTER.md",ROOT/"training/revision_adaptation/results.py",
           ROOT/"training/revision_stage2/predict.py",ROOT/"training/revision_selective/rank.py",
           ROOT/"training/revision_selective/verify.py",ROOT/"training/revision_adaptation/splits.py"]
    sources.update(hashes(files))
    write(RUN/"manifest.json",m)
    write(RUN/"protocol.json",dict(candidate=CANDIDATE,baseline="v3",sources=sources,arms=ARMS,
        upstream=verify_parents(),registered_ns=time.time_ns(),draws=DRAWS,starts=N,attempts=COUNT,
        radius=RADIUS,statement="One joint sample, no training, no alternate promotion or expanded cohort",
        versions=dict(python=platform.python_version(),torch=str(torch.__version__),scipy=scipy.__version__,
          numpy=numpy.__version__,opencv=cv2.__version__,gpu=torch.cuda.get_device_name())))
    write(RUN/"precommit.json",hashes(RUN.glob("*.json"),RUN))
    OUT.mkdir()
    print("Locked",digest(RUN/"precommit.json"),len(ARMS),"arms",COUNT,"attempts")


def checked():
    verify(RUN,read(RUN/"precommit.json"))
    verify(ROOT,read(RUN/"protocol.json")["sources"])
    m=read(RUN/"manifest.json")
    require(m["split"]=="final-confirmation" and m["count"]==1944 and len(m["scenes"])==216,"Role")
    return m


if __name__=="__main__":
    register()
