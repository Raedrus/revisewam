"""Experiment custodian. No reserved data are collected during registration."""
import platform,random,time
from pathlib import Path
from collections import Counter
from training.revision_redesign.common import ROOT,COMMANDS,read,write,verify,hashes,publish,digest,require
from training.revision_qualification.protocol import key
from training.revision_pool_a_audit.common import POOL,ledger

HERE=Path(__file__).resolve().parent
RUN=ROOT/"outputs/revision-adaptation-20261213-v1"
PRACTICE=RUN/"practice"
FIT=RUN/"fit"
OUT=RUN/"evaluation"
REPORT=ROOT/"reports/revision-adaptation-20261213"
PARENT=ROOT/"outputs/revision-panel-20261213-v1"
ROLE_SHA="7bd57639eef281a9622f5c91fd9c43a3394976d6092601aa6466d637f810b0ba"
FROZEN=ROOT/"outputs/full-pool-collection-v2"
PLAN=ROOT/"plans/revision-forecast-adaptation.md"
ARCH=ROOT/"outputs/breakaway-hold-repair-v3/models/pool-a-membership.json"
GOAL=[.34,.115,0.]
REGIMES=("IO_free","OI_free","IO_close","IO_16","OI_16","IO_4")
FIXED={f"fixed_{c}":c for c in COMMANDS}
RETRIEVE=("archive_knn","matched_knn","reuse_forecast")
RIDGE=("bias","coord","archive_only","no_replay","primary")
ARMS=("v3",*RETRIEVE,*RIDGE,*FIXED)
LIMITS=dict(extra=8,draws=5,switches=2,penalty=.1,old_weight=.25,neighbors=3)


def unique_sources(groups):
    flat=[h for items in groups.values() for h in items]
    require(len(set(flat))==len(flat),"Duplicate packet lineage")


def complete_arms(result):
    require(set(result)==set(ARMS),"Missing arm")


def split_check(roles):
    groups=[]
    for name,seed,n in (("qualification",478801,6),("adaptation",478802,6),("evaluation",478803,8)):
        r=roles[name]
        require(len(r["draws"])==n and r["seed"]==seed and
                (name=="qualification" or r["status"]=="reserved"),"Role mismatch")
        groups.extend(tuple(v) for v in r["draws"])
    require(len(set(groups))==20,"Cross-role block collision")


def jobs(rng,sid):
    order=list(COMMANDS)
    rng.shuffle(order)
    return [dict(rep=r,command=c,mode="shared",position=k,trial=key(sid,r,c))
            for r in range(3) for k,c in enumerate(order[r:]+order[:r])]


def schedules():
    verify(PARENT,{"roles.json":ROLE_SHA})
    roles=read(PARENT/"roles.json")
    split_check(roles)
    parent=read(PARENT/"manifest.json")
    base=read(POOL/"manifest.json")
    rng=random.Random(478811)
    blocks=[]
    for i,jitter in enumerate(roles["adaptation"]["draws"]):
        sid=key(RUN.name,"practice",i)
        start=dict(scene=sid,gap=16,mode="flat2")
        trials=[start|dict(source=sid,trial=x["trial"],command=x["command"],rep=x["rep"])
                for x in jobs(rng,sid)]
        blocks.append(dict(index=i,jitter=jitter,starts=[start],trials=trials))
    adapt=dict(split="adaptation",blocks=blocks,count=54,seed=478811,goal=GOAL,
               capture=base["capture"],breakaway=base["breakaway"])
    rng=random.Random(478812)
    cells=list(REGIMES)
    rng.shuffle(cells)
    scenes=[]
    for b,jitter in enumerate(roles["evaluation"]["draws"]):
        t=b%len(cells)
        for regime in cells[t:]+cells[:t]:
            template=next(j for j in parent["scenes"] if j["regime"]==regime)
            sid=key(RUN.name,"eval",len(scenes))
            scenes.append(template|dict(block=b,reset=len(scenes),reset_jitter=jitter,scene_id=sid,
                          session_id=key(sid,"execute"),group=key(RUN.name,"draw",b),jobs=jobs(rng,sid)))
    test=dict(split="evaluation",scenes=scenes,count=432,seed=478812,commands=list(COMMANDS),
              capture=parent["capture"],breakaway=parent["breakaway"])
    ids=[x["trial"] for b in blocks for x in b["trials"]]+[x["trial"] for j in scenes for x in j["jobs"]]
    unique_sources({"practice":ids[:54],"evaluation":ids[54:]})
    require(len(ids)==len(set(ids))==486 and not set(ids)&{x["trial"] for j in parent["scenes"] for x in j["jobs"]},
            "Repeated trial")
    return adapt,test


def archive_ids():
    membership=read(ARCH)
    verify(POOL,{"groups.json":membership["sha256"]})
    who=membership["trial_ids"]
    require(len(set(who["train"]))==144 and not set(who["train"])&set(who["development"]),"Pool leakage")
    checks=ledger(POOL/"data.sha256")
    archive=[]
    for tid in sorted(who["train"]):
        p=POOL/"trials"/tid
        verify(p,{"record.json":checks[f"trials/{tid}/record.json"]})
        rec=read(p/"record.json")
        if rec["carry_goal_pose"]==GOAL:
            require(rec["trial_id"]==tid and rec["lifted_encoder"] and rec["arrived_encoder"],"Archive eligibility")
            archive.append(dict(id=tid,command=rec["grasp_offset_mm"]))
    require(Counter(x["command"] for x in archive)=={c:24 for c in COMMANDS},"Archive count")
    return archive


def register():
    import cv2,torch,numpy
    from training.revision_encoders import features as enc
    from training.revision_study.registry import verify_parents
    require(not RUN.exists(),"Run already exists")
    verify(ROOT,ledger(REPORT/"parent-v1.27.sha256"))
    verify(POOL,ledger(POOL/"manifest.sha256"))
    require(digest(POOL/"data.sha256")=="7813dc525ccc644763b7e9d1ee833a1db31af0a776c640214d0eef90d4ec9730","Pool digest")
    parents=verify_parents()
    verify(enc.REPO,read(enc.OUT/"protocol.json")["repo"])
    require(digest(enc.CKPT)==enc.SHA,"DINO digest")
    m,t=schedules()
    ancestor=read(PARENT/"precommit.json")["sources"]
    verify(ROOT,ancestor)
    files=[*HERE.rglob("*.py"),PLAN,ROOT/"outputs/revision-study-baseline-v1.28-20261213/REVISEWAM_ARCHITECTURE_MASTER.md",
           PARENT/"roles.json",PARENT/"closed.json",PARENT/"manifest.json",POOL/"manifest.json",POOL/"data.sha256",
           ARCH,REPORT/"parent-v1.27.sha256",REPORT/"preflight.txt",enc.OUT/"protocol.json",
           ROOT/"training/revision_isolation/collect.py",ROOT/"training/revision_isolation/boundary.py"]
    require("passed" in (REPORT/"preflight.txt").read_text() and not read(PARENT/"closed.json")["qualification"]["core"],
            "Preflight or 3A status")
    registration=dict(name=RUN.name,registered_ns=time.time_ns(),sources=ancestor|hashes(files),
        role_digest=ROLE_SHA,hardware=torch.cuda.get_device_name(),versions=dict(python=platform.python_version(),
        torch=str(torch.__version__),opencv=cv2.__version__,numpy=numpy.__version__,cuda=torch.version.cuda),
        rationale="3A core failed (one of two IO cases). Separate prospective panel-wide utility and retention test.",
        allowlist=["ws","wr","q","hand","fingers"],station=GOAL,
        data_cutoff="Only rack-free past arrivals during fit. Decision RGB and joints only at evaluation.",
        evaluation_steps=45,hardware_mode="single torch thread, fixed CUDA DINOv2, 2 concurrent Isaac workers",
        parent_models=parents,dino=enc.SHA,limits=LIMITS,arms=ARMS,placements=432,practice=54,confirmation=False)
    write(RUN/"practice-plan.json",m)
    write(RUN/"evaluation-plan.json",t)
    write(RUN/"archive.json",archive_ids())
    write(RUN/"protocol.json",registration)
    write(RUN/"precommit.json",hashes(RUN.glob("*.json"),RUN))


def registered():
    verify(RUN,read(RUN/"precommit.json"))
    verify(ROOT,read(RUN/"protocol.json")["sources"])


def practice():
    registered()
    m=read(RUN/"practice-plan.json")
    require(m["split"]=="adaptation" and not (FIT/"lock.json").exists(),"Practice closed")
    return m


def locked():
    registered()
    verify(RUN,read(FIT/"lock.json"))


def checked():
    locked()
    m=read(RUN/"evaluation-plan.json")
    require(m["split"]=="evaluation" and len(m["scenes"])==48,"Wrong role")
    return m


def branch(j,job):
    return j|dict(branches={str(job["command"]):job["trial"]})


if __name__=="__main__":
    register()
