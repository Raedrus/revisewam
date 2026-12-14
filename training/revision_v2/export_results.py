"""Audit a complete registered model fit without selecting a seed or using task grades."""
import torch
from .contracts import ROOT,OUT,REPORT,load,verify,check,digest
from .cohorts import receipt,path,locked
from .compact import COMPACT,validate as compact_folder
from .study import STUDY
from .effects import ARCHIVE
from .bundle import load_core
from .targets import weights_digest
from .policy import models

SKILL=("grasp","carry","place")
BASE=("base","endpoint_base","no_grasp_base","no_carry_base")
NAMES=(*BASE,"placement","endpoint_placement",*(f"{k}{j}" for j in range(3) for k in ("step","blind")))


def size(module):
    weights=list(module.parameters())
    buffers=list(module.buffers())
    return dict(parameters=sum(t.numel() for t in weights),
                weight_bytes=sum(t.numel()*t.element_size() for t in weights),
                buffer_bytes=sum(t.numel()*t.element_size() for t in buffers))


def extract(seed,campaign,roles,reference):
    folder=STUDY/str(seed)
    blocks={}
    for name in NAMES:
        r=load(folder/(name+".json"))
        check(digest(folder/(name+".pt"))==r["file"],"Bad checkpoint "+name)
        expected=r["inputs"]
        stage="B_old" if name.endswith("2") or "placement" in name else "A"
        check(expected.get("campaign",expected.get("registry"))==campaign and
              expected.get("fit",expected.get("train"))==roles[stage+"_fit"]["input"] and
              expected.get("held",expected.get("validation"))==roles[stage+"_valid"]["input"],
              "Wrong training or evaluation evidence")
        blocks[name]=r
    step={}
    for j in range(3):
        a,b=(blocks[k+str(j)]["stats"] for k in ("step","blind"))
        check(not a["blind"] and b["blind"] and a["seed"]==b["seed"]==seed and
              a["n"]==b["n"] and a["validation"]["persistence"]==b["validation"]["persistence"],
              "Mismatched action control")
        step[str(j)]=dict(train=a["n"],valid=a["validation"]["n"],action=a["validation"]["prediction"],
               blind=b["validation"]["prediction"],persistence=a["validation"]["persistence"],
               matched_train=a["eligible"],blind_matched_train=b["eligible"])
    import time
    for _ in range(90):
        if (REPORT/f"compact-{seed}.json").is_file():
            break
        time.sleep(2)
    m,banks,p=load_core(compact_folder(seed),"cpu")
    check(p["meta"]["actor"]==p["actor"] and p["meta"]["campaign"]==campaign and
          p["meta"]["history"]==digest(folder/"predictions.json"),"Core history mismatch")
    roll=(m["base"].grasp,m["base"].carry,m["score"].place)
    check(all(weights_digest(r.actor)==reference[j] for j,r in enumerate(roll)),"Changed frozen policy")
    check(all(bool(r.use_prefix) for r in roll) and
          not any(bool(r.use_prefix) for r in (m["endpoint_base"].grasp,m["endpoint_base"].carry,
                                              m["endpoint_score"].place)),"Ablation drift")
    for j,r in enumerate(roll):
        d=torch.load(folder/f"step{j}.pt",map_location="cpu",weights_only=True)
        check(d.keys()==r.step.state_dict().keys() and
              all(torch.equal(t,r.step.state_dict()[k]) for k,t in d.items()),"Step model mutated")
    episodes={k:[dict(entries=len(v.entries),ids=[r.source for r in v.entries]) for v in vv]
              for k,vv in banks.items()}
    view=torch.nn.ModuleList([m[k] for k in ("base","forecast","fixture","score")])
    prior=[r.actor for r in roll]
    return dict(step=step,models=blocks,core=p,history=load(folder/"predictions.json"),memory=episodes,
        size=dict(by_module={k:size(v) for k,v in m.items()},complete_package=size(m),
                  planner=size(view),policy_parameters=sum(size(x)["parameters"] for x in prior),
                  payload_bytes=(COMPACT/str(seed)/"core.pt").stat().st_size))


def run():
    torch.set_num_threads(1)
    data=locked("archive")
    cfg=load(ARCHIVE)["train"]
    identity=load(STUDY/"identity.json")
    verify(ROOT,identity["programs"])
    campaign=digest(STUDY/"identity.json")
    check(identity["cohort"]==digest(path("archive")),"Enrollment mismatch")
    roles={k:load(STUDY/(k+".json")) for k in ("A_fit","A_valid","B_old_fit","B_old_valid")}
    for role,r in roles.items():
        check(r["keys"]==[d["slot"] for d in data["rows"] if d["role"]==role],"Role index")
    actors=models(OUT/"actors"/data["description"]["model"])
    actor_hashes=[weights_digest(x) for x in actors]
    seeds={str(s):extract(s,campaign,roles,actor_hashes) for s in cfg["seeds"]}
    receipt(REPORT/"model-summary.json",dict(plan=digest(ARCHIVE),campaign=campaign,identity=identity,
        actor_hashes=actor_hashes,roles=roles,seeds=seeds))
    print("Verified",len(seeds),"seeds and",len(NAMES)*len(seeds),"intermediate checkpoints")


if __name__=="__main__":
    run()
