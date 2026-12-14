"""Portable sensor-only planning artifacts and chronological residual banks."""
from dataclasses import asdict,dataclass
import io
from pathlib import Path
import numpy as np
import torch
from torch import nn
from training.world_model.models_v2 import BaseWorldModelV2,ExpandableGripReader,FactoredScorer,FixtureEncoderV2,ForecastBank,state
from .actors import SkillActor
from .controls import SimpleBank,DirectQ,DirectGrip
from .contracts import HERE,ROOT,DEST,PickupV2,check,array,digest,load,publish,verify
from .features import patches,robot,compact,scene_key,wrist_points
from .sensors import images,pickup_frame
from .targets import weights_digest
from .fit import freeze
from .memory import EpisodicMemoryBank,Support
from .planner import Initial,CorePlanner,joint
from .forecast import empty,prior_digest


def pack_memory(m):
    entries=[]
    for row in m.entries:
        v=asdict(row)
        v["prior_groups"]=sorted(row.prior_groups)
        entries.append(v)
    return dict(visual=m.k,action=m.a,entries=entries)


def unpack_memory(d,allowed):
    rows=[Support(**(r|dict(prior_groups=frozenset(r["prior_groups"])))) for r in d["entries"]]
    check(rows,"Empty serialized memory")
    return EpisodicMemoryBank(rows,permitted=set(allowed),reader_sha=rows[0].reader_sha,
            prior_sha=rows[0].prior_sha,visual_scale=d["visual"],action_scale=d["action"])


def code_files():
    return [HERE/n for n in ("bundle.py","controls.py","planner.py","memory.py","forecast.py","actors.py",
                             "actuator.py","features.py","sensors.py","contracts.py")]+[
             ROOT/"training/world_model/models_v2.py",ROOT/"training/world_model/models.py"]


def publish_core(folder,modules,memories,meta):
    streams=io.BytesIO()
    network=nn.ModuleDict(modules)
    torch.save(dict(weights=network.state_dict(),banks={k:[pack_memory(m) for m in v]
            for k,v in memories.items()}),streams)
    publish(folder/"core.pt",streams.getvalue())
    receipt=dict(actor=meta["actor"],signature=weights_digest(network),payload=digest(streams.getvalue()),
        programs={str(f.relative_to(ROOT)):digest(f) for f in code_files()},meta=meta)
    publish(folder/"core.json",receipt)
    return receipt


def load_core(folder,device):
    record=load(folder/"core.json")
    check(record["payload"]==digest(folder/"core.pt"),"Corrupt artifact")
    verify(ROOT,record["programs"])
    payload=torch.load(folder/"core.pt",map_location=device,weights_only=True)
    parts={}
    for k in {k.split(".")[0] for k in payload["weights"]}:
        if k in ("base","endpoint_base","no_grasp_base","no_carry_base"):
            item=BaseWorldModelV2(SkillActor(0),SkillActor(1))
        elif k in ("score","endpoint_score"):
            item=FactoredScorer(SkillActor(2))
        elif k=="simple":
            item=SimpleBank(len(payload["weights"]["simple.keys"]))
        elif k.endswith("forecast"):
            item=ForecastBank()
        else:
            item={"reader":ExpandableGripReader,"fixture":FixtureEncoderV2,"direct":DirectGrip,
                  "direct_q":DirectQ,"endpoint_reader":ExpandableGripReader,
                  "endpoint_fixture":FixtureEncoderV2}[k]()
        parts[k]=item.to(device)
    modules=nn.ModuleDict({k:parts[k] for k in record["meta"]["order"]})
    modules.load_state_dict(payload["weights"],strict=True)
    check(weights_digest(modules)==record["signature"],"Wrong planning weights")
    banks={k:[unpack_memory(d,record["meta"]["allowed"]) for d in values] for k,values in payload["banks"].items()}
    for name,reader in (("forecast","reader"),("endpoint_forecast","endpoint_reader"),
                        ("no_grasp_forecast","reader"),("no_carry_forecast","reader"),
                        ("no_place_forecast","endpoint_reader"),("direct","reader")):
        if name not in banks:
            continue
        reader_id=weights_digest(modules[reader])
        for i,m in enumerate(banks[name]):
            if name=="direct":
                q=modules[name]
                prior=weights_digest(nn.ModuleList([q.embedding,q.block.f,q.block.lift,q.block.carry,
                                                   q.block.codes,q.block.visual_units]))
            else:
                prior=prior_digest(modules[name].branches[i])
            check(all(r.reader_sha==reader_id and r.prior_sha==prior for r in m.entries),
                  "Stale reader or residual prior")
    return freeze(modules),banks,record


@dataclass(frozen=True,slots=True)
class Start:
    workspace: np.ndarray
    wrist: np.ndarray
    measured: np.ndarray
    previous: np.ndarray

    def __post_init__(self):
        for v in (self.workspace,self.wrist):
            check(v.shape==(960,1280,3) and v.dtype==np.uint8,"Raw RGB required")
        array(self.measured,(5,9))
        array(self.previous,(9,))


@torch.inference_mode()
def encode(start,actor,net):
    check(type(start) is Start and actor.skill==0,"Start-only call")
    q=start.measured[-1]
    views=images(start.workspace,start.wrist)
    xyz,axis=pickup_frame(start.workspace,start.wrist,q)
    pos,_,_=robot(q)
    patch=patches(net,views[:2])
    key=torch.as_tensor(scene_key(patch.cpu().numpy()),device=patch.device,dtype=torch.float64)
    desc=patch.mean((-1,-2)).reshape(1,768)
    def v(a):
        return torch.as_tensor(a,device=patch.device,dtype=torch.float32)
    raw=v(compact(views[None,:2]))
    vision=actor.encode_vision(desc,raw)
    ctx=actor.context(v(wrist_points(start.wrist))[None],v(pos)[None],v(np.zeros(6))[None])
    b,_=actor.observe(v(q)[None,None],v(start.previous)[None,None],v(pos)[None,None],
            v(np.zeros(6))[None,None],v(q-start.measured[-2])[None,None],v([[0.]]),vision[:,None],ctx[:,None])
    x=state(b[0,0],v(q),v(start.previous),v([0.]))
    return dict(x=x,key=key,frame=v(np.r_[xyz[:2],axis]),pooled=desc[0],nest=v(views[3]).permute(2,0,1)/255)


def read_context(banks,key,norm,g,cutoff):
    contexts=[]
    receipts=[]
    for memory in banks:
        values,used=memory.read(key,norm,g,group="external",session="external",cutoff=cutoff)
        contexts.append(values)
        receipts.append(used)
    return contexts,receipts


@torch.inference_mode()
def scores(m,banks,d,candidates,cutoff):
    ref=d["x"]
    n=len(candidates)
    norm=ref.new_tensor(np.stack([c.normalized() for c in candidates]))
    g=ref.new_tensor(DEST).expand(n,3)
    def evidence(fixture):
        return Initial(ref,d["frame"],d["pooled"],m[fixture](d["nest"][None])[0])
    context={}
    donor={}
    for k,bank in banks.items():
        context[k],donor[k]=read_context(bank,d["key"],norm,g[0],cutoff)
    s=evidence("fixture")
    main=CorePlanner(m["base"],m["forecast"],m["score"])
    chosen=main.decide(s,candidates,context["forecast"])
    estimates=dict(core=chosen["utility"])
    traces={"core":chosen}
    survival=chosen["base"]["survival"]
    transport=chosen["base"]["grasp"]["aborted"]|chosen["base"]["carry"]["aborted"]
    def combine(label,code):
        q=m["score"](code,s.v.expand(n,32),g)
        estimates[label]=joint(survival,q["logits"]).masked_fill(transport|q["place"]["aborted"],0.)
    estimates["empty"]=main.decide(s,candidates,empty(norm))["utility"]
    q=m["direct_q"](chosen["grip"]["arrival"],s.v.expand(n,32))
    estimates["direct_q"]=joint(survival,q).masked_fill(transport,0.)
    combine("direct",m["direct"](d["pooled"].expand(n,-1),norm,g,context["direct"][0])["arrival"])
    memory=banks["forecast"][0]
    avg,sub=m["simple"](d["key"],norm,memory.k,memory.a)
    combine("mean",avg)
    combine("retrieval",sub)
    for mode in ("endpoint","no_grasp","no_carry","no_place"):
        if mode+"_forecast" not in m:
            continue
        bname="base" if mode=="no_place" else mode+"_base"
        qname="endpoint_score" if mode in ("endpoint","no_place") else "score"
        fixture="endpoint_fixture" if mode in ("endpoint","no_place") else "fixture"
        alt=CorePlanner(m[bname],m[mode+"_forecast"],m[qname])
        traces[mode]=alt.decide(evidence(fixture),candidates,context[mode+"_forecast"])
        estimates[mode]=traces[mode]["utility"]
    for label,val in estimates.items():
        check(torch.isfinite(val).all() and float(val.max())>0,"No viable action for "+label)
    return estimates,traces,donor


def mean_decision(seed_scores):
    check(seed_scores and all(x.keys()==seed_scores[0].keys() for x in seed_scores),"Unmatched arms")
    result={}
    for k in seed_scores[0]:
        scores=torch.stack([x[k].double() for x in seed_scores])
        check(scores.isfinite().all() and scores.min()>=0 and scores.max()<=1,"Utility")
        p=scores.mean(0)
        result[k]=dict(index=int(p.argmax()),values=p.tolist(),per_seed=scores.tolist())
    return result
