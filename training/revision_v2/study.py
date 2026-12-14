"""Registered K=0 training with explicit fit and validation roles and restartable units."""
import argparse
import io
import time
import torch
from torch import nn
from training.world_model.models_v2 import (ActionDynamics,BaseWorldModelV2,ExpandableGripReader,
                          FixtureEncoderV2,FactoredScorer,ForecastBank)
from .contracts import HERE,ROOT,OUT,REPORT,check,load,digest,publish,verify,serial
from .effects import ARCHIVE
from .domains import require_scope
from .cohorts import path,locked,receipt
from .dataset import read,CACHE
from .targets import upstream,downstream,weights_digest
from .fit import freeze,train_base,train_placement,restore,checkpoint
from .forecast import train_forecast,sessions
from .controls import train_direct,train_direct_q,SimpleBank
from .rollout import train_step,transitions
from .bundle import code_files,publish_core,load_core
from .policy import models
from .resources import model_budget


STUDY=OUT/"k0"
EXTRA=["study.py","dataset.py","targets.py","fit.py","dynamics.py","rollout.py","policy.py","feedback.py","resources.py"]


def schedule():
    data=locked("archive")
    require_scope("archive",data)
    check(data["description"]["k0"]["eligible"],"Old visual reversal required")
    return data


def enroll():
    data=schedule()
    meta=STUDY/"identity.json"
    sources=code_files()+[HERE/k for k in EXTRA]+[ARCHIVE,REPORT/"probe-exit.json",
            REPORT/"actor-qualified.json",path("archive")]
    attrs=dict(cohort=digest(path("archive")),actor=data["description"]["actor"],
             programs={str(f.relative_to(ROOT)):digest(f) for f in sources})
    receipt(meta,attrs)
    return data,digest(meta)


def data_for(groups,role):
    rows=[r for r in groups if r["role"]==role]
    check(rows and all((OUT/"slots"/r["slot"]/"seal.json").is_file() for r in rows),"Open split")
    data=[read("archive",r) for r in rows]
    sha=digest(serial([digest(CACHE/role/(r["slot"]+".json")) for r in rows]))
    receipt(STUDY/(role+".json"),dict(role=role,keys=[r["slot"] for r in rows],input=sha))
    return rows,data,sha


def step_fit(seed,which):
    data,identity=enroll()
    cfg=load(ARCHIVE)["train"]
    check(seed in cfg["seeds"],"Unregistered seed")
    folder=STUDY/str(seed)
    net=models(OUT/"actors"/data["description"]["model"])
    source="A" if which<2 else "B_old"
    _,train,tsha=data_for(data["rows"],source+"_fit")
    _,valid,vsha=data_for(data["rows"],source+"_valid")
    fit=transitions(train,which)
    held=transitions(valid,which)
    expected=dict(train=tsha,held=vsha,campaign=identity)
    for blind in (False,True):
        name=("blind" if blind else "step")+str(which)
        destination=folder/(name+".pt")
        if destination.with_suffix(".json").exists():
            obj=restore(destination,ActionDynamics(which))
            check(load(destination.with_suffix(".json"))["inputs"]==expected,"Mismatched data")
            continue
        obj,stats=train_step(which,net[which],fit,held,cfg,seed,blind=blind)
        checkpoint(destination,obj,dict(inputs=expected,stats=stats))
        print("STEP",seed,which,blind,stats["validation"],flush=True)


def unit(folder,key,identity,create,fit):
    destination=folder/(key+".pt")
    if destination.with_suffix(".json").exists():
        check(load(destination.with_suffix(".json"))["inputs"]==identity,"Input drift")
        return restore(destination,create())
    model,stats=fit()
    checkpoint(destination,model,dict(inputs=identity,stats=stats))
    print("FIT",key,"seconds",round(stats["seconds"],2),flush=True)
    return model


def build(seed,parts):
    data,stamp=enroll()
    cfg=load(ARCHIVE)
    check(seed in cfg["train"]["seeds"],"Unregistered seed")
    folder=STUDY/str(seed)
    d=data["description"]
    actors=models(OUT/"actors"/d["model"])
    steps={j:restore(folder/f"step{j}.pt",ActionDynamics(j).cuda()) for j in
           (range(3) if parts=="all" else [0,1] if parts=="base" else [2])}
    if parts!="placement":
        x,tr,ta=data_for(data["rows"],"A_fit")
        xv,va,ha=data_for(data["rows"],"A_valid")
        fit,valid=upstream(tr,"cuda"),upstream(va,"cuda")
        check(int(fit["validA"].sum())>=cfg["train"]["min_completed_fit"] and
              int(valid["validA"].sum())>=cfg["train"]["min_valid"],"Thin valid arrivals")
        s,vs=sessions(x),sessions(xv)
        inputs=dict(registry=stamp,fit=ta,validation=ha,steps=[weights_digest(steps[j]) for j in [0,1]])
        bases={}
        for name,disabled in (("base",()),("endpoint_base",(0,1)),("no_grasp_base",(0,)),("no_carry_base",(1,))):
            def make():
                return BaseWorldModelV2(*actors[:2]).cuda()
            def train():
                return train_base(actors,steps,fit,valid,cfg["train"],seed,disabled=disabled)
            bases[name]=unit(folder,name,inputs,make,train)
        if parts=="base":
            return
    y,bt,tb=data_for(data["rows"],"B_old_fit")
    yv,bv,hb=data_for(data["rows"],"B_old_valid")
    placements,held=downstream(bt,"cuda"),downstream(bv,"cuda")
    check(int(placements["entered"].sum())>=cfg["train"]["min_completed_fit"] and
              int(held["entered"].sum())>=cfg["train"]["min_valid"],"Thin placement sample")
    b_inputs=dict(registry=stamp,fit=tb,validation=hb,step=weights_digest(steps[2]))
    downstream_models={}
    for prefix in ("","endpoint_"):
        def make():
            return nn.ModuleList([ExpandableGripReader(),FixtureEncoderV2(),FactoredScorer(actors[2])]).cuda()
        def train():
            bundle,stats=train_placement(actors[2],steps[2],placements,held,cfg["train"],seed,disabled=bool(prefix))
            return nn.ModuleList(bundle),stats
        fitted=unit(folder,prefix+"placement",b_inputs,make,train)
        for k,m in zip(("reader","fixture","score"),fitted):
            downstream_models[prefix+k]=freeze(m)
    if parts=="placement":
        return
    if (folder/"core.json").exists():
        load_core(folder,"cpu")
        return
    modules={**bases,**downstream_models}
    memories={}
    reports={}
    for mode in ("","endpoint_","no_grasp_","no_carry_","no_place_"):
        base=bases["base" if mode=="no_place_" else mode+"base"]
        reader=downstream_models["endpoint_reader" if mode in ("endpoint_","no_place_") else "reader"]
        forecast,mem,stats=train_forecast(base,reader,fit,s,valid,vs,cfg,seed)
        modules[mode+"forecast"]=forecast
        memories[mode+"forecast"]=mem
        reports[mode+"forecast"]=stats
        print("FORECAST",seed,mode,stats["forecast"],flush=True)
    reader=downstream_models["reader"]
    fixture=downstream_models["fixture"]
    direct,mem,stats=train_direct(reader,fit,s,cfg,seed)
    modules["direct"],memories["direct"],reports["direct"]=direct,[mem],stats
    modules["simple"],donors=SimpleBank.make(reader,fit,s)
    modules["direct_q"],reports["direct_q"]=train_direct_q(
                reader,fixture,placements,held,cfg["train"],seed)
    receipt(folder/"predictions.json",reports)
    meta=dict(campaign=stamp,actor=d["actor"],seed=seed,order=list(modules),
              allowed=[i.token for i in s],retrieval=donors,
              history=digest(folder/"predictions.json"),upstream=inputs,placement=b_inputs)
    record=publish_core(folder,modules,memories,meta)
    check(record["signature"]==load_core(folder,"cpu")[2]["signature"],"Export roundtrip")
    print("EXPORTED",seed,record["payload"],flush=True)


def run(which):
    from .collect import active
    from .registry import preflight
    cfg=load(ARCHIVE)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    for seed in cfg["train"]["seeds"]:
        active(preflight())
        for j in (range(3) if which=="all" else (0,1) if which=="base" else (2,)):
            step_fit(seed,j)
        build(seed,which)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=["base","placement","all"])
    phase=p.parse_args().phase
    with model_budget(phase):
        run(phase)
