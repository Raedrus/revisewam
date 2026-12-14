"""Fixed-budget endpoint training. Actors and the learned step models stay frozen."""
import copy
import io
import time
import numpy as np
import torch
from torch.nn import functional as F
from training.world_model.models_v2 import (BaseWorldModelV2,ExpandableGripReader,FixtureEncoderV2,
                                         FactoredScorer,ForecastBank)
from .contracts import check,digest,publish,load
from .dynamics import mean_if_valid
from .targets import (batch,weights_digest,ordered_support,transport_losses,outcome_losses,
                      conditional_metrics,decorrelate)

STATE_FLOOR=[.02]*64+[.002]*7+[.0005]*2+[.002]*7+[.0005]*2
TIP_FLOOR=[.001,.001,.001,.00025]


def freeze(model):
    return model.eval().requires_grad_(False)


def checkpoint(path,model,meta):
    stream=io.BytesIO()
    torch.save(model.state_dict(),stream)
    publish(path,stream.getvalue())
    publish(path.with_suffix(".json"),dict(weights=weights_digest(model),file=digest(path),**meta))


def restore(path,model):
    receipt=load(path.with_suffix(".json"))
    check(digest(path)==receipt["file"],"Changed checkpoint")
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
    check(weights_digest(model)==receipt["weights"],"Model hash mismatch")
    return freeze(model)


def optimize(modules,steps,config,device,indices,lossfn):
    parameters=[p for m in modules for p in m.parameters() if p.requires_grad]
    check(steps>=1 and len(indices)>0 and parameters,"No trainable support")
    opt=torch.optim.AdamW(parameters,lr=config["lr"],weight_decay=config["weight_decay"])
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.08*config["lr"])
    start=time.monotonic()
    history=[]
    for t in range(steps):
        sample=indices[torch.randint(len(indices),(config["batch_episodes"],),device=device)]
        opt.zero_grad(set_to_none=True)
        terms=lossfn(sample)
        loss=sum(terms.values())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if t==0 or (t+1)%100==0 or t==steps-1:
            history.append(dict(step=t+1,terms={k:float(v.detach()) for k,v in terms.items()}))
    return dict(history=history,updates=steps,seconds=time.monotonic()-start,
                parameters=sum(p.numel() for p in parameters))


def rows(data):
    return torch.arange(len(data["y"]),device=data["y"].device)


def base_loss(model,d):
    pred=model(d["x0"],d["a"],d["g"])
    enter=d["entered"]
    z,recon=model.target(d["Ahand"],d["arrival_q"],d["eA"][:,:3])
    out=transport_losses(pred["survival"],d["y"])
    out["entry"]=mean_if_valid(pred["xL"][:,:-1]/model.enter_units.scale,
                       d["xL"][:,:-1]/model.enter_units.scale,enter)
    out["start_state"]=F.mse_loss(model.start_reconstruction(pred["z0"]),d["x0"][:,:64])
    lift=model.lift_units.normalize(d["eL"])
    arrival=model.arrival_units.normalize(d["eA"])
    out["lift_pose"]=mean_if_valid(model.lift_units.normalize(pred["lift_endpoint"]),lift,d["validL"])
    out["lift_latent"]=mean_if_valid(model.lift_reconstruction(pred["zL"]),lift,d["validL"])
    out["arrival_pose"]=mean_if_valid(model.arrival_units.normalize(pred["arrival_endpoint"]),
                                     arrival,d["validA"])
    out["arrival_latent"]=mean_if_valid(8*pred["zA"],8*z.detach(),d["validA"])
    out["reconstruct"]=mean_if_valid(recon,arrival,d["validA"])
    return out


@torch.no_grad()
def base_metrics(model,d):
    p=model(d["x0"],d["a"],d["g"])
    result={}
    result["support"]=ordered_support(d["y"])
    for stage,k in (("L","lift"),("A","arrival")):
        valid=d["valid"+stage]
        if valid.any():
            delta=(p[k+"_endpoint"]-d["e"+stage])[valid]
            result[k]=dict(n=int(valid.sum()),tip_mm=float(1000*delta[:,:3].norm(dim=-1).mean()),
                       gap_mm=float(1000*delta[:,3].abs().mean()))
    for j,k in enumerate(("lift","carry","arrival")):
        valid=d["y"][:,j]>=0
        if valid.any():
            result[k+"_brier"]=float((p["survival"][valid,j].sigmoid()-d["y"][valid,j]).square().mean())
    result["spread"]={k:float(p[k].std(0,unbiased=False).mean()) for k in ("z0","zL","zA")}
    return result


def train_base(actors,steps,fit,valid,cfg,seed,*,disabled=()):
    torch.manual_seed(seed)
    dev=fit["x0"].device
    model=BaseWorldModelV2(*actors[:2]).to(dev)
    frozen=[]
    for j,part in enumerate((model.grasp,model.carry)):
        part.step=freeze(steps[j])
        part.use_prefix.fill_(j not in disabled)
        frozen.extend([part.actor,part.step])
    before=[weights_digest(m) for m in frozen]
    check(fit["validL"].any() and fit["validA"].any() and fit["entered"].any(),"No valid handoffs")
    model.enter_units.fit(fit["xL"][fit["entered"],:-1],STATE_FLOOR)
    model.lift_units.fit(fit["eL"][fit["validL"]],TIP_FLOOR)
    model.arrival_units.fit(fit["eA"][fit["validA"]],TIP_FLOOR)
    model.survival_support.fit(fit["y"])
    result=optimize([model],cfg["base_updates"],cfg,dev,rows(fit),
                    lambda i:base_loss(model,batch(fit,i)))
    check(before==[weights_digest(m) for m in frozen],"Changed motor policy or dynamics")
    freeze(model)
    result.update(disabled=list(disabled),seed=seed,train=base_metrics(model,fit),
                  validation=base_metrics(model,valid),fixed=model.survival_support.fixed.tolist())
    return model,result


def observed_code(reader,d):
    return reader(d["hand"],d["finger"],d["patch"])


def placement_loss(reader,fixture,score,d,control="core"):
    c=observed_code(reader,d)
    v=fixture(d["nest"])
    p=score(c,v,d["g"])
    aux=score.auxiliary_path(c,v,d["g"])
    eligible=d["entered"]
    actual_end=d["valid_end"]&eligible
    terms=outcome_losses(p["logits"],d["y"])
    units=score.entry_units
    terms["entry"]=mean_if_valid(units.normalize(aux["entry"][:,:-1]),
                      units.normalize(d["entry"][:,:-1]),eligible)
    terms["exit"]=mean_if_valid(score.endpoint_units.normalize(aux["endpoint"][:,:4]),
                      score.endpoint_units.normalize(d["terminal"]),actual_end)
    terms["withdraw"]=mean_if_valid(aux["endpoint"][:,4],d["withdrew"],eligible,"bce")
    terms["wrist"]=mean_if_valid(aux["exit_wrist"],d["exit_wrist"],actual_end)
    if control=="extend":
        terms["decorrelation"]=.01*decorrelate(c)
    return terms


@torch.no_grad()
def placement_metrics(reader,fixture,score,d):
    c=observed_code(reader,d)
    v=fixture(d["nest"])
    p=score(c,v,d["g"])
    aux=conditional_metrics(p["logits"],d["y"])
    mask=d["entered"]
    err=(p["entry"][mask]-d["entry"][mask]).square()
    result=dict(support=ordered_support(d["y"]),events=aux,
         state_mse=float(err.mean()) if len(err) else None,
         hand_std=c[mask].std(0,unbiased=False).tolist() if mask.any() else None,
         rank=int(torch.linalg.matrix_rank(c[mask]-c[mask].mean(0))) if mask.any() else 0,
         fixture_std=float(v.std(0,unbiased=False).mean()))
    if d["valid_end"].any():
        delta=(p["endpoint"][:,:4]-d["terminal"])[d["valid_end"]]
        result["tip_delta_mm"]=float(delta[:,:3].norm(dim=-1).mean()*1000)
        result["exit_gap_mm"]=float(delta[:,3].abs().mean()*1000)
    return result


def train_placement(actor,step,fit,valid,cfg,seed,*,disabled=False,parent=None,control="core"):
    dev=fit["y"].device
    torch.manual_seed(119+seed)
    if parent is None:
        check(control=="core","Missing parent")
        reader=ExpandableGripReader().to(dev)
        fixture=FixtureEncoderV2().to(dev)
        score=FactoredScorer(actor).to(dev)
        score.place.step=freeze(step)
        score.place.use_prefix.fill_(not disabled)
    else:
        check(control in ("score","fixture","extend","width"),"Unknown repair")
        reader,fixture,score=copy.deepcopy(parent)
        score.requires_grad_(control in ("extend","width"))
        score.head.requires_grad_(True)
        freeze(score.place.step)
        freeze(score.place.actor)
        if control=="fixture":
            fixture.requires_grad_(True)
            score.init.requires_grad_(True)
        if control=="extend":
            reader.widen()
            score.widen()
        if control=="width":
            from .controls import WidthControl
            reader=WidthControl(reader).to(dev)
            score.widen()
    hold=fit["entered"]
    end=fit["valid_end"]&hold
    check(hold.any() and end.any() and (fit["y"][:,0]>=0).any(),"No placement supervision")
    if control!="score":
        score.entry_units.fit(fit["entry"][hold,:-1],STATE_FLOOR)
    if control not in ("score","fixture"):
        score.endpoint_units.fit(fit["terminal"][end],TIP_FLOOR)
    score.outcomes.fit(fit["y"])
    frozen=[score.place.actor,score.place.step]
    if parent is not None:
        frozen.append(reader.core)
    before=[weights_digest(m) for m in frozen]
    def objective(i):
        terms=placement_loss(reader,fixture,score,batch(fit,i),control)
        if control in ("score","fixture"):
            terms={k:v for k,v in terms.items() if k in ("opening","seating") or
                   (control=="fixture" and k=="entry")}
        return terms
    stats=optimize([reader,fixture,score],cfg["outcome_updates"],cfg,dev,rows(fit)[hold],objective)
    check(before==[weights_digest(m) for m in frozen],"Changed frozen dependency")
    frozen_models=tuple(map(freeze,(reader,fixture,score)))
    stats.update(seed=seed,control=control,disabled=disabled,
         fixed=score.outcomes.fixed.tolist(),train=placement_metrics(*frozen_models,fit),
         validation=placement_metrics(*frozen_models,valid))
    return frozen_models,stats
