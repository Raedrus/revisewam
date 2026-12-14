"""Equal-update PLACE comparison. No development outcomes, rankings or test data."""
import io
import time
import numpy as np
import torch
from torch.nn import functional as F
from training.revision_v2.contracts import ROOT, check, digest, load, publish, verify
from training.revision_v2.registry import scheduled
from training.revision_v2.precompute import cached
from training.revision_v2.imitate import assemble, mini
from training.revision_v2.actors import SkillActor
from .contracts import PLAN, HERE, OUT, REPORT, PARENT, OLD, once
from .roles import config, schedule, ROLES
from .actors import PlaceActor21, LEARNED
from .corrections import causal_bits, read, DIR
from .journal import bind, capacity, verify_authority

BUNDLE=OUT/"actors"
FIT=REPORT/"fit.json"


def loss_fields(e):
    """Calculate switch labels before any augmentation. Never use the learner as teacher."""
    m=e["mask"]
    check(np.isin(np.round(e["chunk"][...,7][m].astype("float64"),5),[.002,.04]).all(),"Unsupported jaw target")
    mode=e["chunk"][...,7]>=.0225
    prior=np.zeros_like(mode)
    known=np.zeros_like(mode)
    prior[:,1:]=mode[:,:-1]
    known[:,1:]=m[:,:-1]
    prior[1:,0]=mode[:-1,0]
    known[1:,0]=m[:-1,0]
    switch=m & known & (prior!=mode)
    if "opened" not in e:
        e["opened"]=causal_bits(e["q"],e["targets"])
    opened=e["opened"].astype(bool)
    z=e["xyz"][:-1,2]
    phase=np.where(~opened,0,np.where(z<.035,1,np.where(z<.075,2,3)))
    # Give each represented phase equal weight within each trajectory, separately
    # for motor and event labels. Padding and unasked event queries have zero weight.
    def weights(valid):
        w=valid*np.array([1.,.5,.3,.2,.15,.10,.08,.05],np.float32)
        for p in np.unique(phase):
            at=phase==p
            w[at]/=max(w[at].sum(),1.e-12)
        return w/max(w.sum(),1.e-12)
    return dict(switch=switch,opened=e["opened"],weights=weights(m),
                eweights=weights(m & (e["events"]!=-100)))


def data(episodes,device="cuda"):
    check(len(episodes)>0,"No supervision")
    out=assemble(episodes,device)
    longest=out["mask"].shape[1]
    fields=[loss_fields(e) for e in episodes]
    for k in fields[0]:
        x=fields[0][k]
        batch=np.zeros((len(episodes),longest,*x.shape[1:]),dtype=x.dtype)
        for i,f in enumerate(fields):
            batch[i,:len(f[k])]=f[k]
        out[k]=torch.from_numpy(batch).to(device)
    return out


def objective(model,x):
    a,logits,modes=model(x)
    target=x["chunk"]
    da=a[...,:7]-target[...,:7]
    dt=da@x["j"].transpose(-1,-2)
    def huber(y):
        return F.smooth_l1_loss(y,torch.zeros_like(y),reduction="none",beta=.1)
    motor=huber(da/.05).mean(-1)+huber(dt/model.action_scale[:6]).mean(-1)
    if modes is None:
        jaw=huber((a[...,7]-target[...,7])/.020)
    else:
        y=(target[...,7]>=.0225).long()*2
        jaw=F.cross_entropy(modes.flatten(0,-2),y.flatten(),reduction="none").reshape_as(y)
    event=F.cross_entropy(logits.flatten(0,-2),x["events"].flatten(),reduction="none",
           weight=logits.new_tensor([1.,60.,1.])).reshape_as(jaw)
    loss=((motor+1.2*(1+5*x["switch"])*jaw)*x["weights"]).sum((1,2)).mean()
    event_ok=x["eweights"].sum((1,2))>0
    return loss+.04*(event*x["eweights"]).sum()/event_ok.sum().clamp_min(1)


@torch.no_grad()
def diagnostic(model,d):
    # Teacher-forced agreement only, no executed-outcome or promotion interpretation.
    x=mini(d,torch.arange(len(d["goal"]),device="cuda"),False)
    pred,evt,_=model(x)
    valid=x["mask"][:,:,0]
    a=(pred[:,:,0,7]>=.0225)&valid
    y=(x["chunk"][:,:,0,7]>=.0225)&valid
    early=valid & (x["opened"]==0)
    late=valid & (x["opened"]==1)
    stop=(evt[:,:,0].argmax(-1)==1)&valid
    err=pred[:,:,0,:7]-x["chunk"][:,:,0,:7]
    return dict(n=len(valid),early_fp=int((a&~y&early).sum()),early_fn=int((~a&y&early).sum()),
        predicted_open=int(a.any(1).sum()),known_open=int(y.any(1).sum()),post_rows=int(late.sum()),
        post_errors=int(((a!=y)&late).sum()),arm_mae_mrad=float(1000*err[valid].abs().mean()),
        has_finish=int(stop.any(1).sum()),asked=int(valid.sum()))


def fit_one(arm,seed,cfg,parent,demo,queries,key):
    run=BUNDLE/(arm+"-"+str(seed))
    run.mkdir(exist_ok=False,parents=True)
    publish(run/"started.json",dict(arm=arm,seed=seed,authority=key))
    torch.manual_seed(seed)
    model=PlaceActor21(arm).initialize(parent).cuda().train()
    # Initialization creates differently sized layers. Align all sample draws afterwards.
    torch.manual_seed(seed+700000)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=cfg["lr"],
                          weight_decay=cfg["weight_decay"],fused=True)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,cfg["steps"],eta_min=cfg["min_lr"])
    def part(d,n,noise):
        idx=torch.randint(len(d["goal"]),(n,),device="cuda")
        return objective(model,mini(d,idx,True,noise))
    begin=time.monotonic()
    history=[]
    for step in range(1,cfg["steps"]+1):
        opt.zero_grad(set_to_none=True)
        ld=part(demo,cfg["demo_batch"],cfg["demo_noise"])
        lq=part(queries,cfg["query_batch"],cfg["query_noise"])
        loss=(cfg["demo_batch"]*ld+cfg["query_batch"]*lq)/(cfg["demo_batch"]+cfg["query_batch"])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),cfg["clip"],error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        if step%600==0 or step==cfg["steps"]:
            info=dict(step=step,seconds=time.monotonic()-begin,loss=float(loss),
                      demos=diagnostic(model,demo),corrections=diagnostic(model,queries))
            history.append(info)
            print(arm,seed,info,flush=True)
    buf=io.BytesIO()
    torch.save({k:v.cpu() for k,v in model.state_dict().items()},buf)
    publish(run/"place.pt",buf.getvalue())
    rec=dict(arm=arm,seed=seed,authority=key,checkpoint=digest(run/"place.pt"),history=history,
             parameters=sum(p.numel() for p in model.parameters()),
             trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))
    publish(run/"fit.json",rec)
    return rec


def authority(cfg):
    rec=load(REPORT/"queries.json")
    rows=schedule(ROLES[0])
    check(rec["supported"] and len(rows)==32 and
          rec["answers"]=={r["slot"]:digest(DIR/(r["slot"]+".json")) for r in rows},"Query budget")
    files=[PLAN, PARENT/"bundle.json", REPORT/"queries.json",REPORT/"instrument.json", REPORT/"actor_rollin_fit-native.json",
           REPORT/"rollin-interruption.json",REPORT/"place-schedule.json"]
    files += [HERE/(k+".py") for k in ("actors","fit_actor","contracts","roles","events","corrections")]
    files += [ROOT/"training/revision_v2"/(k+".py") for k in ("actors","imitate","precompute","features","control_data")]
    return bind("fit",files,dict(parameters=cfg,fit_slots=sorted(rec["answers"])))


def fit():
    cfg=config()
    capacity(cfg)
    key=authority(cfg["fit"])
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    parent=SkillActor(2)
    parent.load_state_dict(torch.load(PARENT/"place.pt",map_location="cpu",weights_only=True))
    authorized=load(PARENT/"fit.json")["inputs"]
    demos=[r for r in scheduled() if r["role"]=="demo_fit"]
    check(len(demos)==140 and authorized=={r["slot"]:digest(OLD/"imitation"/(r["slot"]+".json"))
                                          for r in demos},"Demo provenance")
    demo=data([cached(r,2) for r in demos])
    rows=schedule(ROLES[0])
    extra={full:data([e for r in rows if (e:=read(r,full))]) for full in (True,False)}
    print("Input shapes",demo["mask"].shape,{k:v["mask"].shape for k,v in extra.items()},flush=True)
    runs={}
    for arm in LEARNED:
        for seed in cfg["fit"]["seeds"]:
            name=arm+"-"+str(seed)
            run=BUNDLE/name
            if not run.exists():
                capacity(cfg)
                fit_one(arm,seed,cfg["fit"],parent,demo,extra[arm in ("P3","P4")],key)
            rec=load(run/"fit.json")
            check(rec["authority"]==key and rec["checkpoint"]==digest(run/"place.pt") and
                  rec["arm"]==arm and rec["seed"]==seed,"Stale fit")
            runs[name]=rec
    weights={k+"/place.pt":rec["checkpoint"] for k,rec in runs.items()}
    once(BUNDLE/"bundle.json",weights)
    once(FIT,dict(authority=key,runs=runs,bundle=digest(BUNDLE/"bundle.json"),
                  rule=cfg["fit"]["rule"],parent=digest(PARENT/"bundle.json")))
    print("FROZEN",verified())


def verified():
    d=load(FIT)
    verify_authority("fit",d["authority"])
    cfg=config()
    check(d["parent"]==cfg["parent"] and d["bundle"]==digest(BUNDLE/"bundle.json"),"Wrong ensemble")
    expected={a+"-"+str(s) for a in LEARNED for s in cfg["fit"]["seeds"]}
    check(set(d["runs"])==expected and
          load(BUNDLE/"bundle.json")=={k+"/place.pt":v["checkpoint"] for k,v in d["runs"].items()},
          "Incomplete ensemble")
    verify(BUNDLE,load(BUNDLE/"bundle.json"))
    return d["bundle"]


if __name__=="__main__":
    fit()
