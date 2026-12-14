"""Train, calibrate then challenge the visual reviewer with no physical supervision."""
import io
import sys
import numpy as np
import torch
from torch.nn import functional as F
import cv2
from training.revision_v2.contracts import ROOT,check,digest,load,publish,verify
from .contracts import REPORT,HERE,once
from .review import VisualJudge21,encode,verdict
from .review_labels import STORE,ANON,entries,inputs,ROLES
from .journal import verify_authority

PLAN=ROOT/"plans/revision-v21-review.json"
FIT=REPORT/"review-fit.json"
CAL=REPORT/"review-calibration.json"
PRED=REPORT/"review-predictions.json"
RESULT=REPORT/"review-challenge.json"
BUNDLE=STORE/"judge"
CLASSES=("s","m","u")


def valid():
    verify_authority("review-acquisition",digest(REPORT/"review-acquisition-authority.json"))
    ids=[x["id"] for role in ROLES for x in entries(role)]
    check(len(ids)==len(set(ids)),"Cross-role image reuse")
    return load(PLAN)


def examples(role):
    packets=[encode(inputs(tok)) for tok in entries(role)]
    x,q=map(np.stack,zip(*packets))
    return torch.tensor(x,device="cuda"),torch.tensor(q,device="cuda")


def annotations(role,purpose):
    check((purpose,role) in (("train",ROLES[0]),("calibrate",ROLES[1]),("report",ROLES[2])),
          "Forbidden supervision")
    if purpose=="calibrate":
        check(FIT.exists(),"Unsealed reviewer")
    if purpose=="report":
        check(PRED.exists(),"Unsealed predictions")
    d=STORE/role
    rec=load(d/"consensus.json")
    check(rec["primary"]==digest(d/"primary.json") and rec["reference"]==digest(REPORT/"reference-check.json"),
          "Changed reference")
    out=[]
    for item,r in zip(entries(role),rec["rows"],strict=True):
        check((r["id"],r["seal"])==(item["id"],item["seal"]) and
              r["consensus"]==(r["first"] if r["first"]==r["second"] else "u"),"Annotation mismatch")
        out.append(r["consensus"])
    return out


def fit():
    cfg=valid()["fit"]
    y=annotations(ROLES[0],"train")
    check(min(y.count(k) for k in CLASSES)>=2,"Unqualified visual classes")
    x,q=examples(ROLES[0])
    y=torch.tensor([CLASSES.index(v) for v in y],device="cuda")
    summaries={}
    BUNDLE.mkdir(parents=True,exist_ok=False)
    publish(BUNDLE/"source.json",dict(train=digest(STORE/ROLES[0]/"consensus.json"),
            cfg=cfg,authority=digest(REPORT/"review-acquisition-authority.json")))
    for seed in cfg["seeds"]:
        torch.manual_seed(seed)
        model=VisualJudge21().cuda().train()
        weights=(len(y)/(3*torch.bincount(y).float())).sqrt()
        opt=torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"],fused=True)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,cfg["steps"])
        for _ in range(cfg["steps"]):
            i=torch.randint(len(y),(cfg["batch"],),device="cuda")
            # Paired exposure gain and mild sensor noise. No scene transformations or IDs.
            inp=x[i].clone()
            rgb=inp[:,:,:,:3]
            gain=.8+.4*torch.rand(len(i),2,1,1,1,1,device="cuda")
            rgb.copy_(((rgb+.5)*gain-.5+torch.randn_like(rgb)*.008).clamp(-.5,.5)*inp[:,:,:,4:5])
            loss=F.cross_entropy(model(inp,q[i]),y[i],weight=weights,label_smoothing=.01)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            sched.step()
        with torch.no_grad():
            logits=model.eval()(x,q)
            summaries[str(seed)]=dict(fit_correct=int((logits.argmax(1)==y).sum()),n=len(y),
                                       parameters=sum(p.numel() for p in model.parameters()))
        buf=io.BytesIO()
        torch.save({k:v.cpu() for k,v in model.state_dict().items()},buf)
        publish(BUNDLE/(str(seed)+".pt"),buf.getvalue())
    publish(BUNDLE/"seal.json",{p.name:digest(p) for p in BUNDLE.iterdir() if p.is_file()})
    once(FIT,dict(seal=digest(BUNDLE/"seal.json"),seeds=summaries,training=digest(STORE/ROLES[0]/"consensus.json")))
    print(summaries)


class Reviewer:
    def __init__(self,device="cuda"):
        verify(BUNDLE,load(BUNDLE/"seal.json"))
        check(load(FIT)["seal"]==digest(BUNDLE/"seal.json"),"Judge checkpoint changed")
        self.device=device
        self.models=[]
        for seed in load(PLAN)["fit"]["seeds"]:
            net=VisualJudge21()
            net.load_state_dict(torch.load(BUNDLE/(str(seed)+".pt"),map_location="cpu",weights_only=True))
            self.models.append(net.eval().requires_grad_(False).to(device))

    @torch.inference_mode()
    def scores(self,x,q):
        return torch.stack([net(x,q).softmax(-1) for net in self.models]).mean(0).cpu().numpy()

    @torch.inference_mode()
    def __call__(self,packet,threshold):
        x,q=encode(packet)
        probs=self.scores(torch.from_numpy(x[None]).to(self.device),torch.from_numpy(q[None]).to(self.device))[0]
        return verdict(probs,q,threshold),probs.tolist()


def proportion(a,n):
    if n==0:
        return dict(n=0,count=a,rate=None,wilson95=None)
    p=a/n
    z=1.959963984540054
    h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))
    ci=[(p+z*z/(2*n)+s*h)/(1+z*z/n) for s in (-1,1)]
    return dict(n=n,count=a,rate=p,wilson95=[float(max(0,ci[0])),float(min(1,ci[1]))])


def metrics(pred,ref,cfg):
    check(len(pred)==len(ref) and len(ref)>0,"Missing results")
    known=[(p,y) for p,y in zip(pred,ref) if "u" not in (p,y)]
    k=len(known)
    yes=ref.count("s")
    no=ref.count("m")
    positive=sum(y=="s" for p,y in known)
    correct=sum(p==y for p,y in known)
    fp=known.count(("s","m"))
    fn=known.count(("m","s"))
    coverage=k/len(ref)
    agreement=correct/max(1,k)
    ok=(len(ref)>=cfg["minimum_parents"] and coverage>=cfg["min_joint_coverage"] and
        agreement>=cfg["min_accuracy"] and min(positive,k-positive)>=cfg["minimum_known_per_class"]
        and fp<=cfg["max_false_seats"])
    return dict(n=len(ref),known=k,known_positives=positive,known_negatives=k-positive,passed=ok,
      reference_unknown=ref.count("u"),predicted_unknown=pred.count("u"),
      accepted=proportion(len(ref)-pred.count("u"),len(ref)),joint_coverage=proportion(k,len(ref)),
      agreement=proportion(correct,k),false_over_misses=proportion(fp,no),
      false_over_positive_calls=proportion(fp,pred.count("s")),
      unresolved_positive_calls=sum(p=="s" and y=="u" for p,y in zip(pred,ref)),
      missed_over_seats=proportion(fn,yes),uncalled_seats=sum(p=="u" and y=="s" for p,y in zip(pred,ref)))


def calibrate():
    cfg=valid()
    ref=annotations(ROLES[1],"calibrate")
    x,q=examples(ROLES[1])
    prob=Reviewer().scores(x,q)
    quality=q.cpu().numpy()
    sweep=[]
    for t in cfg["calibration"]["thresholds"]:
        pred=[verdict(p,z,t) for p,z in zip(prob,quality)]
        sweep.append(dict(t=t,metrics=metrics(pred,ref,cfg["challenge"])))
    chosen=next((x["t"] for x in sweep if x["metrics"]["passed"]),None)
    once(CAL,dict(fit=digest(FIT),labels=digest(STORE/ROLES[1]/"consensus.json"),threshold=chosen,
                  sweep=sweep,scores=prob.tolist(),quality=quality.tolist()))
    print("Calibration",chosen)
    if chosen is None:
        return
    predict()


def predict():
    valid()
    d=load(CAL)
    check(d["fit"]==digest(FIT) and d["threshold"] is not None,"Calibration failed")
    check(not (STORE/ROLES[2]/"primary.json").exists(),"Challenge already open")
    x,q=examples(ROLES[2])
    prob=Reviewer().scores(x,q)
    rows=[]
    for item,p,z in zip(entries(ROLES[2]),prob,q.cpu().numpy(),strict=True):
        rows.append(dict(**item,p=p.tolist(),quality=z.tolist(),call=verdict(p,z,d["threshold"])))
    once(PRED,dict(calibration=digest(CAL),rows=rows))


def report():
    cfg=valid()
    ref=annotations(ROLES[2],"report")
    d=load(PRED)
    check(d["calibration"]==digest(CAL),"Calibration changed")
    # Layout is used only for post-hoc stratification once both reads and predictions close.
    table={r["slot"]:r for r in load(REPORT/"review-assignments.json")["rows"] if r["role"]==ROLES[2]}
    rows=[]
    for item,r,y in zip(entries(ROLES[2]),d["rows"],ref,strict=True):
        check(item["id"]==r["id"] and item["seal"]==r["seal"],"Wrong challenge")
        assignment=table[r["id"]]
        rows.append(dict(id=r["id"],layout=assignment["layout"],mode=assignment["mode"],reference=y,called=r["call"]))
    scores={}
    for layout in cfg["independent_layouts"]:
        subset=[r for r in rows if r["layout"]==layout]
        scores[layout]=metrics([r["called"] for r in subset],[r["reference"] for r in subset],cfg["challenge"])
    once(RESULT,dict(roles=digest(REPORT/"review-assignments.json"),predictions=digest(PRED),
         labels=digest(STORE/ROLES[2]/"consensus.json"),families=scores,rows=rows,
         passed=all(x["passed"] for x in scores.values()),scope="Staged only. Live eligibility untested."))
    print(scores)


if __name__=="__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    {"fit":fit,"calibrate":calibrate,"report":report}[sys.argv[1]]()
