"""Disjoint handoff qualification. All decisions are offline and sensor-only.

Reference fitting runs after anonymous possession calls and never supplies
features to the network. Lock challenge predictions before revealing references.
"""
import argparse
import io
from collections import Counter
import cv2
import numpy as np
import torch
from training.revision_v2.contracts import check,digest,load,publish,verify
from training.revision_v2.replay import camera,unpack
from training.revision_v2.features import dino
from training.revision_v2.handoff import arrival
from .handoff_collect import PLAN,STORE,AUTH,LEDGER,ROLES
from .contracts import REPORT,once
from .journal import verify_authority
from .hold_reference import reference,Unseen
from .handoff import MultiViewHandoff21,tensors,windows,location,gate,loss,decision

AUTHORITY=REPORT/(AUTH+"-authority.json")
FIT=REPORT/"handoff-fit.json"
CAL=REPORT/"handoff-calibration.json"
PRED=REPORT/"handoff-locked.json"
RESULT=REPORT/"handoff-challenge.json"
BUNDLE=STORE/"bundle"
ARMS=("wrist","multi")


def cohort(role):
    check(role in ROLES,"Role not registered")
    verify_authority(AUTH,digest(AUTHORITY))
    rec=load(STORE/(role+".json"))
    rows=[r for r in load(LEDGER)["rows"] if r["role"]==role]
    check(rec["role"]==role and rec["authority"]==digest(AUTHORITY) and
          sorted(x["id"] for x in rec["entries"])==sorted(r["slot"] for r in rows),"Unsafe role")
    return rec["entries"]


def packets(token,ref=False):
    d=STORE/"slots"/token["id"]
    check(token["reached"] and digest(d/"seal.json")==token["seal"],"Missing or altered record")
    seal=load(d/"seal.json")
    keys=["arrival-wrist.png","arrival-workspace.png","motion.npz"]
    if ref:
        keys.append("arrival-comparison.png")
    verify(d,{k:seal[k] for k in keys})
    motion=unpack(d/"motion.npz")
    check(set(motion["stage"].tolist())=={0,1},"Unexpected PLACE command")
    obs=camera(d/keys[0]),camera(d/keys[1]),motion["q"][-5:]
    return (*obs,camera(d/keys[-1])) if ref else obs


def allow_read(role):
    if role==ROLES[1]:
        check(load(FIT)["adequate"],"Insufficient fit references")
    elif role==ROLES[2]:
        check(load(PRED)["calibration"]==digest(CAL),"No locked forecast")


def panels(role):
    allow_read(role)
    items=[x for x in cohort(role) if x["reached"]]
    out=STORE/role
    files={}
    for start in range(0,len(items),12):
        tiles=[]
        for k,tok in enumerate(items[start:start+12],start+1):
            wr,ws,q=packets(tok)
            from training.revision_v2.sensors import tip_pose,workspace_camera
            tip=tip_pose(q[-1])[0]
            x,y=np.rint(workspace_camera(1280,960).project(tip)).astype(int)
            tile=np.hstack([cv2.resize(wr[176:880,288:992],(238,238),interpolation=cv2.INTER_AREA),
                            cv2.getRectSubPix(ws,(238,238),(float(x),float(y+30)))])
            cv2.putText(tile,str(k),(6,24),cv2.FONT_HERSHEY_DUPLEX,.8,(20,245,250),2,cv2.LINE_AA)
            tiles.append(tile)
        while len(tiles)%3:
            tiles.append(np.zeros_like(tiles[0]))
        panel=np.vstack([np.hstack(tiles[k:k+3]) for k in range(0,len(tiles),3)])
        ok,encoded=cv2.imencode(".png",cv2.cvtColor(panel,cv2.COLOR_RGB2BGR))
        check(ok,"Panel error")
        name=f"panel-{start//12:02d}.png"
        once(out/name,encoded.tobytes())
        files[name]=digest(out/name)
    once(out/"panels.json",files)
    print(len(items),"visible arrivals",len(files),"anonymous panels")


def label(role,votes):
    allow_read(role)
    out=STORE/role
    items=[x for x in cohort(role) if x["reached"]]
    check(len(items)==len(votes) and set(votes)<=set("hnu"),"One held, absent or unknown vote per pair")
    verify(out,load(out/"panels.json"))
    once(out/"votes.json",dict(calls=votes,panels=digest(out/"panels.json"),
         source="Assistant blinded visual possession judgment from wrist and workspace only"))
    rows=[]
    for vote,token in zip(votes,items,strict=True):
        wr,ws,q,oblique=packets(token,True)
        reason="accepted"
        try:
            fit=reference(ws,wr,oblique,q[-1])
        except Unseen as e:
            fit=None
            reason=str(e)
        if fit and vote!="h":
            fit=None
            reason="unresolved_possession"
            vote="u"
        good=None if vote!="n" else False
        if fit:
            good=gate(q[-1],location(q[-1],fit["centre_mm"]))
        rows.append(dict(**token,held=vote,pose=fit,reason=reason,valid=good))
    once(out/"reference.json",dict(votes=digest(out/"votes.json"),rows=rows))
    print(Counter(x["reason"] for x in rows),Counter(x["valid"] for x in rows))


def refs(role):
    allow_read(role)
    f=STORE/role
    data=load(f/"reference.json")
    check(data["votes"]==digest(f/"votes.json"),"Votes changed")
    for item,row in zip((x for x in cohort(role) if x["reached"]),data["rows"],strict=True):
        check((row["id"],row["seal"])==(item["id"],item["seal"]),"Reference identity")
    return data["rows"]


def batch(items,net,fault="normal"):
    pieces=[]
    for begin in range(0,len(items),12):
        obs=[]
        for t in items[begin:begin+12]:
            wr,ws,q=packets(t)
            if fault=="blackout":
                wr[:]=0
                ws[:]=0
            if fault=="occlude":
                wr[270:720]=0
                ws[:]=0
            if fault=="truncate":
                wr[430:]=0
            obs.append((wr,ws,q))
        pieces.append(tensors(net,obs))
    return tuple(torch.cat(z,dim=0) for z in zip(*pieces))


def fit():
    rows=refs(ROLES[0])
    cfg=load(PLAN)
    settings=cfg["learner"]
    available=sum(r["pose"] is not None for r in rows)
    result=dict(available=available,reached=len(rows),reference=digest(STORE/ROLES[0]/"reference.json"),
             adequate=available>=cfg["qualification"]["min_fit_references"],models={})
    if not result["adequate"]:
        once(FIT,result)
        print("Insufficient training measurements",available)
        return
    BUNDLE.mkdir(parents=True,exist_ok=False)
    net=dino()
    packets_train=batch(rows,net)
    del net
    raw=np.array([r["pose"]["centre_mm"] for r in rows if r["pose"]])
    mu=raw.mean(0)
    sigma=np.maximum(raw.std(0),1.)
    result.update(mean=mu.tolist(),scale=sigma.tolist())
    pose=torch.tensor([bool(r["pose"]) for r in rows],device="cuda")
    def tensor(x):
        return torch.tensor(np.asarray(x),dtype=torch.float32,device="cuda")
    targets=tensor([(r["pose"]["centre_mm"]-mu)/sigma if r["pose"] else np.zeros(3) for r in rows])
    axes=tensor([r["pose"]["axis"] if r["pose"] else [1,0,0] for r in rows])
    possession=tensor([{"u":-1,"h":1,"n":0}[r["held"]] for r in rows])
    for arm in ARMS:
        for seed in settings["seeds"]:
            torch.manual_seed(seed)
            model=MultiViewHandoff21(arm=="wrist").cuda().train()
            opt=torch.optim.AdamW(model.parameters(),lr=settings["lr"],weight_decay=settings["wd"],fused=True)
            scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,settings["steps"])
            for step in range(settings["steps"]):
                ids=torch.randint(len(rows),(16,),device="cuda")
                inputs=[x[ids].clone() for x in packets_train]
                # Last two rows supply camera-failure evidence only.
                for x in inputs[:3]:
                    x[-2:]=0
                mask=pose[ids].clone()
                mask[-2:]=False
                held=possession[ids].clone()
                held[-2:]=-1
                value=loss(model(*inputs),targets[ids],axes[ids],mask,held)
                opt.zero_grad(set_to_none=True)
                value.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
                scheduler.step()
            check(np.isfinite(value.item()),"Unstable fit")
            path=BUNDLE/f"{arm}-{seed}.pt"
            stream=io.BytesIO()
            torch.save(model.cpu().state_dict(),stream)
            publish(path,stream.getvalue())
            result["models"][path.name]=digest(path)
            print(arm,seed,"loss",round(value.item(),4),flush=True)
    once(FIT,result)


@torch.inference_mode()
def predict(arm,inputs):
    cfg=load(FIT)
    verify(BUNDLE,cfg["models"])
    preds=[]
    for seed in load(PLAN)["learner"]["seeds"]:
        model=MultiViewHandoff21(arm=="wrist")
        model.load_state_dict(torch.load(BUNDLE/f"{arm}-{seed}.pt",map_location="cpu",weights_only=True))
        preds.append(model.cuda().eval()(*inputs))
    def col(k):
        return torch.stack([p[k] for p in preds]).cpu().numpy().astype(float)
    mu=np.array(cfg["mean"])
    sd=np.array(cfg["scale"])
    centres=col("centre")*sd+mu
    axis=col("axis").mean(0)
    axis/=np.maximum(np.linalg.norm(axis,axis=1,keepdims=True),1e-8)
    spread=np.sqrt(
        centres.var(0)+np.mean((np.exp(col("logsd"))*sd)**2,axis=0))
    confidence={k:(1/(1+np.exp(-np.clip(col(k),-50,50)))).mean(0) for k in ("visible","held")}
    return [dict(centre_mm=c.tolist(),axis=a.tolist(),sd_mm=s.tolist(),visible=float(v),held=float(h))
            for c,a,s,v,h in zip(centres.mean(0),axis,spread,confidence["visible"],confidence["held"],strict=True)]


def error(p,r):
    return float(np.linalg.norm(np.subtract(p["centre_mm"],r["pose"]["centre_mm"])))


def calibrate():
    check(load(FIT)["adequate"],"Insufficient fit support")
    cfg=load(PLAN)["qualification"]
    rows=refs(ROLES[1])
    use=[i for i,r in enumerate(rows) if r["pose"]]
    result=dict(references=len(use),adequate=len(use)>=cfg["min_cal_references"],fit=digest(FIT),
                labels=digest(STORE/ROLES[1]/"reference.json"),arms={})
    if result["adequate"]:
        net=dino()
        x=batch(rows,net)
        for arm in ARMS:
            pred=predict(arm,x)
            normalized=[error(pred[i],rows[i])/np.linalg.norm(pred[i]["sd_mm"]) for i in use]
            scale=float(np.quantile(normalized,.9,method="higher"))
            threshold=float(max(.5,np.quantile([pred[i]["visible"] for i in use],.05)))
            result["arms"][arm]=dict(factor=scale,threshold=threshold)
    once(CAL,result)
    print(result,flush=True)
    if result["adequate"]:
        lock(net)


def lock(net=None):
    check(load(CAL)["fit"]==digest(FIT) and load(CAL)["adequate"],"No calibration")
    check(not (STORE/ROLES[2]/"votes.json").exists(),"Challenge already exposed")
    if net is None:
        net=dino()
    items=[r for r in cohort(ROLES[2]) if r["reached"]]
    rows=[]
    for tok in items:
        wr,ws,q=packets(tok)
        rows.append(dict(**tok,incumbent=arrival(wr,q[-1]),q=q[-1].tolist()))
    for mode in ("normal","blackout","truncate","occlude"):
        x=batch(items,net,mode)
        for arm in ARMS:
            cal=load(CAL)["arms"][arm]
            for row,valid,p in zip(rows,x[2].cpu().numpy(),predict(arm,x),strict=True):
                accepted=decision(np.asarray(row["q"]),p,valid,cal,arm=="wrist")
                if mode=="normal":
                    row["validity"]=valid.tolist()
                    row[arm]=dict(**p,accepted=accepted)
                else:
                    row[arm][mode]=accepted
    once(PRED,dict(calibration=digest(CAL),rows=rows))


def metrics(rows,arm,cfg):
    def decision_for(r):
        return r[arm] if arm=="incumbent" else r[arm]["accepted"]
    def ratio(a,b):
        return a/b if b else None
    known=[r for r in rows if r["valid"] is not None]
    poses=[r for r in rows if r["pose"]]
    valid=[r for r in known if r["valid"]]
    accepted=sum(decision_for(r) is True for r in valid)
    false=sum(decision_for(r) is True for r in known if not r["valid"])
    unknown=sum(decision_for(r) is True for r in rows if r["valid"] is None)
    record=dict(reached=len(rows),references=len(poses),groups=len({r["group"] for r in poses}),
                valid=len(valid),invalid=len(known)-len(valid),accepted_valid=accepted,false_accept=false,
                rejected_valid=sum(decision_for(r) is False for r in valid),
                unsupported=sum(decision_for(r) is None for r in rows),
                unknown_accepted=unknown,coverage=ratio(accepted,len(valid)))
    if arm=="incumbent":
        return record
    medians=[error(r[arm],r) for r in poses]
    angles=[float(np.rad2deg(np.arccos(np.clip(np.dot(r[arm]["axis"],r["pose"]["axis"]),-1,1)))) for r in poses]
    corrupt={name:ratio(sum(r[arm][name] is not True for r in rows),len(rows)) for name in ("blackout","truncate","occlude")}
    record.update(median_mm=float(np.median(medians)) if poses else None,
                  median_axis_deg=float(np.median(angles)) if poses else None,rejection=corrupt)
    record["passed"]=bool(len(poses)>=cfg["min_reference_per_family"] and
        record["groups"]>=cfg["min_draws_per_family"] and record["invalid"]>=cfg["min_known_invalid"] and
        false<=cfg["max_false_accept"] and unknown==0 and (record["coverage"] or 0)>=cfg["min_coverage_given_reference"]
        and record["median_mm"]<=cfg["max_center_median_mm"] and
        corrupt["blackout"]>=cfg["min_blackout_reject"])
    return record


def report():
    check(load(PRED)["calibration"]==digest(CAL) and load(CAL)["fit"]==digest(FIT),"Changed fit")
    table={r["slot"]:r for r in load(LEDGER)["rows"] if r["role"]==ROLES[2]}
    rows=[]
    for p,r in zip(load(PRED)["rows"],refs(ROLES[2]),strict=True):
        check(p["id"]==r["id"] and p["seal"]==r["seal"],"Changed handoff case")
        a=table[r["id"]]
        rows.append(dict(**r,mode=a["mode"],layout=a["layout"],group=a["group"],
                         **{k:p[k] for k in (*ARMS,"incumbent","validity")}))
    stats={}
    cfg=load(PLAN)["qualification"]
    for family in ("free","flat2","clipped","other"):
        if family in ("free","flat2"):
            sub=[r for r in rows if r["mode"]==family]
        else:
            sub=[r for r in rows if bool(r["validity"][2])==(family=="clipped")]
        stats[family]={arm:metrics(sub,arm,cfg) for arm in (*ARMS,"incumbent")}
    once(RESULT,dict(assigned=len(table),reached=len(rows),predictions=digest(PRED),
        references=digest(STORE/ROLES[2]/"reference.json"),statistics=stats,rows=rows,
        passed=all(stats[k]["multi"]["passed"] for k in ("free","flat2"))))
    for k in ("free","flat2"):
        print(k,stats[k])


if __name__=="__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    cli=argparse.ArgumentParser()
    cli.add_argument("op",choices=["panels","label","fit","calibrate","report","lock"])
    cli.add_argument("role",choices=ROLES,nargs="?")
    cli.add_argument("--votes")
    args=cli.parse_args()
    if args.op=="panels":
        panels(args.role)
    elif args.op=="label":
        label(args.role,args.votes)
    else:
        {"fit":fit,"calibrate":calibrate,"report":report,"lock":lock}[args.op]()
