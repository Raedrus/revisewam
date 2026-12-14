"""Trace unmodified B and comparison RGB through all frozen fixture and scoring layers."""
import cv2
import torch
import numpy as np
from training.revision_v2.contracts import OUT, REPORT, check, load, digest, serial, DEST as GOAL
from training.revision_v2.dataset import read
from training.revision_v2.targets import downstream
from training.revision_v2.fixture_audit import mapping
from training.revision_v2.view_audit import contrast
from training.revision_v2.fit import observed_code
from training.revision_v2.compact import validate
from training.revision_v2.bundle import load_core
from training.revision_v2.choice import issued
from training.revision_v2.cohorts import locked
from training.revision_v2.start_audit import start_only
from training.revision_v2.planning_worker import packet
from training.revision_v2.planner import joint
from training.revision_v2.replay import camera
from training.revision_v2.sensors import workspace_camera,nest_crop,resize
from .provenance import DEST

SEEDS=(17,29,53)


def calibrate():
    cam=workspace_camera(1280,960)
    def proj(x,y,z):
        return cam.project([.34+x/1000,.115+y/1000,z/1000])
    src=np.float32([proj(x,y,8.5) for x,y in ((-80,-52),(80,-52),(80,52),(-80,52))])
    dst=np.float32([[0,0],[383,0],[383,255],[0,255]])
    matrix=cv2.getPerspectiveTransform(src,dst)
    sizes=[]
    # For scale interpretation only. No geometry, class, or raster masks go to a network.
    for sign in (-1,1):
        for y in (-16.5,16.5):
            u=proj(sign*24,y,18)
            s=proj(sign*35,y,18)
            a=cv2.perspectiveTransform(np.array([[u,s]]),matrix)[0]/[3,2]
            sizes.append(dict(raw_shift=float(np.linalg.norm(u-s)),input_shift=float(np.linalg.norm(a[0]-a[1])),
                projected_centres=a.tolist(),width=float(np.linalg.norm(proj(sign*24,y-2.5,18)-proj(sign*24,y+2.5,18)))))
    return src,matrix,sizes


def raw(f):
    p=f/'start-workspace.png'
    check(digest(p)==load(f/'seal.json')[p.name],"Start image integrity")
    return camera(p)


def pair_indices(rows):
    ix=mapping(rows,"nest")
    check(all(rows[i]["jitter"]==rows[j]["jitter"] and rows[i]["layout"]!=rows[j]["layout"]
              for i,j in enumerate(ix)),"Unpaired starts")
    return ix


def spread(rows,x,ix):
    a=x.flatten(1).double()
    stats=contrast(rows,a)
    rms=lambda z:float(z.square().mean().sqrt())
    return {k:v for k,v in stats.items() if k!="paired"}|dict(
        relative=rms(a-a[ix])/max(1e-15,rms(a)),mean_pair_rms=rms(a-a[ix]),
        activation_rms=rms(a),sample_std=float(a.std(0,unbiased=False).mean()))


def trace(net,x):
    stem=net["fixture"].stem
    t=(x-.5)*2
    parts={}
    for i,layer in enumerate(stem.conv):
        t=layer(t)
        if i%2:
            parts["conv"+str(i//2+1)]=t
    grid=stem.grid_proj(stem._append_coords(t)).flatten(1)
    point=stem.spatial(t)
    parts.update(grid=grid,keypoints=point,V=stem.head(torch.cat([grid,point],-1)))
    check(torch.equal(parts["V"],net["fixture"](x)),"Encoder path mismatch")
    return parts


def delta(y,z):
    a,b=y.double().sigmoid(),z.double().sigmoid()
    p,q=a.prod(1),b.prod(1)
    return dict(logit=(y-z).abs().mean(0).tolist(),component=(a-b).abs().mean(0).tolist(),
        joint=float((p-q).abs().mean()),maximum=float((p-q).abs().max()),
        flips=int(((p>.5)!=(q>.5)).sum()),branch_flips=((a>.5)!=(b>.5)).sum(0).tolist())


def discordant(rows,ix,y,net,c,v,g):
    r={}
    for label,out in [("open",y[:,0]),("task",torch.where(y[:,0]==0,0,y[:,1]))]:
        io=torch.tensor([a["layout"]=="IO" for a in rows])
        keep=io&(out!=out[ix])&(out>=0)&(out[ix]>=0)
        def pred(u,w):
            a=net(u,w,g)["logits"].double().sigmoid()
            return a[:,0] if label=="open" else a.prod(-1)
        p=pred(c,v)
        f=pred(c,v[ix])
        # 2 x 2 marginal contrast, hold hand constant for each nest comparison.
        fx=((p-f)+(f[ix]-p[ix]))/2
        hand=((p+f)-(f[ix]+p[ix]))/2
        response=(out-out[ix])[keep]
        def stat(t):
            a=t[keep]*response
            return dict(right=int((a>0).sum()),zero=int((a==0).sum()),mean_signed=float(a.mean()),
                        mean_abs=float(a.abs().mean()))
        r[label]=dict(n=len(response),by_goal=[rows[k]['goal'][0] for k in torch.where(keep)[0].tolist()],
                     fixture=stat(fx),hand=stat(hand),both=stat(p-p[ix]))
    return r


def downstream_test(rows,d,net,ix):
    x=d["nest"]
    c=observed_code(net["reader"],d)
    parts=trace(net,x)
    v=parts["V"]
    g=d['g']
    scorer=net['score']
    a=scorer(c,v,g)
    b=scorer(c,v[ix],g)
    y=a['logits']
    def head(n,z):
        return scorer.outcomes(scorer.head(torch.cat([n,z,c],-1)))
    check(torch.equal(head(v,a["z"]),y),"Head path")
    alt=mapping(rows,"hand")
    response=dict(nest=delta(y,b["logits"]),code_same_goal=delta(y,scorer(c[ix],v,g)["logits"]),
            code_different_goal=delta(y,scorer(c[alt],v,g)["logits"]),
            direct=delta(y,head(v[ix],a["z"])),via_place=delta(y,head(v,b["z"])))
    p=y.double().sigmoid()
    hidx=np.argsort([r['draw'] for r in rows])
    metrics={k:spread(rows,z,ix) for k,z in parts.items()}
    metrics.update(code=spread(rows,c,ix),arrival_rgb=spread(rows,d["hand"],ix))
    metrics["imagined_place_z_relative"]=float((a["z"]-b["z"]).norm()/a["z"].norm())
    # Constant fixture control leaves feature magnitudes in training range.
    mean=net["fixture"](x).mean(0,keepdim=True).expand_as(v)
    response["mean_fixture"]=delta(y,scorer(c,mean,g)["logits"])
    return dict(layers=metrics,effect=response,constant=scorer.outcomes.fixed.tolist(),
        saturation=((p<.01)|(p>.99)).sum(0).tolist(),logit_span=[y.min(0).values.tolist(),y.max(0).values.tolist()],
        contrasts=discordant(rows,ix,d["y"],scorer,c,v,g),
        values=[dict(slot=r["slot"],code=c[i].tolist(),observed=y[i].tolist(),swapped=b["logits"][i].tolist())
                for i,r in enumerate(rows)])


def audit_b(models,role):
    rows=[r for r in locked("archive")["rows"] if r["role"]==role]
    items=[read("archive",r) for r in rows]
    d=downstream(items,"cpu")
    ix=pair_indices(rows)
    check(d["entered"].all(),"Absent PLACE")
    src,matrix,sizes=calibrate()
    rect=[]
    for r,t in zip(rows,items,strict=True):
        img=raw(OUT/'slots'/r['slot'])
        warp=cv2.warpPerspective(img,matrix,(384,256))
        check(np.array_equal(resize(warp),t["nest"]) and np.array_equal(nest_crop(img),t["nest"]),"Wrong model image")
        rect.append(warp)
    maps={}
    for name,x in (("rectified",torch.tensor(np.stack(rect))/255),("input",d["nest"])):
        maps[name]=spread(rows,x,ix)
    rgb=d['nest']
    old=(rgb-rgb[ix]).square().sum((0,1))
    # Fixed broad stripes around both rails, read in image coordinates, diagnostic only.
    band=torch.zeros(128,128,dtype=torch.bool)
    for y in (43,85):
        band[y-8:y+9,24:104]=True
    maps.update(rail_box_fraction=float(band.float().mean()),rgb_difference_energy_fraction=float(old[band].sum()/old.sum()))
    labels=[]
    for i,r in enumerate(rows):
        j=ix[i]
        if r['layout']!='IO':
            continue
        labels.append(dict(draw=r["draw"],goal=r["goal"],io=d['y'][i].tolist(),oi=d['y'][j].tolist(),
                           slots=[r["slot"],rows[j]["slot"]]))
    return dict(n=len(rows),images=maps,pairs=labels,
                models={s:downstream_test(rows,d,net,ix) for s,net in models.items()})


def plans(models):
    panels=load(REPORT/'choice.json')['panels']
    rows=locked("k0_choice")['rows']
    by={r["slot"]:r for r in rows}
    ix=[next(i for i,p in enumerate(panels) if p['layout']!=r['layout'] and p['draw']==r['draw']) for r in panels]
    inputs=[]
    logs=[]
    for r in panels:
        folder=issued(by[r['slots'][0]])
        check(digest(folder)==r["decision"],"Choice seal")
        p=load(folder)
        ff=[OUT/'slots'/s for s in r["slots"]]
        f=next(f for f in ff if load(f/'outcome.json')['shared'])
        start=start_only(f)
        check(digest(packet(start))==p['observation'],"Wrong planner start")
        inputs.append(nest_crop(start.workspace))
        logs.append(p)
    x=torch.tensor(np.stack(inputs)).permute(0,3,1,2).float()/255
    byseed={}
    all_scores=[]
    for k,(seed,net) in enumerate(models.items()):
        v=net['fixture'](x)
        core=[p['trace'][k]['core'] for p in logs]
        c=torch.tensor([p['grip']['arrival'] for p in core]).reshape(-1,4)
        survival=torch.tensor([p['base']['survival'] for p in core]).reshape(-1,3)
        abort=torch.tensor([np.logical_or(p['base']['grasp']['aborted'],p['base']['carry']['aborted']).tolist()
                            for p in core]).reshape(-1)
        goal=torch.tensor(GOAL).expand(len(c),3)
        def outcome(nest):
            q=net["score"](c,nest.repeat_interleave(3,0),goal)
            u=joint(survival,q["logits"]).masked_fill(abort|q["place"]["aborted"],0)
            return u.reshape(-1,3),q['logits']
        y,base=outcome(v)
        alt,changed=outcome(v[ix])
        saved=torch.tensor([p['utility'] for p in core],dtype=torch.double)
        check(torch.equal(y.argmax(1),saved.argmax(1)),"Baseline choice mismatch")
        err=float((base-torch.tensor([p['placement']['logits'] for p in core]).reshape(-1,2)).abs().max())
        check(err<.005,"Baseline logits")
        byseed[seed]=dict(logit_error=err,utility_error=float((y-saved).abs().max()),
            utility_mad=float((y-alt).abs().mean()),flips=int((y.argmax(1)!=alt.argmax(1)).sum()),
            logits=delta(base,changed),mean_code_difference=float((c.view(-1,3,4)-c.view(-1,3,4)[ix]).abs().mean()))
        all_scores.append(torch.stack([y,alt]))
    base,alt=torch.stack(all_scores).mean(0)
    saved=torch.tensor([p['indices']['core'] for p in panels])
    check(torch.equal(saved,base.argmax(1)),"Ensemble replay")
    return dict(models=byseed,n=len(panels),flips=int((alt.argmax(1)!=saved).sum()),
        choice_changes_both=int((saved!=saved[ix]).sum())//2,utility_mad=float((base-alt).abs().mean()),
        rows=[dict(draw=p["draw"],layout=p["layout"],choice=int(saved[i]),swap=int(alt[i].argmax()),
                    scores=base[i].tolist(),counterfactual=alt[i].tolist()) for i,p in enumerate(panels)])


@torch.inference_mode()
def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    src,_,scales=calibrate()
    nets={s:load_core(validate(s),"cpu")[0].eval() for s in SEEDS}
    out=dict(corners=src.tolist(),scale=scales,choice=plans(nets))
    print(out["choice"]["flips"],flush=True)
    for role in ("B_old_valid","B_old_fit"):
        out[role]=audit_b(nets,role)
        print(role,out[role]["n"],flush=True)
    (DEST/'fixture.json').write_bytes(serial(out))


if __name__=="__main__":
    main()

