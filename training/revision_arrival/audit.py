"""Post-hoc arrival comparison. The sensor pass has no access to replay poses."""
import csv
import io
import json
from collections import defaultdict
from itertools import permutations

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from training.revision_study.contracts import COMMANDS, image
from training.revision_study.receipts import publish
from training.revision_stage2.predict import _arrival, load_panel
from training.revision_study.registry import SEEDS
from training.rack_skills import tip_pose
from .metrics import assess, concordance, distance
from .replay import OUT, REPORT, ROOT, STUDIES, jobs, parent, read, verify, digest, require, compare


def save(path,data):
    if path.exists():
        require(data==path.read_bytes(),f"Reproduction changed {path}")
    else:
        publish(path,data)


def table(name,rows):
    stream=io.StringIO()
    w=csv.DictWriter(stream,list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    save(REPORT/name,stream.getvalue().encode())


def mask(rgb):
    u8=np.rint(rgb.numpy().transpose(1,2,0)*255).astype(np.uint8)
    orange=cv2.inRange(cv2.cvtColor(u8,cv2.COLOR_RGB2HSV),(12,60,85),(20,255,255))
    require(orange.any(),"Missing tab")
    return orange


@torch.no_grad()
def sensors(panel,items):
    records={}
    for name,sid in items:
        study=STUDIES[name]
        job,=[j for j in study.plan()["scenes"] if j["scene_id"]==sid]
        nest=image(study.start(job)/"prepickup-nest-crop.png")
        hands=[]
        for c in COMMANDS:
            tid=job["branches"][str(c)]
            folder=study.out/"trials"/tid
            verify(study.out,read(study.out/"audit/attempts"/tid/"receipt.json")["files_sha256"])
            hand=_arrival(folder)
            hands.append(hand)
            with np.load(folder/"encoders.npz",allow_pickle=False) as f:
                q=f["q_arrival_hist"][-4:]
            require(q.shape==(4,9) and np.isfinite(q).all(),"Encoder contract")
            require(tid not in records,"Repeated trial")
            records[tid]=dict(hand=hand,nest=nest,tip=tip_pose(q[-1])[0],features=dict(
                wrist=hand.wrist.numpy(),silhouette=mask(hand.wrist),fingers=hand.fingers.numpy(),
                arm=q[:,:7]),logits={})
        wrist=torch.stack([h.wrist for h in hands])
        fingers=torch.stack([h.fingers for h in hands])
        for s in SEEDS:
            t=panel[s].teacher
            z=t.reader(wrist,fingers)
            embedding=t.reader.img_enc(wrist)
            logits=t.head(z,nest.expand(3,-1,-1,-1))
            for i,c in enumerate(COMMANDS):
                rec=records[job["branches"][str(c)]]
                rec["features"][f"image_{s}"]=embedding[i].numpy()
                rec["features"][f"R_{s}"]=z[i].numpy()
                rec["logits"][s]=float(logits[i])
    return records


def join(items,records):
    """Only after all features are computed, join audit targets and archived logits."""
    groups=defaultdict(list)
    rows=[]
    cache={k:read(v.out/"results/rows.json") for k,v in STUDIES.items()}
    for name,sid in items:
        src=STUDIES[name].out
        job,=[j for j in cache[name] if j["scene_id"]==sid]
        data=read(OUT/sid/"arrival.json")
        for i,c in enumerate(COMMANDS):
            tid=job["branches"][str(c)]
            rec=records[tid]
            tick=compare(src,OUT/sid,tid)
            t=job["traces"][i]
            require(tick==data[tid]["tick"]==t["arrival_tick"],"Time mismatch")
            gt=read(src/"audit/trials"/tid/"ground-truth.json")
            seat=gt["seat_geometry"]
            center=(seat["lower_xy_m"][0]+seat["upper_xy_m"][0])/2
            pose=data[tid]["pose"]
            pitch=Rotation.from_quat(pose[4:7]+pose[3:4]).as_euler("xyz",degrees=True)[1]
            body=job.get("body_mm",142)
            require(job["outcomes"][i]["arrived"] and gt["verdict"]["status"]==job["status"][i],"Grading error")
            row=dict(study=name,reset=job["reset"],body=body,command=c,trial=tid,scene=sid,tick=tick,
                     pitch_deg=float(pitch),dx_mm=1000*(pose[0]-center),tip_x_mm=1000*rec["tip"][0],
                     gap_mm=1000*float(rec["hand"].fingers[-1,2]),released=t["released"],
                     seated=gt["verdict"]["success"])
            for s in SEEDS:
                archived=job["observed"][str(s)]
                code=rec["features"][f"R_{s}"].tolist()
                require(code==archived["code"][i] and rec["logits"][s]==archived["logits"][i],
                        "Changed R or Q output")
                row.update({f"R{s}_{k}":x for k,x in enumerate(code)})
                row[f"score_{s}"]=archived["seat"][i]
            groups[body,c].append(row)
            rows.append(row)
    require(len(rows)==len(records)==63 and len(groups)==9,"Incomplete groups")
    return groups,rows


@torch.no_grad()
def interventions(panel,records,rows):
    """All directed within-group swaps. Fixed-nest rank averages across all original nests."""
    pairs=list(permutations(range(len(rows)),2))
    r=[records[x["trial"]] for x in rows]
    images=torch.stack([x["hand"].wrist for x in r])
    fingers=torch.stack([x["hand"].fingers for x in r])
    nests=torch.stack([x["nest"] for x in r])
    src,dst=map(list,zip(*pairs))
    wins=[x["seated"] for x in rows]
    result=[]
    for s in SEEDS:
        t=panel[s].teacher
        def codes(i,j):
            return t.reader(images[i],fingers[j])
        base=codes(src,src)
        def shift(z):
            return torch.linalg.vector_norm(z-base,dim=1).numpy()
        swaps=[shift(z) for z in (codes(dst,src),codes(src,dst),codes(dst,dst))]
        z=torch.tensor(np.stack([v["features"][f"R_{s}"] for v in r]))
        require(torch.allclose(z[src],base,atol=2e-6,rtol=1e-5),"Swap batch drift")
        matrix=np.stack([t.head(z,n.expand_as(nests)).numpy() for n in nests])
        fixed=[concordance(v,wins) for v in matrix]
        observed=[v["logits"][s] for v in r]
        result.append(dict(seed=s,swaps=len(src),wrist_change=float(np.median(swaps[0])),
            finger_change=float(np.median(swaps[1])),joint_change=float(np.median(swaps[2])),
            score_min=min(v[f"score_{s}"] for v in rows),score_max=max(v[f"score_{s}"] for v in rows),
            win_rank=concordance(observed,wins),
            fixed_nest_rank=float(np.mean(fixed)) if fixed[0] is not None else None,
            fixed_min=min(fixed) if fixed[0] is not None else None,
            fixed_max=max(fixed) if fixed[0] is not None else None))
    return result


def evaluate(panel,records,groups):
    metrics,details,controls=[],[],[]
    for (body,c),all_rows in sorted(groups.items()):
        for scope in ("all","released"):
            rows=[v for v in all_rows if scope=="all" or v["released"]]
            if len(rows)<2:
                continue
            meta=dict(body=body,command=c,scope=scope,n=len(rows),wins=sum(x["seated"] for x in rows))
            studies=[r["study"] for r in rows]
            require(len(set((v["study"],v["reset"]) for v in rows))==len(rows),"Reset leak")
            features=[records[r["trial"]]["features"] for r in rows]
            controls.extend(meta|v for v in interventions(panel,records,rows))
            for key in features[0]:
                d=distance([v[key] for v in features])
                for target in ("pitch_deg","dx_mm"):
                    y=[r[target] for r in rows]
                    for split in ("leave_reset","other_study","within_study"):
                        result=assess(d,studies,y,split)
                        if result is None:
                            continue
                        stats,nn=result
                        label=meta|dict(feature=key,target=target,split=split)
                        metrics.append(label|stats)
                        for x in nn:
                            details.append(label|dict(trial=rows[x["i"]]["trial"],
                                neighbors=" ".join(rows[k]["trial"] for k in x["neighbors"]),
                                nearest=x["nearest"],median=x["median"],random=x["random"]))
    table("alignment.csv",metrics)
    table("neighbors.csv",details)
    table("controls.csv",controls)


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    verify(OUT,read(OUT/"plan.sha256.json"))
    plan=read(OUT/"plan.json")
    verify(ROOT,plan["sources"])
    items=jobs()
    require(items==plan["jobs"],"Inventory drift")
    panel=load_panel()
    hashes={s:v.teacher.hashes() for s,v in panel.items()}
    records=sensors(panel,items)
    verify(OUT,read(OUT/"complete.json"))
    groups,rows=join(items,records)
    table("arrivals.csv",rows)
    evaluate(panel,records,groups)
    for s,v in panel.items():
        v.assert_frozen()
        require(hashes[s]==v.teacher.hashes(),"Weights changed during processing")
    verify(ROOT,plan["sources"])
    proof=dict(complete=digest(OUT/"complete.json"),parents=plan["parents"],sources=plan["sources"],
               seeds={s:v.teacher.provenance for s,v in panel.items()},inputs=len(rows),replayed_codes=len(rows)*3,
               hashes_identical=True,original_logits_identical=True,original_codes_identical=True)
    save(REPORT/"verification.json",(json.dumps(proof,sort_keys=True,indent=2)+"\n").encode())
    print("Verified",len(rows),"arrivals and",3*len(rows),"frozen code and logit pairs")


if __name__=="__main__":
    main()
