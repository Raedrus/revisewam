"""Read-only sensor and latent diagnosis on all archived pre-pickup branches."""
from collections import Counter
from itertools import product

import cv2
import numpy as np
import torch

from training.guide_reversal.model_eval import Samples
from training.guide_reversal.observations import seat_label
from training.known_geometry_vq.fit import load_head
from training.world_model.dataset import (
    GRASP_SCALE_MM, PICKUP_WS_CROP_FRAC, WRIST_HAND_CROP_FRAC, WRIST_START_CROP_FRAC,
    _finger_features_seq, _load_rgb,
)

from .common import (
    A, ARCHIVE, COMMANDS, GOAL, KNOWN, ORIGINAL, OUT, ROOT, SEEDS, digest, get_held_offset,
    log, read, seal, verify, write,
)


def hand_view(path):
    full = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if full is None or full.shape != (960,1280,3):
        raise ValueError(f"Unexpected wrist frame size in {path}")
    rgb = cv2.cvtColor(full, cv2.COLOR_BGR2RGB)
    height, width = rgb.shape[:2]
    bounds = [round(f*d) for f,d in zip(WRIST_HAND_CROP_FRAC,(width,height,width,height),strict=True)]
    x0,y0,x1,y1 = bounds
    crop = rgb[y0:y1,x0:x1]
    orange = cv2.inRange(cv2.cvtColor(crop,cv2.COLOR_RGB2HSV),(12,60,85),(20,255,255))
    hits = np.flatnonzero(np.any(orange,axis=1))
    return rgb,crop,dict(top_y=int(y0+hits[0]) if len(hits) else None,
                         frac_orange=float(np.count_nonzero(orange)/orange.size))


def archived_inputs():
    verify(ARCHIVE,read(ARCHIVE/"decisions.sha256.json"))
    verify(ARCHIVE,read(ARCHIVE/"terminal-input.sha256.json"))
    selection = read(KNOWN/"models/selection.json")
    verify(KNOWN,selection["files_sha256"])
    checks = read(ARCHIVE/"scoring/review-receipt.json")
    verify(ARCHIVE,{"scoring/blind-review/labels.txt":checks["review_sha256"],
                    "scoring/blind-review-key.json":checks["key_sha256"]})
    verify(ARCHIVE/"scoring/blind-review",checks["panel_sha256"])
    labels = dict(zip(read(ARCHIVE/"scoring/blind-review-key.json"),
                      [line.split(maxsplit=2)[1] for line in
                       (ARCHIVE/"scoring/blind-review/labels.txt").read_text().splitlines() if line],strict=True))
    grid = read(ARCHIVE/"manifest.json")
    assert len(grid["scenes"])==12 and len(labels)==36
    decisions=read(ARCHIVE/"decisions.json")
    measure=get_held_offset()
    data, starts, arrivals = {},{},{}
    for scene in grid["scenes"]:
        ident=scene["scene_id"]
        path=ARCHIVE/"starts"/ident
        verify(path,read(path/"receipt.json"))
        if decisions[ident]["start_receipt_sha256"] != digest(path/"receipt.json"):
            raise ValueError("Start observation differs from its choice seal")
        with np.load(path/"encoders.npz",allow_pickle=False) as enc:
            starts[ident] = dict(q=enc["q_start"], tip=enc["tip_start"])
        starts[ident].update(ws=_load_rgb(path/"start-workspace.png",PICKUP_WS_CROP_FRAC),
                             wrist=_load_rgb(path/"start-wrist.png",WRIST_START_CROP_FRAC),
                             nest=_load_rgb(path/"prepickup-nest-crop.png"))

        crops,branches={},{}
        for hold in COMMANDS:
            cmd=str(hold)
            tid=scene["branches"][cmd]
            receipt=read(ARCHIVE/"audit/attempts"/tid/"receipt.json")
            verify(ARCHIVE,receipt["files_sha256"])
            folder=ARCHIVE/"trials"/tid
            label=read(folder/"labels.json")["visual_seat"]
            if labels[tid] != label:
                raise ValueError("Published label differs from anonymous review")
            rgb,crops[cmd],visual=hand_view(folder/"arrival-wrist.png")
            with np.load(folder/"encoders.npz",allow_pickle=False) as enc:
                hist=enc["q_arrival_hist"]
                if hist.shape != (4,9) or not np.isfinite(hist).all():
                    raise ValueError(f"Invalid history for {tid}")
                arrivals[tid]=(_load_rgb(folder/"arrival-wrist.png",WRIST_HAND_CROP_FRAC),_finger_features_seq(hist))
            outcomes=read(ARCHIVE/"audit/trials"/tid/"outcomes.json")
            branches[cmd]=dict(trial_id=tid,command_mm=hold,label=label,setting=scene["setting"],
                               pickup_condition=scene["pickup_condition"],lifted=outcomes["lifted"],
                               arrived=outcomes["arrived"],held_offset_mm=measure((None,rgb,hist[-1])),**visual)
        differences={}
        for x,y in (("-12","12"),("12","32")):
            delta=np.abs(crops[x].astype(np.int16)-crops[y])
            differences[f"{x}_vs_{y}"]=dict(sum_rgb_levels=int(delta.sum()),mean_rgb_levels=float(delta.mean()),
                                            mean_unit_interval=float(delta.mean()/255))
        data[ident]=dict(reset=scene["reset"],setting=scene["setting"],pickup_condition=scene["pickup_condition"],
                         branches=branches,raw_crop_l1=differences)
    return data, starts, arrivals, decisions


def prepared_samples():
    splits=read(KNOWN/"splits.json")
    index={j["trial_id"]:j for s in read(ORIGINAL/"audit/jobs.json") for j in s["jobs"]}
    ids=splits["original_train"]
    if len(set(ids))!=96:
        raise ValueError("Expected the exact 96 prepared training references")
    for tid in ids:
        verify(ROOT,splits["inputs_sha256"][tid])
    commands=[index[tid]["grasp_offset_mm"] for tid in ids]
    if Counter(commands)!={hold:32 for hold in COMMANDS}:
        raise ValueError("Each original command needs 32 prepared references")
    return Samples(ORIGINAL,ids), commands


def stack(values):
    return torch.from_numpy(np.stack(values))


def choices(table):
    order=sorted((str(h) for h in COMMANDS),key=table.__getitem__,reverse=True)
    return dict(winner=order[0],runner_up=order[1],margin=table[order[0]]-table[order[1]])


@torch.no_grad()
def analyze(seed, scenes, starts, arrivals, seals, prepared, prepared_commands):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle,original=load_head(seed,"original",device)
    _,repair=load_head(seed,"vq",device)
    codes=prepared.grip_codes(bundle["reader"],device)
    refs={h:codes[[i for i,k in enumerate(prepared_commands) if k==h]].mean(dim=0) for h in COMMANDS}
    all_scenes=list(scenes)
    order=[(sid,str(hold)) for sid,hold in product(all_scenes,COMMANDS)]
    ws,wr,q,tip,nest=(stack([starts[sid][k] for sid,_ in order]).to(device)
                    for k in ("ws","wrist","q","tip","nest"))
    grip_cmd=torch.tensor([[int(h)/GRASP_SCALE_MM] for _,h in order],device=device)
    goal=torch.tensor([GOAL]*len(order),device=device)
    base,adapter,reader=(bundle[k] for k in ("base_model","adapter","reader"))
    # Replay the archived policy's single-sample kernel shapes.
    forecasts=[]
    grips=[]
    for i in range(len(order)):
        a,b,c,t,cmd,target=(value[i:i+1] for value in (ws,wr,q,tip,grip_cmd,goal))
        z0=base.encode_start(a,b,c,t)
        forecast=base.rollout(z0,cmd,target)
        forecasts.append(forecast)
        grips.append(adapter.rollout(a,b,c,z0,forecast["z_lift"],cmd,target)["c_arr_hat"])
    c_fcst=torch.cat(grips)
    pairs=[arrivals[scenes[sid]["branches"][h]["trial_id"]] for sid,h in order]
    c_obs=torch.cat([reader(stack([w]).to(device),stack([f]).to(device)) for w,f in pairs])
    lift,arrive=(torch.cat([value[key] for value in forecasts]).sigmoid().flatten()
                 for key in ("logit_lift","logit_arr"))
    heads={"original":original,"vq":repair}
    probabilities={name:{mode:[float(head(code[i:i+1],nest[i:i+1]).sigmoid()) for i in range(len(order))]
                         for mode,code in (("forecast",c_fcst),("observed",c_obs))}
                   for name,head in heads.items()}
    ref_stack=torch.stack(list(refs.values()))
    references={}
    for setting in ("OI","IO"):
        ids=sorted(sid for sid in scenes if scenes[sid]["setting"]==setting)
        references[setting]={}
        for ident in ids:
            v=stack([starts[ident]["nest"]]*len(refs)).to(device)
            references[setting][ident]={name:dict(zip((str(h) for h in refs),head(ref_stack,v).sigmoid().tolist(),
                                                       strict=True)) for name,head in heads.items()}
    result={sid:dict(branches={}) for sid in all_scenes}
    axis=refs[12]-refs[-12]
    if not axis.norm().item():
        raise ValueError(f"Seed {seed} has identical -12 and +12 centroids")
    drift=0.
    for i,(sid,h) in enumerate(order):
        weight=float(lift[i])*float(arrive[i])
        truth=seals[sid]["seeds"][str(seed)]["branches"][h]
        obs,fcst=c_obs[i],c_fcst[i]
        scores={}
        for name,p in probabilities.items():
            score={mode:scores[i] for mode,scores in p.items()}
            drift=max(drift,abs(score["forecast"]-truth["seat"][name]),
                      abs(weight*score["forecast"]-truth["weighted"][name]))
            scores[name]=dict(seat_prob=score,weighted_prob={mode:v*weight for mode,v in score.items()})
        result[sid]["branches"][h]=dict(
            c_obs=obs.tolist(),c_fcst=fcst.tolist(),obs_fcst_l2=float((obs-fcst).norm()),
            reference_distances={str(hold):float((obs-ref).norm()) for hold,ref in refs.items()},
            minus12_to_plus12_projection=float((obs-refs[-12]).dot(axis)/axis.dot(axis)),
            p_lift=float(lift[i]),p_arr=float(arrive[i]),W=weight,scores=scores)
    if drift>1e-5:
        raise ValueError(f"Seed {seed} forecast replay differs from sealed probabilities by {drift}")
    checks={}
    for sid,data in result.items():
        branches=data["branches"]
        data["winners"]={name:{key:{mode:choices({h:entry["scores"][name][key][mode]
                                                for h,entry in branches.items()})
                                    for mode in ("forecast","observed")}
                               for key in ("seat_prob","weighted_prob")} for name in heads}
        scene=scenes[sid]
        setting,condition=scene["setting"],scene["pickup_condition"]
        if (setting,condition)==("OI","close"):
            a,b=(scene["branches"][h]["top_y"] for h in ("-12","12"))
            delta=float(torch.linalg.vector_norm(torch.tensor(branches["-12"]["c_obs"])-
                                                 torch.tensor(branches["12"]["c_obs"])))
            scores=[branches[h]["scores"]["vq"]["seat_prob"]["observed"] for h in ("-12","12")]
            checks[sid]=dict(top_y_shift=abs(a-b) if a is not None and b is not None else None,
                             observed_code_distance=delta,observed_vq_probabilities=scores)
        if (setting,condition)==("IO","close"):
            data["io_close_plus32_projection"]=branches["32"]["minus12_to_plus12_projection"]
    missed_scenes=[]
    for sid,data in result.items():
        win=data["winners"]["vq"]["seat_prob"]["observed"]["winner"]
        if scenes[sid]["branches"][win]["label"]=="missed":
            missed_scenes.append(dict(scene_id=sid,setting=scenes[sid]["setting"],
                                      pickup_condition=scenes[sid]["pickup_condition"],command_mm=int(win)))
    return dict(centroids={str(h):ref.tolist() for h,ref in refs.items()},prepared_centroid_scores=references,
                scenes=result,max_sealed_forecast_error=drift,oi_close_checks=checks,observed_seat_only_misses=missed_scenes)


def verification(seeds,pool):
    checks={}
    for seed,data in seeds.items():
        close=data["oi_close_checks"]
        checks[f"oi_close_seed_{seed}"]=len(close)==2 and all(
            row["top_y_shift"] is not None and row["top_y_shift"]>=50
            and row["observed_code_distance"]<.20 and min(row["observed_vq_probabilities"])>.98
            for row in close.values())
        if seed in ("0","1"):
            misses = data["observed_seat_only_misses"]
            checks[f"io_free_far_misses_seed_{seed}"]=len(misses)==4 and all(
                row["setting"]=="IO" and row["pickup_condition"] in ("free","far")
                and row["command_mm"]==32 for row in misses)
            checks[f"prepared_plus32_seed_{seed}"]=min(
                row["vq"]["32"] for row in data["prepared_centroid_scores"]["IO"].values())>.98
    checks["pool_a_lift_arrival"]=(pool==dict(count=180,lifted=180,arrived=180))
    return dict(passed=all(checks.values()),checks=checks)


def report(data):
    gate=data["verification"]
    matched="passed" if gate["passed"] else "failed"
    lines=["# Archived breakaway hold diagnosis","",
           f"Stage 0 {matched} on known Fixture A at 24/35 mm. Used all 36 branches across 12 archived scenes.",
           "Centroids use 32 original prepared holds per command. Archive scores use their original shared starts.",
           "", "| Seed | Observed V/Q misses on IO free/far | All observed V/Q misses | "
               "Prepared +32 mm IO probability range | OI close top-row shifts (px) | OI close code distances |",
           "|---:|---:|---:|---:|---|---|"]
    for seed,row in data["seeds"].items():
        misses=row["observed_seat_only_misses"]
        target=sum(m["setting"]=="IO" and m["pickup_condition"] in ("free","far") for m in misses)
        ref=[scores["vq"]["32"] for scores in row["prepared_centroid_scores"]["IO"].values()]
        shift=", ".join(str(r["top_y_shift"]) for r in row["oi_close_checks"].values())
        distances=", ".join(f"{r['observed_code_distance']:.3f}" for r in row["oi_close_checks"].values())
        lines.append(f"| {seed} | {target} | {len(misses)} | {min(ref):.4f}–{max(ref):.4f} | {shift} | {distances} |")
    audit=data["pool_a_transport"]
    lines.extend(("",f"Pool A recorded {audit['lifted']}/{audit['count']} lifts and {audit['arrived']}/{audit['count']} arrivals.",
                  "", "| Prescribed check | Result |","|---|---|"))
    lines.extend(f"| {name} | {'pass' if value else 'fail'} |" for name,value in gate["checks"].items())
    lines.extend(("", "[Branch measurements and replayed scores](archived_diagnosis.json)"))
    return "\n".join(lines)+"\n"


def run():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    target=OUT/"diagnosis"
    target.mkdir(parents=True,exist_ok=True)
    log("diagnose")
    data,starts,arrivals,seals=archived_inputs()
    prepared,commands=prepared_samples()
    archive=[read(p) for p in sorted((A/"trials").glob("*/record.json"))]
    pool=dict(count=len(archive),lifted=sum(r["lifted_encoder"] for r in archive),
              arrived=sum(r["arrived_encoder"] for r in archive))
    seeds={str(seed):analyze(seed,data,starts,arrivals,seals,prepared,commands) for seed in SEEDS}
    gate=verification(seeds,pool)
    result=dict(scenes=data,seeds=seeds,pool_a_transport=pool,verification=gate,
                anchors_sha256=seal(ROOT,[str(p.relative_to(ROOT)) for p in (
                    ARCHIVE/"decisions.sha256.json",ARCHIVE/"terminal-input.sha256.json",
                    KNOWN/"splits.json", KNOWN/"models/selection.json", A/"data.sha256")]))
    write(target/"archived_diagnosis.json",result)
    with (target/"DIAGNOSIS.md").open("x") as stream:
        stream.write(report(result))
    print(gate,flush=True)
    if not gate["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    run()
