"""One-time 112 + 64 development screens. Outputs are excluded from all study fits."""
from collections import defaultdict,Counter
import numpy as np
import torch
from .contracts import OUT,ROOT,REPORT,HERE,GOALS,check,load,digest
from .registry import MANIFEST
from .cohorts import locked,receipt,path,audit_registration
from .effects import ARCHIVE,DEVELOP,check_ready
from .replay import audit,camera,unpack
from .feedback import feedback
from .sensors import tip_pose
from .visual_judge import restore,pair
from .readouts import grouped,ARMS
from .features import dino,patches

NAME="probes"
TEACHER_SHA="036b4b224a72e76796e7e3f4d6d41bfd169bfbfab59a4635a26d863c5fbfda03"


def observed(m,info,visual):
    events=feedback(m,info,visual)
    label=events.pack()
    final=m["q"][-1]
    clear=bool(tip_pose(final)[0][2]>=.090 and final[7:].sum()>=.045)
    label.update(clear=clear)
    if info["status"]!="withdrawn":
        if info["status"]!="sensor_fault":
            label["task"]=False
        return label
    if events.opening is True and not clear:
        for k in ("task","placement","seat_given_opening"):
            label[k]=False
    return label


def pose(folder):
    from training.revision_pool_a_audit.geometry import invert,points,POSE
    rgb=camera(folder/"arrival-wrist.png")
    try:
        p,info=invert(points(rgb)[0])
    except ValueError:
        return None
    return dict(zip(POSE,p.tolist())) if info["valid"] else None


def measure(r,judge):
    f=audit_registration(NAME,r)
    m,cmd,info=audit(r)
    match=load(f/"match.json")
    check(match["reference"]==digest(OUT/"matched"/r["match"]/"seal.json"),"Mismatched shared view")
    visual=judge.predict(*pair(f))[0] if info["status"]=="withdrawn" else "u"
    events=observed(m,info,visual)
    extra=pose(f) if r["role"]=="dev_hand" and events["arrival"] is True else None
    return dict(**r,**events,status=info["status"],trial_seal=digest(f/"seal.json"),
        visual=visual,aligned=match["eligible"],pose=extra)


def action(rows,cfg):
    per=defaultdict(list)
    for r in rows:
        per[r["draw"],r["gap"]].append(r)
    check(len(per)==8 and len(rows)==cfg["attempts"],"Missing action trial")
    records=[]
    for (i,gap),cases in sorted(per.items()):
        eligible=all(r["aligned"] for r in cases)
        menu={g:[r["task"] for r in sorted(cases,key=lambda x:x["repeat"]) if tuple(r["goal"])==g]
                  for g in GOALS}
        check(all(len(x)==2 for x in menu.values()),"Missing menu cell")
        def none(gs):
            return all(menu[g]==[False,False] for g in gs)
        def seats(gs):
            return [list(g) for g in gs if menu[g]==[True,True]]
        rescued=seats(GOALS[3:]) if eligible and none(GOALS[:3]) else []
        records.append(dict(draw=i,gap=gap,matched=eligible,legacy=seats(GOALS[:3]),
                expanded=seats(GOALS),rescued=rescued,unknown=sum(x["task"] is None for x in cases),
                all_miss=none(GOALS),results=[menu[g] for g in GOALS]))
    n=len({x["draw"] for x in records if x["rescued"]})
    return dict(attempts=len(rows),legacy=sum(bool(r["legacy"]) and r["matched"] for r in records),
        expanded=sum(bool(r["expanded"]) and r["matched"] for r in records),
        all_miss=sum(r["all_miss"] and r["matched"] for r in records),
        rescued_draws=n,passed=n>=cfg["min_rescued_draws"],by_preparation=records)


def matched(rows,cfg):
    labels=("depth_mm","longitudinal_mm","pitch_deg","yaw_deg","roll_deg","lateral_mm")
    groups=defaultdict(list)
    for r in rows:
        groups[r["draw"],r["layout"]].append(r)
    selected=[]
    design=[]
    for (i,layout),q in sorted(groups.items()):
        check(sorted((r["mode"],r["repeat"]) for r in q)==
              sorted((name,k) for name in cfg["modes"] for k in (0,1)),"Incomplete pair")
        eligible=all(x["aligned"] and x["arrival"] is True and x["pose"] is not None and
                     x["task"] is not None for x in q)
        diff={}
        if eligible:
            def avg(mode,k):
                return float(np.median([r["pose"][k] for r in q if r["mode"]==mode]))
            diff={k:avg("raised",k)-avg("flat2",k) for k in labels}
            eligible=(abs(diff["depth_mm"])<=cfg["max_median_depth_difference_mm"] and
                     abs(diff["longitudinal_mm"])<=cfg["max_median_longitudinal_difference_mm"])
        if eligible:
            selected.extend(q)
        design.append(dict(draw=i,layout=layout,usable=eligible,differences=diff))
    return selected,design


@torch.inference_mode()
def inputs(rows,cfg):
    from training.revision_study.registry import load_teacher
    from training.world_model.dataset import _finger_features_seq,WRIST_HAND_CROP_FRAC
    from training.revision_study.contracts import image
    e=load_teacher(cfg["historical_teacher_seed"],device="cpu")
    check(e.digest==TEACHER_SHA,"Changed v3 reader")
    code,fixture,wrist=[],[],[]
    for r in rows:
        folder=OUT/"slots"/r["slot"]
        m=unpack(folder/"motion.npz")
        t=load(folder/"outcome.json")["boundaries"]["arrival"]
        q=torch.from_numpy(_finger_features_seq(m["q"][t-3:t+1]))
        hand=image(folder/"arrival-wrist.png",WRIST_HAND_CROP_FRAC)
        nest=unpack(folder/"images.npz")["crops"][0,3]
        v=e.head.fixture(torch.from_numpy(nest).permute(2,0,1)[None].float()/255)
        code.append(e.reader(hand[None],q[None]).flatten().numpy())
        fixture.append(v.flatten().numpy())
        wrist.append((hand.permute(1,2,0).numpy()*255).round().astype(np.uint8))
    e.assert_frozen()
    net=dino()
    token=torch.cat([patches(net,np.stack(wrist[j:j+12])).cpu() for j in range(0,len(wrist),12)])
    return np.stack(code),np.stack(fixture),token.flatten(1).numpy()


def hand(rows,cfg):
    check(len(rows)==cfg["attempts"],"Missing hand trials")
    items,design=matched(rows,cfg)
    counts=Counter(r["draw"] for r in items)
    pos=sum(x["task"] is True for x in items)
    opening=sum(x["opening"] is True for x in items)
    coverage=sum(x["task"] is not None for x in rows)/len(rows)
    checks=dict(draws=len(counts)==8,
        paired=sum(x==8 for x in counts.values())>=cfg["min_complete_matched_draws"],
        release=opening>=cfg["min_openings"],seats=pos>=cfg["min_known_seats"],
        misses=len(items)-pos>=cfg["min_known_misses"],coverage=coverage>=cfg["min_coverage"])
    result=dict(attempts=len(rows),design=design,usable=len(items),positive=pos,opened=opening,
                checks=checks,coverage=coverage,passed=False,status="insufficient")
    if not all(checks.values()):
        return result
    args=inputs(items,cfg)
    for target in ("task","opening","seat_given_opening"):
        result[target]=grouped(items,*args,cfg,target=target)
    main=result["task"]
    if main and len(main["by_draw"])==8:
        scores=main["loss"]
        ok=(main["better"]>=cfg["min_win_draws"] and
            all(scores["nested"]<scores[k] for k in ARMS if k!="nested"))
        result.update(passed=ok,status="positive_screen" if ok else "no_advantage")
    return result


def close():
    torch.set_num_threads(1)
    data=locked(NAME)
    check_ready(NAME,data)
    cfg=load(DEVELOP)
    judge=restore()
    rows=[measure(r,judge) for r in data["rows"]]
    check(len(rows)==176,"Incomplete panels")
    a=action([r for r in rows if r["role"]=="dev_action"],cfg["action"])
    b=hand([r for r in rows if r["role"]=="dev_hand"],cfg["hand"])
    full=dict(schedule=digest(path(NAME)),role="development",metrics=dict(attempts=len(rows)),
              rows=rows,action=a,hand=b)
    report=REPORT/"development.json"
    receipt(report,full)
    branch=dict(cohort=digest(path(NAME)),closed=digest(report),archive=digest(ARCHIVE),
           wider=a["passed"],extra=b["passed"],eligible_k0=data["description"]["k0"]["eligible"])
    receipt(REPORT/"probe-exit.json",branch)
    print(branch,flush=True)


if __name__=="__main__":
    close()
