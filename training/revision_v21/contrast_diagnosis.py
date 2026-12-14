"""Post-study decomposition from RGB and joints. No fit, simulator access or control output."""
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
import torch
from training.revision_v2.actors import point_design
from training.revision_v2.contracts import DEST, check, digest, load, verify
from training.revision_v2.features import wrist_points
from training.revision_v2.replay import camera, unpack
from training.revision_v2.sensors import tip_pose
from .contracts import OUT, REPORT, PARENT, once
from .geometry import Unseen
from .stereo import estimate, space
from .hold_reference import visible_hull, outline, project, oblique_camera
from .visibility import diagnostic

PRED = REPORT / "projection-test.json"
MOTOR = REPORT / "contrast-sensor.json"
OUTPUT = REPORT / "carry-decomposition.json"


def split(target_mm, measured_mm, lift_offset_mm, end_offset_mm):
    """Express both held centers in the final hand basis to separate the three effects."""
    original = 1000. * DEST[0]
    parts = dict(aim=target_mm-original+lift_offset_mm, tracking=measured_mm-target_mm,
                 change=end_offset_mm-lift_offset_mm, total=measured_mm-original+end_offset_mm)
    check(abs(parts["aim"]+parts["tracking"]+parts["change"]-parts["total"]) < 1e-7, "Units")
    return {k:float(v) for k,v in parts.items()}


def agreement(folder, q, params):
    # A projection check against an unused camera. A pass does not establish 3-D truth.
    try:
        ref = outline(visible_hull(camera(folder/"lift-comparison.png")))
        d = outline(project(space(q,np.asarray(params)),oblique_camera()))-ref
        return bool(np.mean(abs(d)<3.5)>=.32 and np.quantile(np.maximum(-d,0.),.95)<=4.)
    except Unseen:
        return None


def read_slot(record, weights):
    path = OUT/"slots"/record["slot"]
    check(record["images"] and record["seal"]==digest(path/"seal.json"), "Detached arrival")
    seal = load(path/"seal.json")
    verify(path,{k:seal[k] for k in ("motion.npz","lift-wrist.png","lift-comparison.png","lift-workspace.png")})
    trace = unpack(path/"motion.npz")
    start = int(np.flatnonzero(trace["stage"]==1)[0])
    last = record["observed"]
    check(start>=4 and start in trace["frames"] and last==int(np.flatnonzero(trace["stage"]==1)[-1])+1,
          "Unexpected lift timing")
    wrist, workspace = [camera(path/("lift-"+k+".png")) for k in ("wrist","workspace")]
    design = point_design(torch.tensor(wrist_points(wrist)).reshape(1,-1))
    target = (torch.tensor(DEST[:2],dtype=torch.float32)+design@weights)[0,0].item()*1000.
    tip, axes, _ = tip_pose(trace["q"][last])
    x_tip = 1000.*tip[0]
    def dx(params):
        return float((axes @ (np.array(params[:3])*[1.,-1.,-1.]))[0])
    d = dict(slot=record["slot"],aim_x=target,tip_x=float(x_tip),track=float(x_tip-target))
    view = record["predictions"]["wrist"]
    if view["stable"]:
        p = view["parameters"]
        d.update(arrival_x=float(x_tip+dx(p)-1000.*DEST[0]),pitch=p[4],
                 arrival_check=record["tests"].get("wrist",{}).get("consistent"))
    h = trace["q"][start-4:start+1]
    try:
        lift = estimate(wrist,workspace,h,wrist_only=True)
        if not lift.stable:
            return d
        params = lift.parameters
        d.update(lift_pitch=params[4],lift_check=agreement(path,h[-1],params))
        if view["stable"]:
            d["parts"] = split(target,x_tip,dx(params),dx(p))
        d["workspace_check"] = diagnostic(wrist,workspace,h,lift)["supported"]
    except Unseen:
        pass
    return d


def describe(rows):
    def stats(xs):
        return dict(n=len(xs),median=float(np.median(xs)),min=float(min(xs)),max=float(max(xs))) if xs else dict(n=0)
    common = [r for r in rows if r.get("lift_check") and r.get("arrival_check") and "parts" in r]
    return dict(n=len(rows),approvals={k:dict(Counter(str(r.get(k)) for r in rows)) for k in
                ("lift_check","arrival_check","workspace_check")},
                **{k:stats([r[k] for r in rows if k in r]) for k in
                   ("aim_x","tip_x","track","arrival_x","pitch","lift_pitch")},
                all_stable={k:stats([r["parts"][k] for r in rows if "parts" in r]) for k in
                            ("aim","tracking","change","total")},
                paired={k:stats([r["parts"][k] for r in common]) for k in ("aim","tracking","change","total")})


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    verify(PARENT,load(PARENT/"bundle.json"))
    w = torch.load(PARENT/"carry.pt",map_location="cpu",weights_only=True)["endpoint"]
    records = load(PRED)["rows"]
    cases = {r["slot"]:r for r in load(MOTOR)["rows"]}
    check(len(records)==len(cases)==len({r["slot"] for r in records})==128,"Lost enrollment")
    rows = []
    for r in records:
        z = read_slot(r,w)
        c = cases[z["slot"]]
        check(r["seal"]==c["seal"] and c["matched"],"Unmatched")
        rows.append(dict(**z,group=c["group"],mode=c["mode"],layout=c["layout"],goal=c["goal"]))
    summary = {m+"_"+str(x):describe([r for r in rows if (r["mode"],r["goal"][0])==(m,x)])
               for m in ("free","flat2") for x in (-12,0,12,32)}
    once(OUTPUT,dict(source=digest(Path(__file__)),forecasts=digest(PRED),sensor=digest(MOTOR),
                     parent=digest(PARENT/"bundle.json"),rows=rows,summary=summary,
                     scope="Post hoc optical estimates. No action selection, training or simulator scores."))
    for k,v in summary.items():
        print(k,[(x,s["n"],round(s["median"],3) if s["n"] else None) for x,s in v["paired"].items()],
              v["arrival_x"].get("median"),v["pitch"].get("median"),v["lift_pitch"].get("median"))


if __name__=="__main__":
    main()
