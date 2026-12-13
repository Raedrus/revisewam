"""Stage 3 paired physical qualification. Primary outcome contracts are in PLAN."""
import numpy as np

from training.guide_reversal.smoke import landmarks, rgb128
from training.revision_study.receipts import verify, write
from .geometry import build_runner, verify_geometry
from .old_heads import fixed_controls, sources
from .protocol import CODE, ROOT, COMMANDS, read, require

NAME = "revision-study-guide-dev-20261212-v1"
SEED = 476302
BLOCKS = 3
PLAN = "plans/revision-guide-qualification.md"
CELLS = [dict(side="left",lip="far",layout=layout,variant="base",body_mm=length,
              lip_mm=-12,guide_mm=[38,38]) for layout,length in (("long",142),("short",104))]
CELLS += [dict(side="right",lip="near",layout=layout,variant="base",body_mm=142,
               lip_mm=32,guide_mm=pair) for layout,pair in (("IO",[24,35]),("OI",[35,24]))]


def parent_files():
    c = ROOT/"outputs/revision-study-coverage-dev-20261212-v1"
    verify(c,{"closed.json":"54db5f03dc1f04762238fcf07db76bc94c2ec15f91a1a2b73000462652d8543b",
              "manifest.json":"7efe1e6bf8c4f488e579fe699fe928c2f823b5b5d780b25ae4a949f34e522149"})
    require(read(c/"closed.json")["gate"]["passed"],"Coverage gate not met")
    return [c/"closed.json",c/"manifest.json",CODE/"geometry.py",CODE/"campaign.py",CODE/"trace_check.py",
            ROOT/"training/guide_reversal/smoke.py",ROOT/"plans/revision-coverage.md",*sources()]


def validate_capture(out,plan):
    paths = []
    measurements = {}
    for j in plan["scenes"]:
        sid = j["scene_id"]
        path = out/"interventions"/f"capture-{sid}.json"
        verify_geometry(j,read(path))
        paths.append(path)
        rgb = rgb128(out/"starts"/sid/"prepickup-nest-crop.png")
        require(rgb.shape==(128,128,3) and np.std(rgb)>2,"Missing fixture image")
        try:
            measurements[sid] = landmarks(rgb)
        except ValueError as error:
            measurements[sid] = {"unresolved":str(error)}
    controls=out/"historical-controls.json"
    write(controls,fixed_controls(out,plan))
    visual=out/"capture-landmarks.json"
    write(visual,measurements)
    return [*paths,controls,visual]


def check_capture_replay(study):
    out=study.out
    plan=study.plan()
    study.choices(plan)
    require(not (out/"audit/attempts").exists(), "Pre-execution check only")
    require(read(out/"historical-controls.json")==fixed_controls(out,plan),"Historical readback mismatch")
    print("Verified both old-head predictions before execution")


def movement(out,j,c):
    tid=j["branches"][str(c)]
    log=read(out/"interventions"/f"grasp-{tid}.json")
    require(log["trial_id"]==tid and log["command_mm"]==c and log["use"]=="evaluation_only","Wrong trial")
    frames=log["frames"]
    marks=log["markers"]
    require([x["tick"] for x in frames]==list(range(frames[0]["tick"],frames[0]["tick"]+len(frames))),
            "Missing pickup samples")
    a,b=marks["light_close"],marks["stroke_end"]
    require(0<a<b<=marks["clamped"]<=marks["obs"]==len(frames)-1,"Wrong grasp phase order")
    axis=np.array(log["axis_rgb"],float)
    axis/=np.linalg.norm(axis)
    def shift(k):
        return 1000*float((np.array(frames[a][k][:2])-frames[b][k][:2])@axis)
    require(abs(shift("tip")-log["measured_stroke_mm"])<1e-6,"Measured stroke mismatch")
    return dict(trial_id=tid,command_mm=c,tip_slide_mm=shift("tip"),tab_slide_mm=shift("pose"),
                tab_x_end_mm=frames[b]["pose"][0]*1000,tab_x_before_mm=frames[a]["pose"][0]*1000,
                tab_rgb_mm=[p*1000 for p in log["tab_rgb"]])


def verified_rows(out, rows):
    checks={}
    controls=read(out/"historical-controls.json")
    for j in rows:
        sid=j["scene_id"]
        geometry=read(out/"interventions"/f"capture-{sid}.json")
        require(geometry==read(out/"interventions"/f"execute-{sid}.json"),"Layout changed")
        verify_geometry(j,geometry)
        for s in ("0","1","2"):
            for scores in controls[sid][s].values():
                require(scores["transport"]==j["seeds"][s]["incumbent"]["transport"],"Transport mismatch")
        checks[sid]=dict(grasp=[movement(out,j,c) for c in COMMANDS],
                         wins=[c for c,y in zip(COMMANDS,j["status"]) if y=="seated"])
    return checks


def matched(a,b):
    diffs=[]
    for i in (0,1):
        u,v=a["outcomes"][i],b["outcomes"][i]
        if u["held_offset"] is None or v["held_offset"] is None:
            return False
        diffs.append(abs(u["held_offset"]-v["held_offset"]))
    return all(x["arrived"] for j in (a,b) for x in j["outcomes"]) and max(diffs)<=3.


def assess(out,rows):
    checks=verified_rows(out,rows)
    pairs=[]
    for b in range(BLOCKS):
        jobs={j["layout"]:j for j in rows if j["reset"]==b}
        io,oi=jobs["IO"],jobs["OI"]
        wins={k:checks[j["scene_id"]]["wins"] for k,j in jobs.items()}
        comparable=matched(io,oi)
        pairs.append(dict(reset=b,wins=wins,matched=comparable,repeat=io["repeat"],
                          reversal=comparable and wins["IO"]==[12] and wins["OI"]==[-12],
                          fixed_rgb=io["references"]["gap_aware"]==oi["references"]["gap_aware"]))
    passed=sum(p["reversal"] for p in pairs)>=2 and pairs[-1]["reversal"]
    return dict(passed=passed,blocks=pairs,execution=checks)


if __name__=="__main__":
    import sys, torch
    from .protocol import Study
    torch.set_num_threads(1)
    check_capture_replay(Study(sys.argv[1]))
