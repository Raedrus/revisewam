"""Frozen pre-contact camera response to the same reset behind two rack lengths."""
import torch
from training.revision_alignment.study import Alignment
from training.revision_stage2.predict import load_panel
from training.revision_study.contracts import COMMANDS, command, load_start
from training.revision_study.fit import configure
from training.revision_clearance.vision import clearance_mm
from .data import verify,read,require,table


@torch.no_grad()
def run():
    configure("cpu")
    study=Alignment()
    v=study.plan()
    _,issued=study.choices(v)
    out=study.out
    verify(out,{"closed.json":"96f3d381ef66180fd61184af6c22be7654a431bcd6a6aaa180f2d33479e46057"})
    verify(out,read(out/"evaluated.sha256.json"))
    panel=load_panel()
    rows=[]
    for b in range(12):
        jobs=sorted((j for j in v["scenes"] if j["reset"]==b),key=lambda j:-j["body_mm"])
        require([j["body_mm"] for j in jobs]==[142,104] and jobs[0]["reset_jitter"]==jobs[1]["reset_jitter"],
                "Unmatched reset")
        samples=[load_start(study.start(j),j["carry_goal_pose"],study.start(j)) for j in jobs]
        a,z=samples
        require(all(torch.equal(getattr(a,k),getattr(z,k)) for k in ("q_start","tip_start","carry_goal")),
                "Different kinematics")
        for s,e in panel.items():
            for mode,ws,wr in [("original",a.ws_pickup,a.wr_start),("workspace",z.ws_pickup,a.wr_start),
                               ("wrist",a.ws_pickup,z.wr_start),("both",z.ws_pickup,z.wr_start)]:
                w,r,q,tip,g=(t.expand(3,*t.shape) for t in (ws,wr,a.q_start,a.tip_start,a.carry_goal))
                u=torch.stack([command(c) for c in COMMANDS])
                code=e.teacher.base.encode_start(w,r,q,tip)
                lift=e.teacher.base.rollout(code,u,g)["z_lift"]
                pred=e.models["incumbent"].rollout(w,r,q,code,lift,u,g)["c_arr_hat"]
                if mode in ("original","both"):
                    sid=jobs[int(mode=="both")]["scene_id"]
                    require(pred.tolist()==issued["scenes"][sid]["seeds"][str(s)]["incumbent"]["code"],
                            "Original forecast drift")
                if mode=="original":
                    before=pred
                for i,c in enumerate(COMMANDS):
                    rows.append(dict(reset=b,seed=s,command=c,swap=mode,pixel_gap_mm=clearance_mm(ws),
                                      forecast_change=float((pred[i]-before[i]).norm())))
            e.assert_frozen()
    # Post-motion values enter the table only after all forecasts have been recomputed.
    truth={(j["reset"],j["body_mm"]):j for j in read(out/"results/rows.json")}
    for row in rows:
        s=str(row["seed"])
        i=COMMANDS.index(row["command"])
        def observed(length):
            return torch.tensor(truth[row["reset"],length]["observed"][s]["code"][i])
        row["measured_change"]=float((observed(142)-observed(104)).norm())
    table("clearance-response.csv",rows)


if __name__=="__main__":
    run()
