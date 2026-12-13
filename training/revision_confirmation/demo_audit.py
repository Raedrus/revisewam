"""Independently recover the pre-contact choice and each target of the unscored demo."""
import numpy as np
from collections import Counter
from training.fixture_b_zeroshot.common import load_local
from training.rack_skills import execute_carry,execute_place,localize_rack_scene,JAW_OPEN_M,JAW_CLOSED_M
from training.revision_adaptation.guard import camera,no_files
from .protocol import ROOT,REPORT,PARENT,DEMO,INCIDENT,require,digest,read,verify
from .policy import Policy
from .sensors import store


def main():
    verify(DEMO,read(DEMO/"seal.json"))
    verify(INCIDENT,read(REPORT/"demo-incident.json")["files"])
    meta=read(DEMO/"demo.json")
    signed=read(DEMO/"decision.json")
    require(signed["issued"]<meta["started"]<meta["ended"] and not meta["graded"]
            and digest(DEMO/"decision.json")==meta["decision"],"Demo chronology")
    with np.load(DEMO/"motion.npz",allow_pickle=False) as z:
        hist,targets,frames,phases=[z[k] for k in ("q","targets","frames","phases")]
    with np.load(DEMO/"start/encoders.npz",allow_pickle=False) as z:
        require(np.array_equal(z["q_start"],hist[0]),"Reset mismatch")
    views=[camera(DEMO/"start"/f"start-{k}.png") for k in ("workspace","wrist")]
    require(all(np.array_equal(v,camera(DEMO/"video"/f"0000-{k}.png")) for v,k in
                zip(views,("workspace","wrist"))),"Demo start frame")
    policy=Policy(meta["seed"])
    rec=policy.predict(*views,hist[0])
    require(rec==signed["record"] and rec["command"]==meta["command"],"Standalone mismatch")
    grip=load_local("replay_grasp","outputs/mini-pilot-v2/breakaway.py").execute_breakaway
    offset=load_local("replay_lift","outputs/mini-pilot-v2/held_offset.py").held_offset
    config=read(PARENT/"manifest.json")["breakaway"]
    lift=camera(DEMO/"lift-wrist.png")
    i=0
    def step(cmd):
        nonlocal i
        require(phases[i]==stage and np.array_equal(targets[i],cmd),"Demo control drift at "+str(i))
        i+=1
    def sense():
        return None,None,hist[i]
    with no_files():
        loc=localize_rack_scene(*views,hist[0])
        stage="GRASP"
        g=grip(sense,step,loc["tab_xyz"],loc["tab_axis"],rec["command"],config["stroke_mm"],
               config["light_jaw_target_mm"])
        require(g["lifted"]==meta["lifted"],"Lift")
        stage="CARRY"
        corr=offset((None,lift,hist[i]))
        require(corr==meta["correction"],"Lift correction")
        c=execute_carry(sense,step,loc["nest_xy"],loc["rack_axis"],corr)
        require(c["arrived"]==meta["arrived"],"Carry")
        stage="PLACE"
        result=execute_place(sense,step,loc["nest_xy"],loc["rack_axis"],corr)
        require(result["released"]==meta["released"],"Release")
        stage="SETTLE"
        jaw=JAW_OPEN_M if result["released"] else JAW_CLOSED_M
        settle=np.r_[result["end_obs"][2][:7],jaw,jaw]
        for _ in range(45):
            step(settle)
    require(i==len(targets)==meta["ticks"] and len(hist)==i+1 and frames[-1]==i,"Incomplete replay")
    require(len(list((DEMO/"video").glob("*.png")))==3*len(frames),"Frame count")
    out=dict(grade=None,exact=True,command=rec["command"],route=rec["route"],frames=len(frames),
             ticks=i,steps=dict(Counter(phases.tolist())),settlement=45,decision=meta["decision"])
    store(REPORT/"demo-check.json",out)
    print(out)


if __name__=="__main__":
    main()
