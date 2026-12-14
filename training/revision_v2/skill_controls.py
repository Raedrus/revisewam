"""Registered old-task control arms. None are eligible for weight updates or policy selection."""
import argparse
import numpy as np
from .contracts import (OUT,ROOT,HERE,REPORT,SKILLS,PickupV2,ControlV2,load,digest,publish,verify,check)
from .acquisition import SUPPLEMENT,ALLOCATION
from .cohorts import Register,path,locked,source_files,audit_registration,receipt
from .registry import scheduled
from .replay import audit,unpack,camera
from .features import wrist_points
from .sensors import pickup_frame,tip_pose
from .control_data import grasp_goal
from .handoff import arrival
from .feedback import lift_ok,feedback
from .actuator import dispatch
from .executor import Broker,run_policy
from .visual_judge import restore,pair


NAME="skill_controls"


def require_screen():
    s=load(REPORT/"actor-screen.json")
    check(s["passed"] and s["qualification"]==digest(REPORT/"actor_qualify-0-6.json")
          and s["selection"]==digest(OUT/"actor_selection.json")
          and load(ALLOCATION)["controls"]==digest(SUPPLEMENT),"No skill screen")
    return load(OUT/"actor_selection.json")


def register():
    chosen=require_screen()
    config=load(SUPPLEMENT)
    c=config["controls"]
    bank=Register(NAME,config["seed"])
    actors={"selected":chosen["name"],"bc04":"bc04","one00":"one00"}
    demos=[r for r in scheduled() if r["role"]=="demo_fit"]
    alternatives={}
    for goal in c["goals"]:
        options=[]
        for d in demos:
            if d["goal"]!=goal:
                continue
            f=OUT/"slots"/d["slot"]
            o=load(f/"outcome.json")
            if o["status"]=="withdrawn":
                options.append((d["slot"],o["ticks"]))
        med=np.median([n for _,n in options])
        alternatives[str(goal)]=min(options,key=lambda x:abs(x[1]-med))[0]
    orders={}
    for layout in c["cross"]:
        orders[layout]=list(c["arms"])
        bank.rng.shuffle(orders[layout])
    # Randomized blocks. Scripts and replay controls run in their own processes.
    for position in range(len(c["arms"])):
        for layout in c["cross"]:
            arm=orders[layout][position]
            pairs=[(i,g) for i in range(c["draws"]) for g in c["goals"]]
            bank.rng.shuffle(pairs)
            for i,goal in pairs:
                bank.add(NAME,i,layout,goal,arm=arm,job=layout+"-"+arm)
    donor=demos[0]["slot"]
    files=[OUT/"actors"/k/"bundle.json" for k in actors.values()]+[
        HERE/"skill_controls.py",REPORT/"actor-screen.json",OUT/"actor_selection.json",SUPPLEMENT,
        ROOT/"training/rack_skills.py",ROOT/"outputs/mini-pilot-v2/held_offset.py",REPORT/"judge.json"]
    files.extend(OUT/"slots"/x/"seal.json" for x in [*alternatives.values(),donor])
    return bank.seal(dict(actors=actors,replay=alternatives,fixed=donor,orders=orders),
                     source_files(files),c["max_attempts"])


class FixedViews:
    """The live joint channels remain intact. Mask pixels and derivatives for one skill."""
    def __init__(self,broker,donor,stage):
        self.broker=broker
        self.identity=broker.identity
        self.stage=stage
        f=OUT/"slots"/donor
        verify(f,load(f/"seal.json"))
        info=load(f/"outcome.json")
        m=unpack(f/"motion.npz")
        key=("start","lift","arrival")[stage]
        ix=int(np.flatnonzero(m["frames"]==info["boundaries"][key])[0])
        crops=unpack(f/"images.npz")["crops"][ix]
        a,b=((0,1),(1,2),(3,2))[stage]
        self.workspace,self.wrist=crops[a],crops[b]
        self.pixel=wrist_points(camera(f/(key+"-wrist.png")))
        if not stage:
            xyz,axis=pickup_frame(camera(f/"start-workspace.png"),camera(f/"start-wrist.png"),m["q"][0])
            self.frame=dict(tab_xyz=xyz,tab_axis=axis)

    def mask(self,p,pixel):
        if p.stage!=self.stage:
            return p,pixel
        goal=p.goal
        if p.stage==0:
            x,z=goal[4:]
            goal=grasp_goal(self.frame,PickupV2(float(np.clip(x*22+10,-12,32)),float(np.clip(z*2+15,13,17))))
        return ControlV2(p.q,p.previous,self.wrist,self.workspace,p.tick,p.observed,p.stage,goal),self.pixel

    def predict(self,p,pixel):
        return self.broker.predict(*self.mask(p,pixel))


def timed(trace,intent,donor):
    # A deliberately observation-blind baseline. Actual state is used for limits and handoffs only.
    folder=OUT/"slots"/donor
    verify(folder,load(folder/"seal.json"))
    source=unpack(folder/"motion.npz")
    trace.local={}
    trace.goal=intent
    trace.intent()
    trace.info.update(donor=donor,open_commanded=False)
    for j,name in enumerate(("lift","arrival","withdrawal")):
        trace.stage=j
        for target in source["targets"][source["stage"]==j]:
            q=trace.q[-1]
            u=dispatch(q,np.r_[target[:7]-q[:7],target[7]].astype(np.float32))
            if j==2 and u[7]>=.0225:
                trace.info["open_commanded"]=True
            trace.step(u)
        trace.boundary(name)
        if j==0 and not lift_ok(trace.q[-1]):
            return "lift_failed"
        if j==1:
            trace.info["arrived"]=arrival(trace.views[1],trace.q[-1])
            if not trace.info["arrived"]:
                return "arrival_failed" if trace.info["arrived"] is False else "sensor_fault"
    return "withdrawn"


def bind(data,rows):
    arm=rows[0]["arm"]
    check(all(r["arm"]==arm and r["role"]==NAME for r in rows),"Mixed job")
    desc=data["description"]
    if arm=="teacher":
        from .demonstrator import teacher
        return "teacher",lambda r:teacher,None
    if arm=="time_replay":
        return "replay",lambda r:lambda tr,intent:timed(tr,intent,desc["replay"][str(r["goal"])]),None
    selected=desc["actors"][arm if not arm.startswith("blind_") else "selected"]
    broker=Broker(OUT/"actors"/selected)
    driver=broker
    if arm.startswith("blind_"):
        driver=FixedViews(broker,desc["fixed"],SKILLS.index(arm[6:]))
    return "actor",lambda r:lambda tr,goal:run_policy(tr,goal,driver),broker.close


def analyze(r,judge):
    folder=audit_registration(NAME,r)
    m,cmd,o=audit(r,False)
    review=judge.predict(*pair(folder))[0] if o["status"]=="withdrawn" else "u"
    e=feedback(m,o,review).pack()
    if o["status"]!="withdrawn":
        e["task"]=False
    if o["source"]=="actor":
        check(not o["assistance"],"Control assistance")
    return dict(slot=r["slot"],draw=r["draw"],layout=r["layout"],goal=r["goal"],
        arm=r["arm"],status=o["status"],trial_seal=digest(folder/"seal.json"),visual=review,**e)


def summarize(rows):
    result={}
    base={}
    for r in rows:
        key=(r["draw"],r["layout"],tuple(r["goal"]))
        arm=r["arm"]
        if arm=="selected":
            base[key]=r
    check(len(base)==16,"Missing comparator")
    for arm in load(SUPPLEMENT)["controls"]["arms"]:
        items=[r for r in rows if r["arm"]==arm]
        check(len(items)==16,"Missing arm")
        matched=[base[r["draw"],r["layout"],tuple(r["goal"])] for r in items]
        scores={k:sum(r[k] is True for r in items) for k in ("lift","arrival","opening","task")}
        scores["unknown"]=sum(r["task"] is None for r in items)
        scores["withdrawn"]=sum(r["status"]=="withdrawn" for r in items)
        scores["draw_effect"]=[sum(int(x["task"] is True)-int(y["task"] is True)
                    for x,y in zip(matched,items) if x["draw"]==i)/8 for i in (0,1)]
        result[arm]=scores
    return result


if __name__=="__main__":
    from .supplement import launch
    p=argparse.ArgumentParser()
    p.add_argument("operation",choices=("register","run","report"))
    arg=p.parse_args()
    require_screen()
    if not path(NAME).exists():
        register()
    if arg.operation=="run":
        launch(NAME)
    if arg.operation!="register":
        judge=restore()
        rows=[analyze(r,judge) for r in locked(NAME)["rows"]]
        summary=summarize(rows)
        result=dict(cohort=digest(path(NAME)),role=NAME,metrics=dict(attempts=len(rows)),
                    rows=rows,arms=summary)
        receipt(REPORT/"skill-controls.json",result)
        print(summary)
