"""Qualification evidence from measured commands. No physical grade inputs."""
from collections import defaultdict
import numpy as np
from .contracts import OUT,REPORT,SKILLS,check,digest,load,publish
from .cohorts import receipt,locked,path
from .skill_controls import NAME,FixedViews,require_screen,SUPPLEMENT
from .shadow import shadow
from .executor import Broker
from .replay import unpack
from .actuator import dispatch
from .registry import scheduled
from .isolation import replay


class Response:
    """Replay three counterfactual masks over the same measured trajectory.

    Independent skill resets make one combined masking pass sufficient. These are
    recorded-input effects. The separately executed ablations measure task effects.
    """
    def __init__(self,broker,donor):
        self.views=[FixedViews(broker,donor,j) for j in range(3)]
        self.record=[[] for _ in self.views]

    def predict(self,p,pixel):
        a,e,b,h=self.views[p.stage].predict(p,pixel)
        u=dispatch(p.q[-1],a[0])
        self.record[p.stage].append(u)
        return a,e,b,h


def opening_log(m):
    post=m["q"][1:][m["stage"]==2,7:].sum(1)
    cmd=m["targets"][m["stage"]==2,7:].sum(1)
    i=np.flatnonzero(cmd>=.045)
    on=int(i[0]) if len(i) else None
    response=np.flatnonzero(post[on:]>=.045) if on is not None else []
    arrived=on+int(response[0]) if len(response) else None
    return dict(open_command=on,measured=arrived,held_open=bool(np.min(post[arrived:])>=.045)
         if arrived is not None else None,withdraw_gap_mm=float(1000*post[-1]) if len(post) else None,
         final_gap_mm=float(1000*m["q"][-1,7:].sum()))


def measure():
    chosen=require_screen()
    data=locked(NAME)
    results=load(REPORT/"skill-controls.json")
    check(results["cohort"]==digest(path(NAME)),"Stale controls")
    rows=[r for r in data["rows"] if r["arm"]=="selected"]
    f=OUT/"actors"/chosen["name"]
    check(digest(f/"bundle.json")==chosen["bundle"],"Wrong control")
    values=[]
    b=Broker(f)
    try:
        views=Response(b,data["description"]["fixed"])
        for r in rows:
            folder=OUT/"slots"/r["slot"]
            views.record=[[] for _ in SKILLS]
            shadow(views,r)
            m=unpack(folder/"motion.npz")
            changes=[]
            for j,x in enumerate(views.record):
                if not x:
                    changes.append(None)
                    continue
                effect=np.abs(np.stack(x)-m["targets"][m["stage"]==j])
                changes.append(dict(arm_mrad=float(1000*effect[:,:7].mean()),
                     jaw_mm=float(1000*effect[:,7].mean()),max_si=float(effect.max())))
            values.append(dict(slot=r["slot"],responses=changes,**opening_log(m)))
    finally:
        b.close()
    gates=load(SUPPLEMENT)["individual"]
    check_rows=[x for x in results["rows"] if x["arm"]=="selected"]
    threshold=gates["min_closed_loop_command_response"]
    tests={k:any(r["responses"][j] and r["responses"][j]["max_si"]>=threshold for r in values)
               for j,k in enumerate(SKILLS)}
    for layout in ("IO","OI"):
        tests["preparation_"+layout]=sum(x["arrival"] is True and x["status"]=="withdrawn"
                     for x in check_rows if x["layout"]==layout)>=gates["min_prepared_arrivals_per_layout"]
    # Isolated checkpoint replay on representative old-task qualification outcomes.
    q=load(REPORT/"actor_qualify-0-6.json")
    refs=[]
    for goal in (True,False):
        a=next((r for r in q["rows"] if r["task"] is goal and r["status"]=="withdrawn"),None)
        if a:
            refs.append(next(r for r in scheduled() if r["slot"]==a["slot"]))
    check(refs,"No isolated replay")
    trace=replay(f,refs)
    receipt(REPORT/"qualifying-replay.json",trace)
    result=dict(screen=digest(REPORT/"actor-screen.json"),controls=digest(REPORT/"skill-controls.json"),
           isolation=digest(REPORT/"qualifying-replay.json"),actor=chosen["bundle"],
           checks=tests,passed=all(tests.values()),responses=values)
    receipt(REPORT/"actor-qualified.json",result)
    print(tests,flush=True)
    return result["passed"]


if __name__=="__main__":
    measure()
