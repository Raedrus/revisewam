"""Censored sensor observations for sensor-only fitting and autonomous selection."""
from dataclasses import dataclass,asdict
import numpy as np
from .sensors import finger_gap_m,tip_pose
from .contracts import check


@dataclass(frozen=True)
class Events:
    lift: bool | None
    carry_started: bool | None
    arrival: bool | None
    opening: bool | None
    seat_given_opening: bool | None

    @property
    def placement(self):
        if self.opening is None:
            return None
        return self.seat_given_opening if self.opening else False

    @property
    def task(self):
        for e in (self.lift,self.carry_started,self.arrival):
            if e is not True:
                return e
        return self.placement

    def pack(self):
        return asdict(self)|dict(task=self.task,placement=self.placement)


def observed(lift,started,arrival,commanded,response,completed,grade):
    check(grade in ("s","m","u"),"Visual grade")
    if lift is not True:
        return Events(lift,None,None,None,None)
    if started is not True:
        return Events(True,started,None,None,None)
    if arrival is not True:
        return Events(True,True,arrival,None,None)
    opening=commanded if response is not None and commanded==response else None
    seat=None
    if opening is True:
        if completed is False:
            seat=False
        elif completed is True and grade!="u":
            seat=grade=="s"
    return Events(True,True,True,opening,seat)


def lift_ok(q):
    return bool(.018<=finger_gap_m(q)<=.030 and tip_pose(q)[0][2]>=.110)


def feedback(m,meta,visual):
    b=meta["boundaries"]
    q=m["q"]
    state=meta["status"]
    lift=lift_ok(q[b["lift"]]) if "lift" in b else (None if state=="sensor_fault" else False)
    started=bool(np.any(m["stage"]==1))
    arrived=meta.get("arrived",bool(np.any(m["stage"]==2)))
    issued=meta.get("open_commanded")
    post=q[1:][m["stage"]==2]
    act=m["targets"][m["stage"]==2]
    open_rows=np.flatnonzero(act[:,7:].sum(1)>=.045)
    first=int(open_rows[0]) if len(open_rows) else 0
    measured=bool((post[first:,7:].sum(1)>=.045).any()) if len(post) else None
    if state.startswith("abort_") and not len(post) and arrived and not issued:
        measured=False
    completed=bool(state=="withdrawn" and tip_pose(q[-1])[0][2]>=.090)
    return observed(lift,started,arrived,issued,measured,completed,visual)

