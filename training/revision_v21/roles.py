"""One finite, disjoint development ledger. No confirmation role exists here."""
import random
from collections import Counter
from training.revision_v2.contracts import ROOT, check, digest, load, serial, verify, TICKS
from training.revision_v2.registry import historical, scheduled, preflight
from .contracts import OUT, OLD, REPORT, DESIGN, PLAN, PARENT, once
from .events import VERSION, GAP

SCHEDULE = REPORT/"place-schedule.json"
ROLES = ("actor_rollin_fit", "actor_valid")


def config():
    p = load(PLAN)
    check(digest(DESIGN) == p["design"] and digest(PARENT/"bundle.json") == p["parent"]
          and not p["confirmation"] and VERSION == p["events"] and GAP == p["gap_m"]
          and tuple(p["tick_caps"]) == TICKS and p["camera_stride"] == 3 and p["settle_ticks"] == 45,
          "Wrong experiment version")
    verify(PARENT, load(PARENT/"bundle.json"))
    verify(ROOT, {"plans/revision-v2-acquisition.json":p["parent_acquisition"],
                  "plans/revision-v2-policy-controls.json":p["parent_controls"]})
    return p


def make(p, old):
    rng = random.Random(p["seed"])
    rows = []
    for role in ROLES:
        a = p[role]
        for draw in range(a["draws"]):
            jitter = [round(rng.uniform(-s,s),4) for s in (2,3,4)]
            check(tuple(jitter) not in old, "Reset reuse")
            old.add(tuple(jitter))
            group = digest(serial([p["version"],jitter]))[:20]
            layouts = ["IO","OI"] if a["layouts"] == "cross" else [["IO","OI"][draw%2]]
            for layout in layouts:
                jobs = [(arm,x) for arm in a["arms"] for x in a["x_mm"]]
                rng.shuffle(jobs)
                for i,(arm,x) in enumerate(jobs):
                    goal = [x,a["height_mm"]]
                    match = digest(serial([group,layout,goal]))[:20]
                    slot = digest(serial([match,arm]))[:20]
                    rows.append(dict(role=role,draw=draw,jitter=jitter,layout=layout,goal=goal,arm=arm,
                        match=match,group=group,slot=slot,ordinal=i,native=role==ROLES[0] or draw==0))
    check(len({r["slot"] for r in rows}) == len(rows) and
          Counter(r["role"] for r in rows) == dict(zip(ROLES,[32,144])), "Wrong cost")
    return rows


def register():
    preflight()
    p = config()
    past = historical()
    for r in scheduled():
        past.add(tuple(r["jitter"]))
    for path in (OLD/"cohorts").glob("*/schedule.json"):
        check(digest(path) == path.with_suffix(".sha256").read_text().strip(), "Historical schedule")
        past.update(tuple(r["jitter"]) for r in load(path)["rows"])
    n = len(past)
    rows = make(p,past)
    once(SCHEDULE, dict(old_groups=n, plan=digest(PLAN), rows=rows))
    once(SCHEDULE.with_suffix(".sha256"),digest(SCHEDULE).encode())
    return rows


def schedule(role):
    check(role in ROLES, "Denied role")
    check(digest(SCHEDULE) == SCHEDULE.with_suffix(".sha256").read_text(), "Changed assignment")
    d = load(SCHEDULE)
    check(d["plan"] == digest(PLAN), "Plan changed")
    return [r for r in d["rows"] if r["role"] == role]


def require_fit(row):
    check(row["role"] == ROLES[0] and row in schedule(ROLES[0]), "Correction outside training role")
