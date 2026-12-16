"""Read sealed forecasts only. The host joins conditions here, after all prediction locks."""

from collections import Counter
from itertools import combinations, product
import math

import numpy as np

from training.revision_v21.views import Views21
from training.revision_v22.contracts import PANEL, check, digest, serial, load, publish
from training.revision_v226 import provenance as prov, role_budget as budget
from .protocol import PLAN, REPORT, LOCK
from .sources import authorized, read
from .readout import RESULT, verified

ARMS = tuple(load(PLAN)["arms"])
KINDS = ("recapture", "rack", "preparation")
MODES = ("free", "flat2")
RACKS = ("IO", "OI")
I = range(3)
STATS = REPORT / "measurements.json"


def winner(s):
    v = np.asarray(s)
    return int(v.argmax()) if v.max() > 0 else None


def rms(d):
    return float(np.sqrt(np.mean(np.square(d))))


def relative(d):
    return rms(d - d.mean())


def pairwise(pick, response, arm):
    """Independent scalar reconstruction of every mixture and both crossing orders."""
    values = []
    for u, v in zip(pick, response, strict=True):
        payoff = [a * b for a, b in v["q"][arm]]
        values.append(
            [
                s * math.fsum(x * y for x, y in zip(p, payoff, strict=True)) / math.fsum(p)
                for s, p in zip(u["s"], u["p"], strict=True)
            ]
        )
    return np.array([sum(x) / 3 for x in zip(*values, strict=True)])


def validate(frame, first):
    if frame["reason"] is not None:
        check(frame["reason"] == "unsupported" and frame["members"] == [], "Invalid abstention")
        return False
    check(
        frame["first"] == first
        and len(frame["members"]) == 3
        and np.shape(frame["goals"]) == (7, 6),
        "Wrong context",
    )
    for m in frame["members"]:
        p = np.array(m["p"])
        check(
            p.shape == (7, 4)
            and (p >= 0).all()
            and np.allclose(p.sum(-1), 1.0, rtol=0, atol=1e-6)
            and m["s"] == [float(np.float32(0.9))] * 7
            and set(m["q"]) == set(m["values"]) == set(ARMS),
            "Changed support",
        )
        for arm in ARMS:
            q = np.array(m["q"][arm])
            check(
                q.shape == (4, 2) and ((0 <= q) & (q <= 1)).all(),
                "Unknown or out of range endpoint",
            )
            if first == frame["observation"]:
                for tag in ("i01", "i02"):
                    check(m["q"][tag + "_fresh"] == m["q"][tag + "_locked"], "Stale key on entry")
            independent = pairwise([m] * 3, [m] * 3, arm)
            check(
                np.allclose(independent, m["values"][arm], rtol=0, atol=1e-14),
                "Undeclared score term",
            )
    return True


def score(members, arm):
    return np.array([sum(x) / 3 for x in zip(*(m["values"][arm] for m in members), strict=True)])


def contrast(aa, ab, ba, bb):
    """AB fixes pickup A and changes only the station. BA fixes pickup B and changes only the station."""
    j, k, l, m = map(winner, (aa, ab, ba, bb))
    return dict(
        whole=relative(bb - aa),
        fixture=(relative(ab - aa) + relative(ba - bb)) / 2,
        pickup=(relative(ba - aa) + relative(ab - bb)) / 2,
        fixture_level=(abs(float(np.mean(ab - aa))) + abs(float(np.mean(ba - bb)))) / 2,
        whole_flips=int(j != m),
        fixture_flips=int(j != k) + int(m != l),
        pickup_flips=int(j != l) + int(m != k),
    )


def pairs():
    for rack, mode in product(RACKS, MODES):
        for i, j in combinations(I, 2):
            yield "recapture", (rack, mode, i), (rack, mode, j)
    for mode, i in product(MODES, I):
        yield "rack", ("IO", mode, i), ("OI", mode, i)
    for rack, i in product(RACKS, I):
        yield "preparation", (rack, "free", i), (rack, "flat2", i)


def summary(rows):
    check(rows, "Missing pair")
    return dict(
        pairs=len(rows),
        **{
            k: (
                sum(x[k] for x in rows)
                if k.endswith("_flips")
                else float(np.mean([x[k] for x in rows]))
            )
            for k in rows[0]
        },
    )


def stats(groups, arm):
    values = {}
    delta = {k: [] for k in KINDS}
    per_parent = []
    shifts = []
    prep = {}
    for parent, records in groups.items():
        effect = {k: [] for k in KINDS}
        for a, members in records.items():
            values[parent, *a] = score(members, arm)
        for kind, a, b in pairs():
            x, y = records[a], records[b]
            aa = values[parent, *a]
            bb = values[parent, *b]
            ab, ba = pairwise(x, y, arm), pairwise(y, x, arm)
            row = contrast(aa, ab, ba, bb)
            qx, qy = (np.prod([u["q"][arm] for u in m], axis=-1) for m in (x, y))
            row["conditional_mean_absolute"] = float(abs(qx - qy).mean())
            row["pickup_total_variation"] = float(
                np.abs(np.subtract([u["p"] for u in x], [u["p"] for u in y])).sum(-1).mean() / 2
            )
            effect[kind].append(row)
            delta[kind].append(row)
        r, w = (summary(effect[k])["fixture"] for k in ("rack", "recapture"))
        per_parent.append(dict(parent=parent, rack=r, recapture=w, excess=r - w))
        for rack, mode in product(RACKS, MODES):
            vs = [values[parent, rack, mode, i] for i in I]
            votes = [winner(x) for x in vs]
            avg = winner(np.mean(vs, axis=0))
            shifts.append(dict(parent=parent, rack=rack, mode=mode, votes=votes, mean=avg))
            prep.setdefault(rack + "_" + mode, []).extend(votes)
    v = np.array(list(values.values()))
    top = np.sort(v, axis=-1)
    q = np.prod([m["q"][arm] for g in groups.values() for obs in g.values() for m in obs], axis=-1)
    return dict(
        contrasts={k: summary(rows) for k, rows in delta.items()},
        parents=per_parent,
        higher=sum(r["excess"] > 0 for r in per_parent),
        median_excess=float(np.median([r["excess"] for r in per_parent])),
        unstable=sum(len(set(s["votes"])) > 1 for s in shifts),
        mean_switch=sum(s["mean"] != s["votes"][0] for s in shifts),
        rack_switch_first=sum(
            winner(values[g, "IO", m, 0]) != winner(values[g, "OI", m, 0])
            for g in groups
            for m in MODES
        ),
        rack_switch_mean=sum(
            winner(np.mean([values[g, "IO", m, i] for i in I], axis=0))
            != winner(np.mean([values[g, "OI", m, i] for i in I], axis=0))
            for g in groups
            for m in MODES
        ),
        first_and_mean=shifts,
        winners={k: [s.count(j) for j in (*range(7), None)] for k, s in prep.items()},
        median_margin=float(np.median(top[:, -1] - top[:, -2])),
        median_best=float(np.median(top[:, -1])),
        conditional_extreme_01=int(((q < 0.01) | (q > 0.99)).sum()),
        conditional_total=q.size,
    )


def collect(rows, records):
    mapping = {r["slot"]: r for r in rows}
    groups = {}
    rasters = {}
    entries = []
    distinct = set()
    sensors = {c: set() for c in ("workspace", "wrist")}
    bad = []
    for record in records:
        row = mapping[record["slot"]]
        group = row["group"]
        check(len(record["frames"]) == 3, "Partial camera group")
        first = record["frames"][0]["observation"]
        for i, frame in enumerate(record["frames"]):
            obs = read(row["slot"], i)
            check(obs.key() == frame["observation"], "Camera substitution")
            distinct.add(obs.key())
            for name in sensors:
                sensors[name].add(digest(getattr(obs, name).tobytes()))
            address = (row["layout"], row["mode"], i)
            rasters.setdefault(group, {})[address] = Views21.observe(obs.workspace, obs.wrist).nest
            if not validate(frame, first):
                bad.append([row["slot"], i])
                continue
            groups.setdefault(group, {})[address] = frame["members"]
            entries.extend(frame["members"])
    check(
        len(rasters) == 6 and all(len(g) == 12 for g in rasters.values()), "Missing factorial cell"
    )
    pixel = {k: [] for k in KINDS}
    for group in rasters.values():
        for kind, a, b in pairs():
            pixel[kind].append(rms(group[a].astype(float) - group[b]))
    result = dict(
        sources=digest(LOCK),
        predictions=digest(RESULT),
        parents=len(rasters),
        slots=len(records),
        exposures=72,
        unique=len(distinct),
        camera_unique={k: len(v) for k, v in sensors.items()},
        unsupported=bad,
        pixel_rms={k: float(np.mean(v)) for k, v in pixel.items()},
        can_credit_task=False,
        updates=0,
    )
    if bad:
        return dict(result, status="incomplete", arms={})
    result.update(
        migration_max=max(x["migration_max"] for x in entries),
        migration_switches=sum(
            winner(score(m, "legacy")) != winner(score(m, "i02_fresh"))
            for g in groups.values()
            for m in g.values()
        ),
    )
    result["arms"] = {a: stats(groups, a) for a in ARMS}
    result["status"] = (
        "descriptive"
        if all(v == 72 for v in result["camera_unique"].values())
        else "duplicate_images"
    )
    return result


def audit(replay=False):
    rows, book = authorized()
    records = verified(rows, book, replay)
    return collect(rows, records)


if __name__ == "__main__":
    result = audit()
    publish(STATS, result)
    print({k: v for k, v in result.items() if k != "arms"})
    for arm, d in result["arms"].items():
        print(
            arm,
            d["higher"],
            d["unstable"],
            d["rack_switch_first"],
            d["rack_switch_mean"],
            *(round(d["contrasts"][k]["fixture"], 7) for k in KINDS),
        )
